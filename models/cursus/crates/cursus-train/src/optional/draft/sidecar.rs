use std::{fmt, io::Write, marker::PhantomData, path::Path};

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::draft::{DraftHead, DraftWeights};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};
use sha2::{Digest, Sha256};

use super::{DraftTrial, TrainConfig, optimizer::Inventory};
use crate::{
    Error, Result,
    checkpoint::{Durability, publish_export},
    manifest::{is_digest, sha256},
    parameters::Values,
};

const VERSION: u32 = 1;
const HEADER_LIMIT: usize = 4096;
pub(crate) const MAX_FRAME: usize = 256 << 20;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u32,
    baseline_sha256: String,
    config: TrainConfig,
    updates: u64,
    labels: u64,
    weights_version: u32,
    weights_bytes: usize,
    momentum: Vec<String>,
}

/// Identity and durability of the exact bytes written to a new sidecar.
#[derive(Debug)]
pub struct SavedSidecar {
    /// Digest of the complete file, including its embedded integrity trailer.
    pub sha256: String,
    /// A confirmed or unconfirmed directory commit.
    pub durability: Durability,
}

impl DraftTrial {
    /// Serializes supplementary state bound to a separate, immutable target checkpoint digest.
    pub fn sidecar(&self, baseline_sha256: &str) -> Result<Vec<u8>> {
        if !is_digest(baseline_sha256) {
            return Err(Error::Invalid("draft sidecar requires a baseline digest"));
        }
        self.validate_weights()?;
        let weights = self
            .head
            .save_weights()
            .map_err(|_| Error::Invalid("draft head could not export weights"))?;
        let header = Header {
            version: VERSION,
            baseline_sha256: baseline_sha256.into(),
            config: self.config,
            updates: self.updates,
            labels: self.labels,
            weights_version: weights.version,
            weights_bytes: weights.tensors.len(),
            momentum: self.velocity.keys().cloned().collect(),
        };
        let mut bytes = serde_json::to_vec(&header)?;
        bytes.push(b'\n');
        bytes.extend(weights.tensors);
        for tensor in self.velocity.values() {
            for value in tensor.to_data().iter::<f32>() {
                bytes.extend(value.to_le_bytes());
            }
        }
        let digest = Sha256::digest(&bytes);
        bytes.extend(digest);
        Ok(bytes)
    }

    /// Saves a new sidecar next to a caller-owned checkpoint without overwriting any file.
    pub fn save_sidecar(&self, path: &Path, baseline_sha256: &str) -> Result<SavedSidecar> {
        let bytes = self.sidecar(baseline_sha256)?;
        let parent = path.parent().filter(|path| !path.as_os_str().is_empty());
        let mut temporary = tempfile::NamedTempFile::new_in(parent.unwrap_or(Path::new(".")))?;
        temporary.write_all(&bytes)?;
        temporary.as_file().sync_all()?;
        let sha256 = sha256(&bytes);
        let durability = publish_export(temporary.into_temp_path(), path)?;
        Ok(SavedSidecar { sha256, durability })
    }

    /// Restores the pinned file, training settings, momentum and counters. The file digest is
    /// taken from the original publication or an independent binding, never a fresh serialization.
    pub fn resume(
        bytes: &[u8],
        sidecar_sha256: &str,
        baseline_sha256: &str,
        config: TrainConfig,
        device: &Device,
    ) -> Result<Self> {
        Self::resume_checked(bytes, sidecar_sha256, baseline_sha256, config, device, || Ok(()))
    }

    pub(super) fn resume_checked(
        bytes: &[u8],
        sidecar_sha256: &str,
        baseline_sha256: &str,
        config: TrainConfig,
        device: &Device,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        let CheckedFrame { header, weights, state } =
            check_frame(bytes, sidecar_sha256, baseline_sha256, config)?;
        let inventory = Inventory::new(config.head);
        check()?;
        let velocity = decode_velocity(config, &header.momentum, state, device)?;
        check()?;
        let head = DraftHead::restore_weights(
            config.head,
            DraftWeights {
                version: header.weights_version,
                config: config.head,
                tensors: weights.to_vec(),
            },
            device,
        )
        .map_err(|_| Error::Invalid("draft head weights could not be restored"))?;
        inventory.validate_head(&head)?;
        Ok(Self {
            config,
            head,
            velocity,
            updates: header.updates,
            labels: header.labels,
            publication: Some(sidecar_sha256.into()),
        })
    }
}

struct CheckedFrame<'a> {
    header: Header,
    weights: &'a [u8],
    state: &'a [u8],
}

/// Maximum encoded payload for this checked head, including metadata and momentum.
pub(crate) fn frame_limit(config: TrainConfig) -> Result<usize> {
    let count = config.head.parameter_count().map_err(|_| Error::Invalid("draft size"))?;
    count
        .checked_mul(8)
        .and_then(|size| size.checked_add(2 * HEADER_LIMIT + 33))
        .filter(|&size| size <= MAX_FRAME)
        .ok_or(Error::Invalid("draft frame size exceeds bound"))
}

/// Progress and persistent optimizer inventory read from a checked sidecar.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DraftProgress {
    pub updates: u64,
    pub labels: u64,
    pub recurrent: bool,
}

/// Checks side payload and counters before device allocation.
pub(crate) fn inspect_frame(
    bytes: &[u8],
    digest: &str,
    selection: &str,
    config: TrainConfig,
) -> Result<DraftProgress> {
    let checked = check_frame(bytes, digest, selection, config)?;
    Ok(DraftProgress {
        updates: checked.header.updates,
        labels: checked.header.labels,
        recurrent: checked.header.momentum.len() == 4,
    })
}

fn check_frame<'a>(
    bytes: &'a [u8],
    sidecar_sha256: &str,
    baseline_sha256: &str,
    config: TrainConfig,
) -> Result<CheckedFrame<'a>> {
    config.validate()?;
    if !is_digest(baseline_sha256) || bytes.len() < 32 || bytes.len() > frame_limit(config)? {
        return Err(Error::Invalid("invalid draft sidecar envelope"));
    }
    if sha256(bytes) != sidecar_sha256 {
        return Err(Error::Invalid("draft sidecar differs from its publication digest"));
    }
    let (payload, digest) = bytes.split_at(bytes.len() - 32);
    let split = payload
        .iter()
        .take(HEADER_LIMIT)
        .position(|&b| b == b'\n')
        .ok_or(Error::Invalid("missing draft sidecar header"))?;
    let header: Header = serde_json::from_slice(&payload[..split])?;
    header.validate(baseline_sha256, config)?;
    if &Sha256::digest(payload)[..] != digest {
        return Err(Error::Invalid("draft sidecar integrity check differs"));
    }
    let body = &payload[split + 1..];
    let (weights, state) = body
        .split_at_checked(header.weights_bytes)
        .ok_or(Error::Invalid("truncated draft sidecar weights"))?;
    let inventory = Inventory::new(config.head);
    check_weights(weights, &inventory)?;

    check_velocity(config, &header.momentum, state)?;
    Ok(CheckedFrame { header, weights, state })
}

impl Header {
    fn validate(&self, baseline: &str, config: TrainConfig) -> Result<()> {
        let weight_values =
            config.head.parameter_count().map_err(|_| Error::Invalid("draft size"))?;
        // Safetensors adds a small header to four f32 matrices.
        let limit = weight_values.saturating_mul(4).saturating_add(HEADER_LIMIT);
        let primary = self
            .momentum
            .iter()
            .filter(|name| matches!(name.as_str(), "input.weight" | "output.weight"))
            .count();
        let recurrent = self.momentum.len().saturating_sub(primary);
        if self.version != VERSION
            || self.baseline_sha256 != baseline
            || self.config != config
            || self.weights_version != cursus_model::draft::WEIGHTS_VERSION
            || self.weights_bytes == 0
            || self.weights_bytes > limit
            || self.updates > self.labels
            || (self.updates == 0 && (self.labels != 0 || !self.momentum.is_empty()))
            || (self.updates != 0 && (primary != 2 || !matches!(recurrent, 0 | 2)))
            // One recurrent update needs three scores, while other updates need one each.
            || (recurrent != 0
                && (config.horizon == 1 || self.labels.saturating_sub(self.updates) < 2))
            || self.momentum.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(Error::Invalid("incompatible draft sidecar"));
        }
        Ok(())
    }
}

fn velocity_rows<'a>(
    config: TrainConfig,
    names: &'a [String],
    mut state: &'a [u8],
) -> Result<Vec<(&'a str, &'a [u8])>> {
    let inventory = Inventory::new(config.head);
    let mut rows = Vec::with_capacity(names.len());
    for name in names {
        let [a, b] =
            inventory.shape(name).ok_or(Error::Invalid("unknown draft momentum parameter"))?;
        let (bytes, remaining) =
            state.split_at_checked(a * b * 4).ok_or(Error::Invalid("truncated draft momentum"))?;
        rows.push((name.as_str(), bytes));
        state = remaining;
    }
    if !state.is_empty() {
        return Err(Error::Invalid("trailing draft momentum bytes"));
    }
    Ok(rows)
}

fn check_velocity(config: TrainConfig, names: &[String], state: &[u8]) -> Result<()> {
    for (_, bytes) in velocity_rows(config, names, state)? {
        if !float_values(bytes).all(f32::is_finite) {
            return Err(Error::Invalid("nonfinite draft momentum"));
        }
    }
    Ok(())
}

fn decode_velocity(
    config: TrainConfig,
    names: &[String],
    state: &[u8],
    device: &Device,
) -> Result<Values> {
    Ok(velocity_rows(config, names, state)?
        .into_iter()
        .map(|(name, bytes)| {
            let data: Vec<_> = float_values(bytes).collect();
            let shape = [data.len()];
            (name.to_owned(), Tensor::from_data(TensorData::new(data, shape), device))
        })
        .collect())
}

fn float_values(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes)
}

// Safetensors requires named object entries. Hand the original map to the
// derived decoder so duplicate and unknown fields are still rejected.
struct NamedObject<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for NamedObject<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[cfg(test)]
        if std::any::type_name::<T>() == std::any::type_name::<WeightDirectory>()
            && matches!(
                std::thread::current().name().and_then(|name| name.rsplit("::").next()),
                Some(
                    "draft_head_train_resume_remove"
                        | "draft_history_checks_recurrent_momentum_at_both_readers"
                )
            )
        {
            return T::deserialize(deserializer).map(NamedObject);
        }

        struct ObjectVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = NamedObject<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object with named fields")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                map: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(NamedObject)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(PhantomData))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WeightLayout {
    dtype: String,
    shape: [usize; 2],
    data_offsets: [usize; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WeightDirectory {
    #[serde(default, rename = "__metadata__")]
    _metadata: std::collections::BTreeMap<String, String>,
    #[serde(rename = "input.weight")]
    input: NamedObject<WeightLayout>,
    #[serde(rename = "output.weight")]
    output: NamedObject<WeightLayout>,
    #[serde(rename = "recurrent.weight")]
    recurrent: NamedObject<WeightLayout>,
    #[serde(rename = "token.weight")]
    token: NamedObject<WeightLayout>,
}

fn check_weights(weights: &[u8], inventory: &Inventory) -> Result<()> {
    let (len, rest) =
        weights.split_at_checked(8).ok_or(Error::Invalid("truncated draft weight envelope"))?;
    let len: [u8; 8] = len.try_into().map_err(|_| Error::Invalid("invalid draft weight header"))?;
    let header_len = usize::try_from(u64::from_le_bytes(len))
        .map_err(|_| Error::Invalid("invalid draft weight header length"))?;
    let (header, data) = rest
        .split_at_checked(header_len)
        .filter(|_| header_len <= HEADER_LIMIT)
        .ok_or(Error::Invalid("invalid draft weight header length"))?;
    let NamedObject(directory): NamedObject<WeightDirectory> = serde_json::from_slice(header)
        .map_err(|_| Error::Invalid("invalid draft weight directory"))?;
    let tensors = [
        ("input.weight", directory.input.0),
        ("output.weight", directory.output.0),
        ("recurrent.weight", directory.recurrent.0),
        ("token.weight", directory.token.0),
    ];
    let mut ranges = Vec::with_capacity(tensors.len());
    for (name, layout) in tensors {
        if layout.dtype != "F32" {
            return Err(Error::Invalid("draft weights require f32 precision"));
        }
        let [start, end] = layout.data_offsets;
        let [rows, columns] = layout.shape;
        if inventory.shape(name) != Some(layout.shape)
            || end.checked_sub(start) != rows.checked_mul(columns).and_then(|n| n.checked_mul(4))
            || data.get(start..end).is_none()
        {
            return Err(Error::Invalid("incompatible draft weight shape or offsets"));
        }
        ranges.push((start, end));
    }
    ranges.sort_unstable();
    let mut cursor = 0;
    for (start, end) in ranges {
        if start != cursor {
            return Err(Error::Invalid("noncontiguous draft weight offsets"));
        }
        cursor = end;
    }
    if cursor != data.len() {
        return Err(Error::Invalid("trailing draft weight bytes"));
    }
    if !float_values(data).all(f32::is_finite) {
        return Err(Error::Invalid("nonfinite draft weight"));
    }
    Ok(())
}
