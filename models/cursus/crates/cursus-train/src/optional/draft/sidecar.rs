use std::{io::Write, path::Path};

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::draft::{DraftHead, DraftWeights};
use serde::{Deserialize, Serialize};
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
        Inventory::new(self.config.head).validate_head(&self.head)?;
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
        config.validate()?;
        if !is_digest(baseline_sha256) || bytes.len() < 32 {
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
        let velocity = decode_velocity(config, &header.momentum, state, device)?;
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
            || self.momentum.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(Error::Invalid("incompatible draft sidecar"));
        }
        Ok(())
    }
}

fn decode_velocity(
    config: TrainConfig,
    names: &[String],
    mut state: &[u8],
    device: &Device,
) -> Result<Values> {
    let inventory = Inventory::new(config.head);
    let mut decoded = Values::new();
    for name in names {
        let [a, b] =
            inventory.shape(name).ok_or(Error::Invalid("unknown draft momentum parameter"))?;
        let values = a * b;
        let (bytes, remaining) = state
            .split_at_checked(values.saturating_mul(4))
            .ok_or(Error::Invalid("truncated draft momentum"))?;
        let flat: Vec<_> =
            bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        if flat.iter().any(|value| !value.is_finite()) {
            return Err(Error::Invalid("nonfinite draft momentum"));
        }
        decoded.insert(name.clone(), Tensor::from_data(TensorData::new(flat, [values]), device));
        state = remaining;
    }
    if !state.is_empty() {
        return Err(Error::Invalid("trailing draft momentum bytes"));
    }
    Ok(decoded)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WeightLayout {
    dtype: String,
    shape: [usize; 2],
    data_offsets: [usize; 2],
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
    let mut tensors: std::collections::BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(header)?;
    tensors.remove("__metadata__");
    if tensors.len() != 4 {
        return Err(Error::Invalid("incomplete draft weight inventory"));
    }
    let mut ranges = Vec::with_capacity(tensors.len());
    for (name, record) in tensors {
        let layout: WeightLayout = serde_json::from_value(record)?;
        if layout.dtype != "F32" {
            return Err(Error::Invalid("draft weights require f32 precision"));
        }
        let [start, end] = layout.data_offsets;
        let [rows, columns] = layout.shape;
        if inventory.shape(&name) != Some(layout.shape)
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
    if data
        .chunks_exact(4)
        .any(|bytes| !f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).is_finite())
    {
        return Err(Error::Invalid("nonfinite draft weight"));
    }
    Ok(())
}
