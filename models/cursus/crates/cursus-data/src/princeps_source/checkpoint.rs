use std::collections::BTreeMap;

use cursus_model::looped::{LOOP_WEIGHTS_VERSION, LoopConfig, LoopWeights, WeightCounts};
use serde::de::{Error, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use super::SourceError;

const MAX_HEADER_BYTES: usize = 64 << 20;
const MAX_MIDDLE_PASSES: usize = 4096;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(super) enum DType {
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "F16")]
    F16,
    #[serde(rename = "BF16")]
    Bf16,
}

impl DType {
    fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TensorSpec {
    pub dtype: DType,
    pub shape: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorHeader {
    dtype: DType,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Deserialize)]
struct Metadata {
    cursus_format: String,
    cursus_config: String,
}

#[derive(Default)]
struct Header {
    metadata: Option<Metadata>,
    tensors: BTreeMap<String, TensorHeader>,
}

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a safetensors header with unique names")
            }

            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Header, M::Error> {
                let mut header = Header::default();
                while let Some(name) = map.next_key::<String>()? {
                    if name == "__metadata__" {
                        if header.metadata.is_some() {
                            return Err(M::Error::duplicate_field("__metadata__"));
                        }
                        header.metadata = Some(map.next_value()?);
                    } else if header.tensors.insert(name, map.next_value()?).is_some() {
                        return Err(M::Error::custom("duplicate tensor"));
                    }
                }
                Ok(header)
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

fn malformed(reason: impl Into<String>) -> SourceError {
    SourceError::Checkpoint(reason.into())
}

fn header(bytes: &[u8]) -> Result<(Header, usize), SourceError> {
    let size_bytes = bytes.first_chunk::<8>().ok_or_else(|| malformed("truncated header size"))?;
    let size = usize::try_from(u64::from_le_bytes(*size_bytes))
        .ok()
        .filter(|&size| size <= MAX_HEADER_BYTES)
        .ok_or_else(|| malformed("invalid header size"))?;
    let end = size_bytes.len() + size;
    let json = bytes.get(size_bytes.len()..end).ok_or_else(|| malformed("truncated header"))?;
    let header = serde_json::from_slice(json).map_err(|error| malformed(error.to_string()))?;
    Ok((header, bytes.len() - end))
}

pub(super) fn check(
    bytes: Vec<u8>,
    config: &LoopConfig,
    expected: &BTreeMap<String, TensorSpec>,
) -> Result<LoopWeights, SourceError> {
    let (header, payload_len) = header(&bytes)?;
    check_descriptor(header.metadata.as_ref(), config)?;
    check_inventory(&header.tensors, expected, payload_len, config)?;
    Ok(LoopWeights { version: LOOP_WEIGHTS_VERSION, config: config.clone(), tensors: bytes })
}

fn check_descriptor(metadata: Option<&Metadata>, config: &LoopConfig) -> Result<(), SourceError> {
    let metadata = metadata.ok_or_else(|| malformed("missing Cursus descriptor"))?;
    let format = format!("cursus-loop-v{LOOP_WEIGHTS_VERSION}");
    if metadata.cursus_format != format {
        return Err(malformed("unsupported Cursus checkpoint format"));
    }
    let stored: LoopConfig = serde_json::from_str(&metadata.cursus_config)
        .map_err(|error| malformed(error.to_string()))?;
    if &stored != config || config.middle_passes > MAX_MIDDLE_PASSES {
        return Err(malformed("Cursus architecture or logical depth differs"));
    }
    Ok(())
}

fn check_inventory(
    tensors: &BTreeMap<String, TensorHeader>,
    expected: &BTreeMap<String, TensorSpec>,
    payload_len: usize,
    config: &LoopConfig,
) -> Result<(), SourceError> {
    if tensors.len() != expected.len() {
        return Err(malformed("tensor inventory count differs"));
    }
    let counts = config.weights().map_err(|error| malformed(error.to_string()))?;
    let architecture = architecture_shapes(config, &counts);
    if tensors.len() != architecture.len() {
        return Err(malformed("tensor inventory count differs from the native architecture"));
    }
    let mut param_count = 0usize;
    let mut ranges = Vec::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        let spec =
            expected.get(name).ok_or_else(|| malformed(format!("unapproved tensor {name}")))?;
        if tensor.shape != spec.shape || tensor.dtype != spec.dtype {
            return Err(malformed(format!("shape or dtype differs for {name}")));
        }
        if architecture.get(name) != Some(&tensor.shape) {
            return Err(malformed(format!("native architecture has no matching shape for {name}")));
        }
        let (start, end, parameters) = tensor_extent(tensor)?;
        param_count = param_count
            .checked_add(parameters)
            .ok_or_else(|| malformed("tensor count overflow"))?;
        ranges.push((start, end));
    }

    ranges.sort_unstable();
    let mut consumed = 0;
    for (start, end) in ranges {
        if start != consumed || end > payload_len {
            return Err(malformed("tensor data has a gap, overlap or out-of-file offset"));
        }
        consumed = end;
    }
    if consumed != payload_len || param_count != counts.unique {
        return Err(malformed("native tensor payload size differs"));
    }
    Ok(())
}

// Cursus loop-v1 stores the same six parameters per dense block for both schedules.
// Derive shapes from the native descriptor rather than trusting either presented inventory.
fn architecture_shapes(config: &LoopConfig, counts: &WeightCounts) -> BTreeMap<String, Vec<usize>> {
    let LoopConfig { vocab, width, head_dim, kv_heads, ff, .. } = *config;
    let mut shapes = BTreeMap::from([
        ("emb.weight".into(), vec![vocab, width]),
        ("norm.gamma".into(), vec![width]),
    ]);
    let blocks = ["lead".into(), "tail".into()]
        .into_iter()
        .chain((0..counts.stored_blocks - 2).map(|index| format!("middle.{index}")));
    for block in blocks {
        let fields = [
            ("n1.gamma", vec![width]),
            ("attn.qkv.weight", vec![width, width + 2 * kv_heads * head_dim]),
            ("attn.o.weight", vec![width, width]),
            ("n2.gamma", vec![width]),
            ("mlp.gate_up.weight", vec![width, 2 * ff]),
            ("mlp.down.weight", vec![ff, width]),
        ];
        shapes.extend(fields.into_iter().map(|(name, shape)| (format!("{block}.{name}"), shape)));
    }
    shapes
}

fn tensor_extent(tensor: &TensorHeader) -> Result<(usize, usize, usize), SourceError> {
    let [start, end] = tensor.data_offsets;
    let parameters = tensor.shape.iter().try_fold(1usize, |count, size| count.checked_mul(*size));
    let parameters = parameters
        .filter(|&count| count != 0)
        .ok_or_else(|| malformed("invalid tensor dimension"))?;
    if end.checked_sub(start) != parameters.checked_mul(tensor.dtype.bytes()) || end <= start {
        return Err(malformed("tensor byte length differs"));
    }
    Ok((start, end, parameters))
}
