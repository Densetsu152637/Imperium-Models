use cursus_model::looped::TrainingLane;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    manifest::{is_digest, sha256},
};

const VERSION: u32 = 1;
const MAX_LAYOUT_BYTES: usize = 16 << 20;

/// Layout pinned independently of the supplied token IDs. The run pins this extension digest,
/// and the extension pins the pre-existing input manifest digest.
pub struct TrainingLayout {
    batches: Vec<Vec<Lane>>,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u32,
    input_sha256: String,
    microbatches: Vec<Vec<Lane>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lane {
    ids_sha256: String,
    segment_starts: Vec<usize>,
    observed: Vec<bool>,
}

/// Borrowed lanes and masks reconciled with one checked layout and the delivered IDs.
pub struct BoundStep<'a> {
    batches: Vec<Vec<TrainingLane<'a>>>,
}

impl BoundStep<'_> {
    /// Delivers checked lanes and their original metadata in microbatch order.
    pub fn microbatches(&self) -> impl Iterator<Item = &[TrainingLane<'_>]> {
        self.batches.iter().map(Vec::as_slice)
    }
}

impl TrainingLayout {
    /// Checks version, artifact identity, input manifest identity and declared positions.
    pub fn parse(bytes: &[u8], expected_sha256: &str, expected_input_sha256: &str) -> Result<Self> {
        if bytes.len() > MAX_LAYOUT_BYTES
            || sha256(bytes) != expected_sha256
            || !is_digest(expected_input_sha256)
        {
            return Err(Error::Invalid("training layout size or digest differs"));
        }
        let header: Header = serde_json::from_slice(bytes)?;
        if header.version != VERSION
            || header.input_sha256 != expected_input_sha256
            || header.microbatches.is_empty()
            || header.microbatches.iter().any(Vec::is_empty)
        {
            return Err(Error::Invalid("training layout version or input differs"));
        }
        for lane in header.microbatches.iter().flatten() {
            lane.validate()?;
        }
        Ok(Self { batches: header.microbatches, sha256: expected_sha256.into() })
    }

    /// Exact immutable layout artifact digest for selector binding and reporting.
    pub fn digest(&self) -> &str {
        &self.sha256
    }

    /// Binds each delivered lane to its own independently pinned IDs and frozen metadata.
    pub fn bind<'a>(&'a self, microbatches: &[&[&'a [usize]]]) -> Result<BoundStep<'a>> {
        if microbatches.len() != self.batches.len() {
            return Err(Error::Invalid("training layout microbatch count differs"));
        }
        let batches = microbatches
            .iter()
            .zip(&self.batches)
            .map(|(&ids, layout)| {
                if ids.len() != layout.len() {
                    return Err(Error::Invalid("training layout lane count differs"));
                }
                ids.iter().zip(layout).map(|(&tokens, lane)| lane.bind(tokens)).collect()
            })
            .collect::<Result<_>>()?;
        Ok(BoundStep { batches })
    }
}

impl Lane {
    fn validate(&self) -> Result<()> {
        let segments = &self.segment_starts;
        if !is_digest(&self.ids_sha256)
            || segments.windows(2).any(|pair| pair[0] >= pair[1])
            || segments
                .iter()
                .any(|&offset| offset == 0 || self.observed.get(offset - 1) != Some(&false))
        {
            return Err(Error::Invalid("incompatible training layout boundary or observation"));
        }
        Ok(())
    }

    fn bind<'a>(&'a self, tokens: &'a [usize]) -> Result<TrainingLane<'a>> {
        if tokens.len().checked_sub(1) != Some(self.observed.len())
            || lane_digest(tokens)? != self.ids_sha256
        {
            return Err(Error::Invalid("training layout lane IDs differ"));
        }
        Ok(TrainingLane { tokens, segment_starts: &self.segment_starts, observed: &self.observed })
    }
}

/// Canonical ordered lane digest. IDs are unsigned 32-bit words in little-endian order, following
/// the ASCII domain tag and NUL. The enclosing checked artifact binds the lane's position.
pub fn lane_digest(ids: &[usize]) -> Result<String> {
    let mut digest = Sha256::new();
    digest.update(b"cursus-lane-ids-v1\0");
    for &id in ids {
        let id = u32::try_from(id).map_err(|_| Error::Invalid("training ID exceeds u32"))?;
        digest.update(id.to_le_bytes());
    }
    Ok(hex::encode(digest.finalize()))
}
