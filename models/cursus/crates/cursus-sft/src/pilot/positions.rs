use cursus_train::manifest::{ByteRange, TokenShard, sha256};
use serde::Serialize;

use super::Result;

#[derive(Serialize)]
struct ShardPositions<'a> {
    shard_index: usize,
    object_sha256: &'a str,
    range: ByteRange,
    tokens: usize,
    segment_starts: Vec<usize>,
    observed: Vec<bool>,
}

pub(super) struct Layout {
    pub tokens: usize,
    pub segment_starts: Vec<usize>,
}

impl Layout {
    /// Each start follows at least one token in the previous checked document.
    fn into_positions(self, index: usize, shard: &TokenShard) -> ShardPositions<'_> {
        let mut observed = vec![true; self.tokens - 1];
        for &start in &self.segment_starts {
            // Query start - 1 would otherwise predict the first token of another document.
            observed[start - 1] = false;
        }
        ShardPositions {
            shard_index: index,
            object_sha256: &shard.sha256,
            range: shard.range,
            tokens: self.tokens,
            segment_starts: self.segment_starts,
            observed,
        }
    }
}

#[derive(Serialize)]
struct Positions<'a> {
    version: &'static str,
    input_sha256: &'a str,
    checked_input_sha256: &'a str,
    evidence_sha256: &'a str,
    train: Vec<ShardPositions<'a>>,
}

pub(super) struct CheckedPositions {
    pub bytes: Vec<u8>,
    pub sha256: String,
}

pub(super) fn serialize(
    manifest: &[u8],
    checked_input_sha256: &str,
    evidence_sha256: &str,
    token_shards: &[TokenShard],
    train_layouts: Vec<(usize, Layout)>,
) -> Result<CheckedPositions> {
    let train = train_layouts
        .into_iter()
        .map(|(index, layout)| layout.into_positions(index, &token_shards[index]))
        .collect();
    let bytes = serde_json::to_vec(&Positions {
        version: "princeps-pilot-positions/1",
        input_sha256: &sha256(manifest),
        checked_input_sha256,
        evidence_sha256,
        train,
    })?;
    let sha256 = sha256(&bytes);
    Ok(CheckedPositions { bytes, sha256 })
}
