use std::io::Read;

use sha2::{Digest, Sha256};

use crate::{Error, Result, manifest::TokenShard};

const BUFFER_BYTES: usize = 16 * 1024;

#[derive(Clone, Copy)]
pub(crate) enum StageEvent {
    Boundary,
    Read(usize),
    Retained(usize),
}

/// Retained bytes from a verified immutable object. Peak streaming scratch is fixed.
pub(super) fn retain(
    spec: &TokenShard,
    mut reader: impl Read,
    mut meter: impl FnMut(StageEvent) -> Result<()>,
) -> Result<Box<[u8]>> {
    let mut range = Vec::new();
    range
        .try_reserve_exact(spec.range.end - spec.range.start)
        .map_err(|_| Error::Admission("staged range allocation exceeds available memory"))?;
    let mut hash = Sha256::new();
    let mut offset = 0;
    let mut block = [0; BUFFER_BYTES];
    while offset < spec.bytes {
        meter(StageEvent::Boundary)?;
        let limit = (spec.bytes - offset).min(block.len());
        let count = reader.read(&mut block[..limit])?;
        meter(StageEvent::Read(count))?;
        if count == 0 {
            return Err(Error::Admission("staged object is shorter than its approved size"));
        }
        hash.update(&block[..count]);
        let end = offset + count;
        let start_copy = offset.max(spec.range.start);
        let end_copy = end.min(spec.range.end);
        if start_copy < end_copy {
            range.extend_from_slice(&block[start_copy - offset..end_copy - offset]);
            meter(StageEvent::Retained(end_copy - start_copy))?;
        }
        offset = end;
    }
    meter(StageEvent::Boundary)?;
    let tail = reader.read(&mut block[..1])?;
    meter(StageEvent::Read(tail))?;
    if tail != 0 || hex::encode(hash.finalize()) != spec.sha256 {
        return Err(Error::Admission("staged object identity differs"));
    }
    Ok(range.into_boxed_slice())
}

/// Upper bound for peak retained input plus the streaming read buffer.
pub(super) fn resident_bytes<'a>(mut shards: impl Iterator<Item = &'a TokenShard>) -> Result<u64> {
    shards.try_fold(BUFFER_BYTES as u64, |total, shard| {
        total
            .checked_add((shard.range.end - shard.range.start) as u64)
            .ok_or(Error::Invalid("staged residency overflow"))
    })
}
