use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{AMBIGUOUS_STARTS, SPAN};
use crate::{Error, Result};

/// Analysis and synthesis convention stored in the N-PAIR artifact.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TableKind {
    /// Pair average and repeat synthesis.
    Mean,
    /// Signed difference and opposite synthesis on the eight ambiguous pairs.
    Signed,
}

/// Expectations from the independently pinned trial configuration.
pub struct TablePin<'a> {
    /// The N-PAIR payload digest, as recorded by the table producer.
    pub sha256: &'a str,
    /// Expected analysis and synthesis convention.
    pub kind: TableKind,
    /// Expected number of dictionary rows.
    pub codes: usize,
    /// Expected decoder width.
    pub width: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u32,
    kind: TableKind,
    gain: f64,
    codes: usize,
    dim: usize,
    span: usize,
    ambiguous_starts: [usize; 8],
    sha256: String,
    enabled: bool,
}

/// Validated, disabled-on-disk N-PAIR table with a fixed unit of one 32-ID span.
pub struct PairTable {
    pub(super) kind: TableKind,
    pub(super) width: usize,
    pub(super) codes: usize,
    dictionary: Vec<f64>,
}

impl PairTable {
    /// Reads v1's sorted JSON header and little-endian f32 dictionary.
    /// Loading the artifact does not select an arm.
    pub fn load(bytes: &[u8], pin: TablePin<'_>) -> Result<Self> {
        let split = bytes
            .iter()
            .take(4096)
            .position(|&byte| byte == b'\n')
            .ok_or(Error::Invalid("missing N-PAIR header"))?;
        let header: Header = serde_json::from_slice(&bytes[..split])?;
        let body = &bytes[split + 1..];
        if header.version != 1
            || header.enabled
            || header.kind != pin.kind
            || header.gain != 0.25
            || header.codes != pin.codes
            || header.dim != pin.width
            || header.codes == 0
            || header.dim == 0
            || header.span != SPAN
            || header.ambiguous_starts != AMBIGUOUS_STARTS
            || pin.codes.checked_mul(pin.width).and_then(|n| n.checked_mul(4)) != Some(body.len())
        {
            return Err(Error::Invalid("incompatible N-PAIR table"));
        }
        let mut digest = Sha256::new();
        digest.update(header.canonical());
        digest.update(body);
        if header.sha256 != pin.sha256 || header.sha256 != hex::encode(digest.finalize()) {
            return Err(Error::Invalid("N-PAIR table digest differs"));
        }
        let dictionary: Vec<_> = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| f64::from(f32::from_le_bytes(word)) * 0.25)
            .collect();
        if dictionary.iter().any(|value| !value.is_finite()) {
            return Err(Error::Invalid("nonfinite N-PAIR dictionary"));
        }
        Ok(Self { kind: header.kind, width: header.dim, codes: header.codes, dictionary })
    }

    pub(super) fn code(&self, query: &[f64], permute: bool) -> &[f64] {
        let mut best = (f64::INFINITY, &self.dictionary[..self.width]);
        for code in self.dictionary.chunks_exact(self.width) {
            // Same argmin as squared Euclidean distance, with the common query norm removed.
            let distance: f64 = code
                .iter()
                .enumerate()
                .map(|(i, &value)| {
                    let (column, sign) = coordinate(self.width, i, permute);
                    let value = sign * value;
                    value * value - 2.0 * query[column] * value
                })
                .sum();
            // A tie keeps the lower index, including collisions between equal codes.
            if distance < best.0 {
                best = (distance, code);
            }
        }
        best.1
    }
}

impl Header {
    fn canonical(&self) -> String {
        let kind = match self.kind {
            TableKind::Mean => "mean",
            TableKind::Signed => "signed",
        };
        // Python's sorted-key JSON header before the digest and enable fields are inserted.
        format!(
            "{{\"ambiguous_starts\": [0, 6, 8, 14, 16, 22, 24, 30], \"codes\": {}, \
             \"dim\": {}, \"gain\": 0.25, \"kind\": \"{kind}\", \"span\": 32, \"version\": 1}}",
            self.codes, self.dim
        )
    }
}

pub(super) fn coordinate(width: usize, i: usize, permute: bool) -> (usize, f64) {
    if permute { (width - 1 - i, if i.is_multiple_of(2) { 1.0 } else { -1.0 }) } else { (i, 1.0) }
}
