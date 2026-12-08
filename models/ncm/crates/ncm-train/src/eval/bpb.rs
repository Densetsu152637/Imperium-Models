//! Held-out bits per byte.
//!
//! `bits per byte = Σ nll / ln 2 / Σ bytes` over the scored tokens, with `nll` in nats. The
//! scored tokens of a window of `seq + 1` tokens are the positions `p` with
//! `max(skip, predictor.first()) <= p < seq` for every predictor, so the token baseline, the
//! fallback decoder and both hybrid paths are scored on the same tokens (the default `skip` of
//! 32 is the hybrid's block length: the first block and the fallback's first concepts are
//! context only). Slices are the ones [`crate::data::HeldOut`] defines.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::bytes::TokenBytes;
use super::predict::Predictor;
use crate::data::{Corpus, HeldOut, Slice};
use crate::error::Result;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BpbOptions {
    /// Window positions below this are context only.
    pub skip: usize,
    /// Windows per slice (all when 0).
    pub limit: usize,
}

impl Default for BpbOptions {
    fn default() -> Self {
        Self { skip: 32, limit: 0 }
    }
}

/// Summed negative log-likelihood over scored tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Bpb {
    pub windows: u64,
    pub tokens: u64,
    pub bytes: u64,
    /// Total negative log-likelihood in nats.
    pub nats: f64,
}

impl Bpb {
    pub fn bits_per_byte(&self) -> f64 {
        if self.bytes == 0 {
            f64::NAN
        } else {
            self.nats / std::f64::consts::LN_2 / self.bytes as f64
        }
    }

    pub fn nats_per_token(&self) -> f64 {
        if self.tokens == 0 { f64::NAN } else { self.nats / self.tokens as f64 }
    }

    pub fn add(&mut self, other: &Bpb) {
        self.windows += other.windows;
        self.tokens += other.tokens;
        self.bytes += other.bytes;
        self.nats += other.nats;
    }
}

/// Bits per byte of `windows` (each `seq + 1` tokens, equal lengths), in micro-batches.
pub fn windows_bpb(
    pred: &dyn Predictor,
    windows: &[Vec<u16>],
    bytes: &TokenBytes,
    opts: &BpbOptions,
) -> Result<Bpb> {
    let mut out = Bpb::default();
    let Some(first_len) = windows.first().map(Vec::len) else { return Ok(out) };
    let seq = first_len - 1;
    let from = opts.skip.max(pred.first());
    let scored = pred.score(windows, from, false)?;
    for (w, s) in windows.iter().zip(&scored) {
        let start = from.max(s.first);
        let end = seq.min(s.first + s.nll.len());
        if start < end {
            for (i, nll) in s.nll[start - s.first..end - s.first].iter().enumerate() {
                out.nats += f64::from(*nll);
                out.tokens += 1;
                out.bytes += u64::from(bytes.bytes_of(w[start + i]));
            }
        }
        out.windows += 1;
    }
    Ok(out)
}

/// Bits per byte on one held-out slice.
pub fn slice_bpb(
    pred: &dyn Predictor,
    corpus: &Corpus,
    slice: &Slice,
    bytes: &TokenBytes,
    opts: &BpbOptions,
) -> Result<Bpb> {
    let n = if opts.limit == 0 { slice.len() } else { opts.limit.min(slice.len()) };
    let mut total = Bpb::default();
    for chunk in slice.windows[..n].chunks(pred.micro_batch().max(1)) {
        let rows = corpus.read_windows(chunk)?;
        total.add(&windows_bpb(pred, &rows, bytes, opts)?);
    }
    Ok(total)
}

/// Bits per byte on every non-empty slice of the held-out set, by slice name.
pub fn heldout_bpb(
    pred: &dyn Predictor,
    corpus: &Corpus,
    held: &HeldOut,
    bytes: &TokenBytes,
    opts: &BpbOptions,
) -> Result<BTreeMap<String, Bpb>> {
    let mut out = BTreeMap::new();
    for slice in held.slices.iter().filter(|s| !s.is_empty()) {
        out.insert(slice.name.clone(), slice_bpb(pred, corpus, slice, bytes, opts)?);
    }
    Ok(out)
}
