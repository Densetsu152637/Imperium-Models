//! Step 7's metrics on a held-out slice: token reconstruction accuracy, exact-block rate and
//! codebook use per level.
//!
//! A held-out window is `seq + 1` tokens; its first `seq` tokens are cut into blocks from the
//! window's start (the alignment the hybrid sees), each block is encoded to its codes, decoded
//! from all levels back to tokens (the decoder's argmax), and compared with the original.

use burn::module::Module;
use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::Serialize;

use super::PilotModel;
use crate::data::{Corpus, Slice};
use crate::error::Result;

/// How a level's codebook is used by a slice's blocks.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CodebookUse {
    pub level: usize,
    /// Code positions per block at this level.
    pub codes_per_block: usize,
    pub entries: usize,
    /// Codes emitted at this level over the slice.
    pub codes: u64,
    /// Distinct entries emitted.
    pub used: usize,
    /// `used / entries`. Bounded above by `codes / entries` on a small slice.
    pub use_fraction: f64,
    /// `exp(entropy) / entries` of the emitted codes' distribution: 1 means uniform use.
    pub perplexity_fraction: f64,
}

/// One slice's scores.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SliceReport {
    pub slice: String,
    pub windows: usize,
    pub blocks: u64,
    pub tokens: u64,
    /// Share of tokens the decoder reproduces exactly from the codes.
    pub token_accuracy: f64,
    /// Share of blocks reproduced exactly, all of their tokens.
    pub exact_block_rate: f64,
    pub codebooks: Vec<CodebookUse>,
}

/// Counts of codes per level over a stream of batches.
pub(crate) struct CodeCounts {
    levels: Vec<usize>,
    entries: usize,
    counts: Vec<Vec<u64>>,
}

impl CodeCounts {
    pub(crate) fn new(levels: &[usize], entries: usize) -> Self {
        Self {
            levels: levels.to_vec(),
            entries,
            counts: levels.iter().map(|_| vec![0; entries]).collect(),
        }
    }

    /// Adds codes `[n, Σℓ]` (row-major host values), levels coarse to fine within a row.
    pub(crate) fn add(&mut self, codes: &[i64]) {
        let width: usize = self.levels.iter().sum();
        for row in codes.chunks(width) {
            let mut at = 0;
            for (k, &n) in self.levels.iter().enumerate() {
                for &c in &row[at..at + n] {
                    self.counts[k][c as usize] += 1;
                }
                at += n;
            }
        }
    }

    pub(crate) fn report(&self) -> Vec<CodebookUse> {
        self.counts
            .iter()
            .enumerate()
            .map(|(k, counts)| {
                let total: u64 = counts.iter().sum();
                let used = counts.iter().filter(|&&c| c > 0).count();
                let entropy: f64 = counts
                    .iter()
                    .filter(|&&c| c > 0)
                    .map(|&c| {
                        let p = c as f64 / total as f64;
                        -p * p.ln()
                    })
                    .sum();
                CodebookUse {
                    level: k,
                    codes_per_block: self.levels[k],
                    entries: self.entries,
                    codes: total,
                    used,
                    use_fraction: used as f64 / self.entries as f64,
                    perplexity_fraction: entropy.exp() / self.entries as f64,
                }
            })
            .collect()
    }
}

/// Blocks `[sequences * seq / block, block]` from the first `seq` tokens of each row.
pub fn blocks_of(rows: &[Vec<u16>], seq: usize, block: usize, device: &Device) -> Tensor<2, Int> {
    let mut data = Vec::with_capacity(rows.len() * seq);
    for r in rows {
        data.extend(r[..seq].iter().map(|&t| t as i32));
    }
    Tensor::from_data(TensorData::new(data, [rows.len() * seq / block, block]), device)
}

fn host_ints<const D: usize>(t: Tensor<D, Int>) -> Vec<i64> {
    t.into_data().convert::<i64>().try_to_vec::<i64>().expect("int tensor")
}

/// Scores the first `limit` windows of `slice` (all when 0), `micro` windows at a time.
/// Returns None for an empty slice.
pub fn evaluate_slice(
    model: &PilotModel,
    corpus: &Corpus,
    slice: &Slice,
    limit: usize,
    micro: usize,
    device: &Device,
) -> Result<Option<SliceReport>> {
    let n = if limit == 0 { slice.len() } else { limit.min(slice.len()) };
    if n == 0 {
        return Ok(None);
    }
    // Evaluation records no autograd graph: a plain copy of the model on the plain device, so
    // a chunk's activations (the decoder's [blocks, L, vocab] logits above all) are freed as
    // soon as the chunk's results are read, not held for a backward that never comes.
    let model = &model.valid();
    let device = &device.clone().without_autodiff();
    let tok = model.tokenizer();
    let block = tok.levels().last().copied().expect("levels");
    let seq = corpus.seq;
    let entries = tok.codebook(0).dims()[0];
    let mut counts = CodeCounts::new(tok.levels(), entries);
    let (mut blocks, mut correct, mut exact) = (0u64, 0u64, 0u64);
    for chunk in slice.windows[..n].chunks(micro.max(1)) {
        let rows = corpus.read_windows(chunk)?;
        let input = blocks_of(&rows, seq, block, device);
        let (codes, drafted) = model.reconstruct_tokens(input.clone());
        counts.add(&host_ints(codes));
        let (want, got) = (host_ints(input), host_ints(drafted));
        for (w, g) in want.chunks(block).zip(got.chunks(block)) {
            let same = w.iter().zip(g).filter(|(a, b)| a == b).count();
            correct += same as u64;
            exact += (same == block) as u64;
            blocks += 1;
        }
    }
    let tokens = blocks * block as u64;
    Ok(Some(SliceReport {
        slice: slice.name.clone(),
        windows: n,
        blocks,
        tokens,
        token_accuracy: correct as f64 / tokens as f64,
        exact_block_rate: exact as f64 / blocks as f64,
        codebooks: counts.report(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_counts_split_levels_and_measure_use() {
        let mut c = CodeCounts::new(&[1, 2], 4);
        // Two blocks of 3 codes: level 0 uses 0 then 0; level 1 uses 1, 2 then 3, 3.
        c.add(&[0, 1, 2, 0, 3, 3]);
        let r = c.report();
        assert_eq!((r[0].codes, r[0].used), (2, 1));
        assert_eq!((r[1].codes, r[1].used), (4, 3));
        assert!((r[0].perplexity_fraction - 0.25).abs() < 1e-12);
        // Level 1: counts 1, 1, 2 over 4 entries.
        let h = -(0.25f64 * 0.25f64.ln() * 2.0 + 0.5 * 0.5f64.ln());
        assert!((r[1].perplexity_fraction - h.exp() / 4.0).abs() < 1e-12);
    }
}
