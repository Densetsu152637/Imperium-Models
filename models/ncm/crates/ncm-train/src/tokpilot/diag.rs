//! The per-level diagnostic of a frozen tokenizer (an export of the pilot): the decoder's token
//! accuracy from the encoder's exact, unquantised latents, and after each quantiser level, with
//! the relative residual `||z - ẑ_k|| / ||z||` each level leaves. It separates the decoder's
//! own ceiling (the unquantised row) from what the quantiser loses (the levels).

use burn::tensor::{Device, Tensor};
use serde::Serialize;

use super::PilotModel;
use super::eval::blocks_of;
use crate::data::{Corpus, Slice};
use crate::error::Result;

/// One row of the table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LevelRow {
    /// `unquantised`, or `level k`.
    pub after: String,
    /// Code positions of the level (0 for the unquantised row).
    pub positions: usize,
    pub token_accuracy: f64,
    /// Relative residual of the latent (0 for the unquantised row).
    pub residual: f64,
}

/// The table for the first `windows` windows of `slice`, at most `micro` windows per batch.
pub fn level_table(
    model: &PilotModel,
    corpus: &Corpus,
    slice: &Slice,
    windows: usize,
    micro: usize,
    device: &Device,
) -> Result<Vec<LevelRow>> {
    let tok = model.tokenizer();
    let depth = tok.levels().len();
    let block = tok.levels().last().copied().expect("levels");
    let n = windows.min(slice.len());
    // Sums over batches: correct tokens and squared residual per row (0: unquantised).
    let mut correct = vec![0u64; depth + 1];
    let mut residual = vec![0f64; depth + 1];
    let (mut tokens, mut norm) = (0u64, 0f64);
    let sq = |t: Tensor<3>| t.powf_scalar(2.0).sum().into_scalar::<f32>() as f64;
    for chunk in slice.windows[..n].chunks(micro.max(1)) {
        let rows = corpus.read_windows(chunk)?;
        let blocks = blocks_of(&rows, corpus.seq, block, device);
        let want = blocks.clone().into_data().convert::<i64>().try_to_vec::<i64>().expect("ints");
        let hits = |zhat: Tensor<3>| -> u64 {
            let got = tok
                .draft(zhat, model.embedding())
                .into_data()
                .convert::<i64>()
                .try_to_vec::<i64>()
                .expect("ints");
            got.iter().zip(&want).filter(|(a, b)| a == b).count() as u64
        };
        let z = tok.encode_latents(blocks);
        tokens += want.len() as u64;
        norm += sq(z.clone());
        correct[0] += hits(z.clone());
        let q = tok.quantise(z.clone());
        let mut sum: Option<Tensor<3>> = None;
        for (k, level) in q.levels.iter().enumerate() {
            let s = match sum.take() {
                Some(s) => s + level.contribution.clone(),
                None => level.contribution.clone(),
            };
            correct[k + 1] += hits(s.clone());
            residual[k + 1] += sq(z.clone() - s.clone());
            sum = Some(s);
        }
    }
    let mut table = vec![LevelRow {
        after: "unquantised".into(),
        positions: 0,
        token_accuracy: correct[0] as f64 / tokens as f64,
        residual: 0.0,
    }];
    for k in 0..depth {
        table.push(LevelRow {
            after: format!("level {k}"),
            positions: tok.levels()[k],
            token_accuracy: correct[k + 1] as f64 / tokens as f64,
            residual: (residual[k + 1] / norm).sqrt(),
        });
    }
    Ok(table)
}
