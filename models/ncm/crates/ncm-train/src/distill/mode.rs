//! The `distill` train mode (8i): the cached teacher distribution as a KL term on the hybrid's
//! token decoder.
//!
//! `[mode] name = "distill"`, `[mode.params] cache = "runs/teacher/teacher-cache.bin", weight = 1.0`.
//!
//! [`TrainMode::transform_inputs`] reads each row's record (by run sequence number), checks its
//! fingerprint against the window, and hands the ids to the forward pass
//! ([`Batch::sparse_ids`]); [`TrainMode::extra_loss`] adds `weight * KL(q || p)` with `p` the
//! decoder's log-probabilities at those ids. A sequence the cache does not cover, or a window
//! it was not scored on, stops the run with a message (the hooks cannot return errors), so a
//! cache must be built for at least the run's sequences and the run's data seed.

use burn::tensor::{FloatDType, Int, Tensor, TensorData};
use serde_json::{Value, json};

use super::cache::{CacheReader, Selection, fingerprint};
use crate::error::{Error, Result};
use crate::kinds::hybrid::{HybridKind, HybridOut};
use crate::mode::{Batch, ModeCx, TrainMode};

pub struct DistillMode {
    reader: CacheReader,
    weight: f32,
    /// The weights `q` of the current micro-batch, `[B, N, k]`, set by `transform_inputs`.
    pending: Option<Tensor<3>>,
}

impl DistillMode {
    pub fn open(path: &std::path::Path, weight: f32) -> Result<Self> {
        Ok(Self { reader: CacheReader::open(path)?, weight, pending: None })
    }

    fn from_params(params: &toml::Table) -> Result<Self> {
        let path = params.get("cache").and_then(|v| v.as_str()).ok_or_else(|| {
            Error::Config("distill mode: `cache` (the cache file) is required".into())
        })?;
        let weight = match params.get("weight") {
            None => 1.0,
            Some(v) => v
                .as_float()
                .or_else(|| v.as_integer().map(|i| i as f64))
                .filter(|w| *w >= 0.0)
                .ok_or_else(|| {
                    Error::Config("distill mode: weight must be a number >= 0".into())
                })?,
        };
        Self::open(std::path::Path::new(path), weight as f32)
    }

    pub fn selection(&self) -> Selection {
        self.reader.header().selection
    }
}

/// The constructor registered for the hybrid kind.
pub fn ctor(params: &toml::Table) -> Result<Box<dyn TrainMode<HybridKind>>> {
    Ok(Box::new(DistillMode::from_params(params)?))
}

/// `mean over positions of Σ_k q_k (ln q_k - logp_k)` for the student's log-probabilities
/// `logp` `[B, N, k]` at the cached ids and the cached distribution `q` `[B, N, k]` (zero
/// weights, the padding of repeated draws and of position 0, contribute nothing). The KL of `q`
/// against the student's distribution, whose other tokens carry `q = 0`. With `selected`
/// (`[B, N, 1]`, 1 at the positions the student trains on, 8j) only those positions count and
/// the mean is over them.
///
/// The `q ln q` term is constant in the student; for `sampled` entries it is the empirical
/// entropy of the draws, so the logged KL of a sampled cache is shifted by it (the gradient is
/// not).
pub fn sparse_kl(logp: Tensor<3>, q: Tensor<3>, selected: Option<Tensor<3>>) -> Tensor<1> {
    let logp = logp.cast(FloatDType::F32);
    let q = q.cast(FloatDType::F32);
    let mut term = q.clone() * (q.clamp_min(1e-30).log() - logp);
    let [b, n, _] = term.dims();
    let mut count = (b * n) as f32;
    if let Some(sel) = selected {
        count = ncm_model::ordered::ordered_sum(sel.clone()).into_scalar::<f32>().max(1.0);
        term = term * sel;
    }
    ncm_model::ordered::ordered_sum(term).div_scalar(count)
}

impl TrainMode<HybridKind> for DistillMode {
    fn name(&self) -> &str {
        "distill"
    }

    fn transform_inputs(&mut self, cx: &mut ModeCx<'_>, mut batch: Batch) -> Batch {
        let [b, n] = batch.input.dims();
        let k = self.reader.header().k;
        let input: Vec<i32> =
            batch.input.clone().into_data().convert::<i32>().try_into_vec().expect("int tokens");
        let (mut ids, mut weights) = (Vec::with_capacity(b * n * k), Vec::with_capacity(b * n * k));
        for row in 0..b {
            let sequence = batch.first_sequence + row as u64;
            let header = self.reader.header();
            if header.seq != n {
                panic!(
                    "distill cache holds sequences of {} positions, the run's are {n}",
                    header.seq
                );
            }
            let record = self.reader.read(sequence).unwrap_or_else(|e| {
                panic!("distill: {e}; build the cache for this run's sequences")
            });
            if record.fingerprint != fingerprint(&input[row * n..(row + 1) * n]) {
                panic!(
                    "distill: sequence {sequence} is not the window the cache was scored on \
                     (another data seed or data directory?)"
                );
            }
            ids.extend(record.ids.iter().map(|&i| i32::from(i)));
            weights.extend(record.weights);
        }
        batch.sparse_ids =
            Some(Tensor::<3, Int>::from_data(TensorData::new(ids, [b, n, k]), cx.device));
        self.pending = Some(Tensor::<3>::from_data(TensorData::new(weights, [b, n, k]), cx.device));
        batch
    }

    fn extra_loss(
        &mut self,
        _cx: &mut ModeCx<'_>,
        out: &HybridOut,
        _batch: &Batch,
    ) -> Option<Tensor<1>> {
        let q = self.pending.take().expect("transform_inputs ran before the forward pass");
        let vocab = self.reader.header().vocab;
        assert!(
            out.vocab() == vocab,
            "distill: the cache's teacher has a vocabulary of {vocab}, the model's is {}",
            out.vocab()
        );
        let logp = out.sparse_logp().expect("the forward pass gathered the cached ids");
        Some(sparse_kl(logp.clone(), q, out.selected_positions()) * self.weight)
    }

    fn step_fields(&self) -> Option<Value> {
        let h = self.reader.header();
        Some(json!({ "distill_weight": self.weight, "distill_k": h.k }))
    }
}
