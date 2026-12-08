//! Scoring sequences with the frozen teacher and turning its log-probabilities into cache
//! entries ([`entries_from_logp`]), and the whole pass that writes a cache ([`build_cache`]).

use std::path::Path;

use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Distribution, FloatDType, Tensor};
use ncm_model::weights::{load_weights, read_config};
use ncm_model::{Config, TokenLm};

use super::cache::{CacheHeader, CacheWriter, Record, Selection, fingerprint};
use crate::data::Corpus;
use crate::error::{Error, Result};
use crate::mode::Batch;
use crate::rng::hash2;

/// The teacher: the token baseline saved at `path` (its config is in the file), on `device`
/// ([`crate::trainer::base_device`]).
/// Returns it with its vocabulary size. The device must not be an autodiff one: the teacher
/// keeps no gradient state.
pub fn load_teacher(path: &Path, device: &Device, dtype: FloatDType) -> Result<(TokenLm, usize)> {
    let config = read_config(path)
        .map_err(|e| Error::Config(format!("teacher {}: {e}", path.display())))?
        .ok_or_else(|| Error::Config(format!("teacher {} carries no config", path.display())))?;
    let Config::Tok(tok) = config else {
        return Err(Error::Config(format!("teacher {} is not a token baseline", path.display())));
    };
    let vocab = tok.vocab_size;
    let model = TokenLm::new(&tok, device);
    let model = load_weights(model, path, dtype)
        .map_err(|e| Error::Config(format!("teacher {}: {e}", path.display())))?;
    Ok((model, vocab))
}

/// The `k` entries of each row of the log-probabilities `logp` `[rows, V]`, flattened row-major
/// `[rows * k]`: ids and probabilities `q`. `seed` drives `Selection::Sampled` (the same seed
/// and shape give the same draws on a device).
pub fn entries_from_logp(
    logp: Tensor<2>,
    k: usize,
    selection: Selection,
    seed: u64,
) -> (Vec<u16>, Vec<f32>) {
    let [rows, vocab] = logp.dims();
    assert!(k >= 1 && k <= vocab, "k = {k} entries of a vocabulary of {vocab}");
    assert!(vocab <= usize::from(u16::MAX) + 1, "ids are stored as u16");
    let ints = |t: Tensor<2, burn::tensor::Int>| -> Vec<i32> {
        t.into_data().convert::<i32>().try_into_vec::<i32>().expect("int ids")
    };
    match selection {
        Selection::TopK => {
            let (vals, idx) = logp.topk_with_indices(k, 1);
            let p = vals.exp();
            let q = p.clone() / p.sum_dim(1);
            let weights = q.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32");
            (ints(idx).into_iter().map(|i| i as u16).collect(), weights)
        }
        Selection::Sampled => {
            let device = logp.device();
            device.seed(seed);
            // Gumbel-max: argmax(logp + g) with g = -ln(-ln u) is a draw from softmax(logp).
            let draws: Vec<Tensor<2, burn::tensor::Int>> = (0..k)
                .map(|_| {
                    let u = Tensor::<2>::random(
                        [rows, vocab],
                        Distribution::Uniform(0.0, 1.0),
                        &device,
                    )
                    .clamp(1e-20, 1.0 - 1e-7);
                    let g = u.log().neg().log().neg();
                    (logp.clone() + g).argmax(1)
                })
                .collect();
            let drawn = ints(Tensor::cat(draws, 1));
            let (mut ids, mut weights) =
                (Vec::with_capacity(rows * k), Vec::with_capacity(rows * k));
            for row in drawn.chunks(k) {
                let mut sorted: Vec<i32> = row.to_vec();
                sorted.sort_unstable();
                let mut entries = 0;
                for run in sorted.chunk_by(|a, b| a == b) {
                    ids.push(run[0] as u16);
                    weights.push(run.len() as f32 / k as f32);
                    entries += 1;
                }
                ids.extend(std::iter::repeat_n(0u16, k - entries));
                weights.extend(std::iter::repeat_n(0.0f32, k - entries));
            }
            (ids, weights)
        }
    }
}

/// What a cache pass covers.
pub struct CacheJob<'a> {
    pub teacher: &'a TokenLm,
    pub vocab: usize,
    pub corpus: &'a Corpus,
    /// The run's data seed (the student's `seed`) and the sequences scored: `first..first + n`.
    pub data_seed: u64,
    pub first: u64,
    pub sequences: u64,
    /// Positions per sequence.
    pub seq: usize,
    /// Sequences per teacher forward pass.
    pub micro_batch: usize,
    pub k: usize,
    pub selection: Selection,
    pub draw_seed: u64,
    /// Positions whose `[V]` log-probabilities are materialised at once.
    pub chunk_positions: usize,
}

/// Scores `job`'s sequences with the teacher and writes the cache at `out`. Returns the header.
pub fn build_cache(job: &CacheJob<'_>, device: &Device, out: &Path) -> Result<CacheHeader> {
    let header = CacheHeader {
        vocab: job.vocab,
        seq: job.seq,
        k: job.k,
        selection: job.selection,
        first: job.first,
        sequences: job.sequences,
        data_seed: job.data_seed,
        draw_seed: job.draw_seed,
    };
    let mut writer = CacheWriter::create(out, header.clone())?;
    let mut done = 0u64;
    while done < job.sequences {
        let n = job.micro_batch.min((job.sequences - done) as usize);
        let first = job.first + done;
        let rows = job.corpus.read_train(job.data_seed, first, n)?;
        let batch = Batch::from_windows(&rows, device, first, 0);
        let logits = job.teacher.forward(batch.input.clone(), None);
        let [_, positions, vocab] = logits.dims();
        if positions != job.seq || vocab != job.vocab {
            return Err(Error::Data(format!(
                "the teacher returned [{positions}, {vocab}] logits for sequences of {} \
                 positions and a vocabulary of {}",
                job.seq, job.vocab
            )));
        }
        for (b, window) in rows.iter().enumerate() {
            let sequence = first + b as u64;
            let (mut ids, mut weights) = (Vec::new(), Vec::new());
            for start in (0..positions).step_by(job.chunk_positions.max(1)) {
                let len = job.chunk_positions.max(1).min(positions - start);
                let part = logits
                    .clone()
                    .narrow(0, b, 1)
                    .narrow(1, start, len)
                    .cast(FloatDType::F32)
                    .reshape([len, vocab]);
                let seed = hash2(hash2(job.draw_seed, sequence), start as u64);
                let (i, w) = entries_from_logp(log_softmax(part, 1), job.k, job.selection, seed);
                ids.extend(i);
                weights.extend(w);
            }
            // The teacher's output at position t is the distribution of token t + 1; the
            // student's token decoder at position t predicts token t (it reads token t - 1). So
            // the student's position t takes the teacher's position t - 1, and position 0 (no
            // teacher context) carries k zero-weight entries.
            let k = job.k;
            ids.splice(0..0, std::iter::repeat_n(0u16, k));
            weights.splice(0..0, std::iter::repeat_n(0.0f32, k));
            ids.truncate(positions * k);
            weights.truncate(positions * k);
            let input: Vec<i32> = window[..job.seq].iter().map(|&t| t as i32).collect();
            writer.push(&Record { fingerprint: fingerprint(&input), ids, weights })?;
        }
        done += n as u64;
    }
    writer.finish()?;
    Ok(header)
}
