//! Teacher-forced scoring and next-token logits for the model kinds.
//!
//! A [`Predictor`] reads a window of `len` tokens (the model's input is the first `len - 1`) and
//! returns, for the positions it can score at or after `from`, the negative log-likelihood of
//! the true token and its argmax. Each kind's own structure decides which positions it scores:
//!
//! | predictor | scores positions | what the nll is |
//! |---|---|---|
//! | [`TokPredictor`] | `1..len` | exact next-token likelihood |
//! | [`FallbackPredictor`] | `k..len - 1` | exact (`NcmLm::forward`) |
//! | [`HybridArPredictor`] | `0..len - 1` | exact; every block's ẑ is 0, no known prefix |
//! | [`HybridBoundPredictor`] | `0..len - 1` | the parallel path's upper bound: the token decoder's nll given ẑ(enc(x)), plus the block's code nll spread evenly over its tokens |
//!
//! The bound holds because `p(x) >= p(enc(x), x)`: `-log p(x) <= -log p_gen(enc(x)) - log p_tok(x
//! | ẑ(enc(x)))` (plan.md, step 6), with the generator's levels teacher-forced and no corruption.

use burn::module::Module;
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
use ncm_model::hybrid::{HybridLm, TrainPlan};
use ncm_model::{NcmLm, TokenLm};

use crate::error::{Error, Result};

/// Scores of one window: positions `first..first + nll.len()`.
#[derive(Debug, Clone, PartialEq)]
pub struct Scored {
    pub first: usize,
    /// Negative log-likelihood (nats) of the true token at each scored position.
    pub nll: Vec<f32>,
    /// The model's argmax at each scored position (empty when not requested).
    pub argmax: Vec<u16>,
}

impl Scored {
    pub fn end(&self) -> usize {
        self.first + self.nll.len()
    }

    pub fn covers(&self, positions: std::ops::Range<usize>) -> bool {
        positions.start >= self.first && positions.end <= self.end()
    }

    /// The nll at window position `p`.
    pub fn nll_at(&self, p: usize) -> f32 {
        self.nll[p - self.first]
    }

    /// The argmax at window position `p` (needs argmax scores).
    pub fn argmax_at(&self, p: usize) -> u16 {
        self.argmax[p - self.first]
    }
}

pub trait Predictor {
    /// The first window position the kind can score.
    fn first(&self) -> usize;

    /// Windows per forward pass.
    fn micro_batch(&self) -> usize {
        1
    }

    /// Scores equal-length `windows` (at most [`Self::micro_batch`]) at positions `>= from`.
    fn score_batch(&self, windows: &[&[u16]], from: usize, argmax: bool) -> Result<Vec<Scored>>;

    /// Scores any number of equal-length windows in micro-batches.
    fn score(&self, windows: &[Vec<u16>], from: usize, argmax: bool) -> Result<Vec<Scored>> {
        let mut out = Vec::with_capacity(windows.len());
        for chunk in windows.chunks(self.micro_batch().max(1)) {
            let refs: Vec<&[u16]> = chunk.iter().map(Vec::as_slice).collect();
            out.extend(self.score_batch(&refs, from, argmax)?);
        }
        Ok(out)
    }
}

/// Next-token logits of a prefix, for generation. Each call is a forward pass over the whole
/// prefix (no cache), which suits the short outputs it serves (tool calls, generative
/// perplexity samples), not long contexts.
pub trait NextToken {
    fn vocab(&self) -> usize;

    /// The logits (or log-probabilities) of the token after `prefix`.
    fn next_logits(&self, prefix: &[u16]) -> Result<Vec<f32>>;
}

fn host_f32<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.detach().into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 tensor")
}

fn host_i64<const D: usize>(t: Tensor<D, Int>) -> Vec<i64> {
    t.into_data().convert::<i64>().try_to_vec::<i64>().expect("int tensor")
}

fn int_tensor(rows: &[Vec<i32>], device: &Device) -> Tensor<2, Int> {
    let (b, n) = (rows.len(), rows.first().map_or(0, Vec::len));
    let flat: Vec<i32> = rows.iter().flatten().copied().collect();
    Tensor::<2, Int>::from_data(TensorData::new(flat, [b, n]), device)
}

fn check_equal(windows: &[&[u16]]) -> Result<usize> {
    let len = windows.first().map_or(0, |w| w.len());
    if len < 2 || windows.iter().any(|w| w.len() != len) {
        return Err(Error::Config("windows must be equal in length and at least 2 tokens".into()));
    }
    Ok(len)
}

/// Scores from logits `[b, m, V]` whose row `i` predicts window position `first + i`.
fn from_logits(
    logits: Tensor<3>,
    windows: &[&[u16]],
    first: usize,
    argmax: bool,
    device: &Device,
) -> Vec<Scored> {
    let [b, m, _] = logits.dims();
    let rows: Vec<Vec<i32>> =
        windows.iter().map(|w| w[first..first + m].iter().map(|&t| t as i32).collect()).collect();
    let targets = int_tensor(&rows, device).unsqueeze_dim::<3>(2);
    // The log-softmax runs in f32 whatever the model's dtype, so bits per byte is not rounded.
    let lp = log_softmax(logits.cast(FloatDType::F32), 2);
    let nll = host_f32(lp.clone().gather(2, targets).neg().reshape([b, m]));
    let best = if argmax { host_i64(lp.argmax(2).reshape([b, m])) } else { Vec::new() };
    (0..b)
        .map(|r| Scored {
            first,
            nll: nll[r * m..(r + 1) * m].to_vec(),
            argmax: if argmax {
                best[r * m..(r + 1) * m].iter().map(|&t| t as u16).collect()
            } else {
                Vec::new()
            },
        })
        .collect()
}

fn empty(b: usize, first: usize) -> Vec<Scored> {
    (0..b).map(|_| Scored { first, nll: Vec::new(), argmax: Vec::new() }).collect()
}

fn inputs(windows: &[&[u16]], n: usize, device: &Device) -> Tensor<2, Int> {
    let rows: Vec<Vec<i32>> =
        windows.iter().map(|w| w[..n].iter().map(|&t| t as i32).collect()).collect();
    int_tensor(&rows, device)
}

// ------------------------------------------------------------------------------------ token

/// The token baseline.
pub struct TokPredictor<'a> {
    pub model: &'a TokenLm,
    pub device: Device,
    pub micro_batch: usize,
}

impl Predictor for TokPredictor<'_> {
    fn first(&self) -> usize {
        1
    }

    fn micro_batch(&self) -> usize {
        self.micro_batch
    }

    fn score_batch(&self, windows: &[&[u16]], from: usize, argmax: bool) -> Result<Vec<Scored>> {
        // Scoring records no autograd graph: a plain copy of the model on the plain device.
        let model = self.model.valid();
        let device = self.device.clone().without_autodiff();
        let len = check_equal(windows)?;
        let n = len - 1;
        let first = from.max(1);
        if first > n {
            return Ok(empty(windows.len(), first));
        }
        let logits = model.forward(inputs(windows, n, &device), None);
        // Row i predicts position i + 1.
        let logits = logits.narrow(1, first - 1, n - first + 1);
        Ok(from_logits(logits, windows, first, argmax, &device))
    }
}

/// The token baseline's next-token logits.
pub struct TokNext<'a> {
    pub model: &'a TokenLm,
    pub device: Device,
    pub vocab: usize,
}

impl NextToken for TokNext<'_> {
    fn vocab(&self) -> usize {
        self.vocab
    }

    fn next_logits(&self, prefix: &[u16]) -> Result<Vec<f32>> {
        // Scoring records no autograd graph: a plain copy of the model on the plain device.
        let model = self.model.valid();
        let device = self.device.clone().without_autodiff();
        if prefix.is_empty() {
            return Err(Error::Config("a prefix needs at least one token".into()));
        }
        let logits = model.forward(inputs(&[prefix], prefix.len(), &device), None);
        let last = logits.narrow(1, prefix.len() - 1, 1).reshape([self.vocab]);
        Ok(host_f32(last))
    }
}

// ---------------------------------------------------------------------------------- fallback

/// The fallback decoder (`NcmLm`, k tokens per concept).
pub struct FallbackPredictor<'a> {
    pub model: &'a NcmLm,
    pub device: Device,
    pub micro_batch: usize,
}

impl Predictor for FallbackPredictor<'_> {
    fn first(&self) -> usize {
        self.model.concept_size()
    }

    fn micro_batch(&self) -> usize {
        self.micro_batch
    }

    fn score_batch(&self, windows: &[&[u16]], from: usize, argmax: bool) -> Result<Vec<Scored>> {
        // Scoring records no autograd graph: a plain copy of the model on the plain device.
        let model = self.model.valid();
        let device = self.device.clone().without_autodiff();
        let len = check_equal(windows)?;
        let (n, k) = (len - 1, model.concept_size());
        if !n.is_multiple_of(k) || n < 2 * k {
            return Err(Error::Config(format!("the fallback reads a multiple of k = {k} tokens")));
        }
        let first = from.max(k);
        if first >= n {
            return Ok(empty(windows.len(), first));
        }
        // Row i predicts position i + k.
        let logits = model.forward(inputs(windows, n, &device));
        let logits = logits.narrow(1, first - k, n - first);
        Ok(from_logits(logits, windows, first, argmax, &device))
    }
}

/// The fallback decoder's next-token logits: a prefix under k tokens is left-padded with id 0, and
/// the prefix is padded to whole concepts (the
/// padding sits after the position asked about, which the model cannot see).
pub struct FallbackNext<'a> {
    pub model: &'a NcmLm,
    pub device: Device,
    pub vocab: usize,
}

impl NextToken for FallbackNext<'_> {
    fn vocab(&self) -> usize {
        self.vocab
    }

    fn next_logits(&self, prefix: &[u16]) -> Result<Vec<f32>> {
        // Scoring records no autograd graph: a plain copy of the model on the plain device.
        let model = self.model.valid();
        let device = self.device.clone().without_autodiff();
        let k = model.concept_size();
        // A prompt shorter than one concept is left-padded with the end-of-text id (0), as if
        // it began a document.
        let mut head = vec![0u16; k.saturating_sub(prefix.len())];
        head.extend_from_slice(prefix);
        let (prefix, m) = (head.as_slice(), head.len());
        let padded = super::align_up(m + 1, k).max(2 * k);
        let mut window = prefix.to_vec();
        window.resize(padded, 0);
        let logits = model.forward(inputs(&[&window], padded, &device));
        Ok(host_f32(logits.narrow(1, m - k, 1).reshape([self.vocab])))
    }
}

// ------------------------------------------------------------------------------------ hybrid

fn block_codes(model: &HybridLm, tokens: Tensor<2, Int>) -> Tensor<2, Int> {
    let [b, n] = tokens.dims();
    let l = model.config().block;
    model.tokenizer().encode(tokens.reshape([b * n / l, l]))
}

fn whole_blocks(model: &HybridLm, n: usize) -> Result<usize> {
    let l = model.config().block;
    if !n.is_multiple_of(l) {
        return Err(Error::Config(format!("the hybrid reads whole blocks of {l} tokens")));
    }
    Ok(n / l)
}

/// The hybrid's autoregressive path: every block's ẑ is zero (`TrainPlan.zero`) and no block has
/// a known prefix. The likelihood is exact.
pub struct HybridArPredictor<'a> {
    pub model: &'a HybridLm,
    pub device: Device,
    pub micro_batch: usize,
}

impl HybridArPredictor<'_> {
    fn plan(&self, b: usize, nb: usize, codes: Tensor<2, Int>) -> TrainPlan {
        TrainPlan {
            known: vec![0; b * nb],
            zero: vec![true; b * nb],
            cond_codes: codes,
            select: None,
        }
    }
}

impl Predictor for HybridArPredictor<'_> {
    fn first(&self) -> usize {
        0
    }

    fn micro_batch(&self) -> usize {
        self.micro_batch
    }

    fn score_batch(&self, windows: &[&[u16]], from: usize, argmax: bool) -> Result<Vec<Scored>> {
        // Scoring records no autograd graph: a plain copy of the model on the plain device.
        let model = self.model.valid();
        let device = self.device.clone().without_autodiff();
        let len = check_equal(windows)?;
        let n = len - 1;
        let nb = whole_blocks(&model, n)?;
        if from >= n {
            return Ok(empty(windows.len(), from));
        }
        let tokens = inputs(windows, n, &device);
        let codes = block_codes(&model, tokens.clone());
        let plan = self.plan(windows.len(), nb, codes.clone());
        if argmax {
            // The full log-probabilities: row t is the distribution of token t.
            let out = model.forward_train(tokens, codes, &plan);
            let logp = out.token_logp.narrow(1, from, n - from);
            Ok(from_logits_rows(logp, windows, from, &device))
        } else {
            let out = model.forward_train_targets(tokens, codes, &plan);
            let logp = host_f32(out.token_target_logp);
            Ok((0..windows.len())
                .map(|r| Scored {
                    first: from,
                    nll: logp[r * n + from..(r + 1) * n].iter().map(|x| -x).collect(),
                    argmax: Vec::new(),
                })
                .collect())
        }
    }
}

/// Like [`from_logits`] with row `i` predicting position `first + i`, argmax always on.
fn from_logits_rows(
    logp: Tensor<3>,
    windows: &[&[u16]],
    first: usize,
    device: &Device,
) -> Vec<Scored> {
    from_logits(logp, windows, first, true, device)
}

/// The hybrid's autoregressive next-token log-probabilities.
pub struct HybridArNext<'a> {
    pub model: &'a HybridLm,
    pub device: Device,
    pub vocab: usize,
}

impl NextToken for HybridArNext<'_> {
    fn vocab(&self) -> usize {
        self.vocab
    }

    fn next_logits(&self, prefix: &[u16]) -> Result<Vec<f32>> {
        // Scoring records no autograd graph: a plain copy of the model on the plain device.
        let model = self.model.valid();
        let device = self.device.clone().without_autodiff();
        let (m, l) = (prefix.len(), model.config().block);
        let padded = super::align_up(m + 1, l);
        let mut window = prefix.to_vec();
        window.resize(padded, 0);
        let tokens = inputs(&[&window], padded, &device);
        let codes = block_codes(&model, tokens.clone());
        let nb = padded / l;
        let plan = TrainPlan {
            known: vec![0; nb],
            zero: vec![true; nb],
            cond_codes: codes.clone(),
            select: None,
        };
        let out = model.forward_train(tokens, codes, &plan);
        Ok(host_f32(out.token_logp.narrow(1, m, 1).reshape([self.vocab])))
    }
}

/// The hybrid parallel path's upper bound on the likelihood (see the module docs).
pub struct HybridBoundPredictor<'a> {
    pub model: &'a HybridLm,
    pub device: Device,
    pub micro_batch: usize,
}

impl Predictor for HybridBoundPredictor<'_> {
    fn first(&self) -> usize {
        0
    }

    fn micro_batch(&self) -> usize {
        self.micro_batch
    }

    fn score_batch(&self, windows: &[&[u16]], from: usize, _argmax: bool) -> Result<Vec<Scored>> {
        // Scoring records no autograd graph: a plain copy of the model on the plain device.
        let model = self.model.valid();
        let device = self.device.clone().without_autodiff();
        let len = check_equal(windows)?;
        let n = len - 1;
        let nb = whole_blocks(&model, n)?;
        let h = model.config().clone();
        let l = h.block;
        let b = windows.len();
        let tokens = inputs(windows, n, &device);
        let codes = block_codes(&model, tokens.clone());
        let plan = TrainPlan::exact(codes.clone());
        let out = model.forward_train_targets(tokens, codes.clone(), &plan);
        let tok_nll = host_f32(out.token_target_logp.neg());
        // The generator's code nll per block, summed over levels and positions.
        let mut code_nll: Option<Tensor<1>> = None;
        for (k, logits) in out.code_logits.into_iter().enumerate() {
            let target =
                codes.clone().narrow(1, h.level_offset(k), h.levels[k]).unsqueeze_dim::<3>(2);
            let per_block = log_softmax(logits.cast(FloatDType::F32), 2)
                .gather(2, target)
                .neg()
                .sum_dim(1)
                .reshape([b * nb]);
            code_nll = Some(match code_nll {
                Some(s) => s + per_block,
                None => per_block,
            });
        }
        let code_nll = host_f32(code_nll.expect("at least one level"));
        let from = from.min(n);
        Ok((0..b)
            .map(|r| Scored {
                first: from,
                nll: (from..n)
                    .map(|p| tok_nll[r * n + p] + code_nll[r * nb + p / l] / l as f32)
                    .collect(),
                argmax: Vec::new(),
            })
            .collect())
    }
}
