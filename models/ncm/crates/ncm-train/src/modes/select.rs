//! Arm 8j, block-selective supervision: in block-AR training the encoder and backbone run on
//! every block, but the token decoder, its memory attention and the head run on a fraction `f`
//! of blocks, chosen per micro-batch by this mode and handed to the kind as the block mask
//! ([`TrainMode::block_mask`], `[b, nb]`, true = trained; the hybrid kind turns it into
//! [`TrainPlan::select`](ncm_model::hybrid::TrainPlan::select)).
//!
//! `[mode] name = "select"`, `[mode.params]`:
//!
//! | key | default | meaning |
//! | --- | ------- | ------- |
//! | `fraction` | 0.6 | `f`, in (0, 1]; 1 selects every block |
//! | `strategy` | `"random"` | `random`, `stats` or `reference` |
//! | `block` | 32 | tokens per block (the model's `hybrid.block`) |
//! | `seed` | 0 | mixed into every random draw and tie-break |
//! | `reference_weights` | none | `reference`: a token-baseline weight file (`save_weights`) |
//! | `reference_dtype` | `"bf16"` | `reference`: `bf16` or `f32` |
//! | `prefer` | `"surprising"` | `reference`: `surprising` (highest loss) or `predictable` |
//!
//! * **random**: blocks are drawn by a hash of (seed, first sequence, block index), the arm's
//!   control.
//! * **stats**: CPU statistics only. A block whose content was already seen (in this
//!   micro-batch or among the last [`RECENT`] blocks) is a duplicate and ranks last; the rest
//!   rank by mean bigram surprisal under running unigram and hashed-bigram counts (a block is
//!   scored before its own counts are added), highest first, so boilerplate, which the counts
//!   predict well, is dropped.
//! * **reference**: a reference language model (the 20M token baseline) scores each block's mean
//!   cross-entropy on a plain (`valid()`, no autograd state) copy; the highest-loss blocks are
//!   kept (or the lowest, with `prefer = "predictable"`). Loaded lazily on the first batch.
//!
//! The count per micro-batch carries the rounding: after `seen` blocks the mode has selected
//! `round(f * seen)` of them (at least one per batch), so the selected fraction over a run is
//! within one block of `f` and f = 1 selects all. Ties break by the hash. Every draw is a pure
//! function of the batch and the mode's checkpointed state, so a resumed run selects what an
//! uninterrupted one would.

use std::collections::{HashSet, VecDeque};

use burn::tensor::activation::log_softmax;
use burn::tensor::{Bool, Device, FloatDType, Tensor, TensorData};
use ncm_model::weights::{load_weights, read_config};
use ncm_model::{Config, TokenLm};
use serde_json::{Value, json};

use crate::error::{Error, Result};
use crate::kind::TrainKind;
use crate::kinds::hybrid::HybridKind;
use crate::mode::{Batch, BlockMask, ModeCx, TrainMode};
use crate::rng::hash2;

/// Blocks remembered for duplicate detection (`stats`).
pub const RECENT: usize = 4096;
/// Buckets of the unigram and the hashed bigram counts (`stats`).
const BUCKETS: usize = 1 << 16;
/// Pseudo-count of the unigram back-off in the bigram estimate.
const BACKOFF: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    Random,
    Stats,
    Reference,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelectConfig {
    pub fraction: f64,
    pub strategy: Strategy,
    pub block: usize,
    pub seed: u64,
    pub reference_weights: Option<String>,
    pub reference_bf16: bool,
    pub prefer_surprising: bool,
}

impl SelectConfig {
    pub fn from_params(params: &toml::Table) -> Result<Self> {
        let num = |key: &str, default: f64| -> Result<f64> {
            match params.get(key) {
                None => Ok(default),
                Some(v) => v
                    .as_float()
                    .or_else(|| v.as_integer().map(|i| i as f64))
                    .ok_or_else(|| Error::Config(format!("select mode: {key} must be a number"))),
            }
        };
        let text = |key: &str| params.get(key).and_then(|v| v.as_str()).map(str::to_owned);
        let fraction = num("fraction", 0.6)?;
        if !(fraction > 0.0 && fraction <= 1.0) {
            return Err(Error::Config("select mode: fraction must be in (0, 1]".into()));
        }
        let block = num("block", 32.0)? as usize;
        if block == 0 {
            return Err(Error::Config("select mode: block must be positive".into()));
        }
        let strategy = match text("strategy").as_deref().unwrap_or("random") {
            "random" => Strategy::Random,
            "stats" => Strategy::Stats,
            "reference" => Strategy::Reference,
            other => {
                return Err(Error::Config(format!(
                    "select mode: strategy `{other}` is not random, stats or reference"
                )));
            }
        };
        let reference_weights = text("reference_weights");
        if strategy == Strategy::Reference && reference_weights.is_none() {
            return Err(Error::Config("select mode: `reference` needs reference_weights".into()));
        }
        let reference_bf16 = match text("reference_dtype").as_deref().unwrap_or("bf16") {
            "bf16" => true,
            "f32" => false,
            other => {
                return Err(Error::Config(format!(
                    "select mode: reference_dtype `{other}` is not bf16 or f32"
                )));
            }
        };
        let prefer_surprising = match text("prefer").as_deref().unwrap_or("surprising") {
            "surprising" => true,
            "predictable" => false,
            other => {
                return Err(Error::Config(format!(
                    "select mode: prefer `{other}` is not surprising or predictable"
                )));
            }
        };
        Ok(Self {
            fraction,
            strategy,
            block,
            seed: num("seed", 0.0)? as u64,
            reference_weights,
            reference_bf16,
            prefer_surprising,
        })
    }
}

/// Running statistics of the `stats` strategy.
#[derive(Default)]
struct Stats {
    uni: Vec<u32>,
    bi: Vec<u32>,
    total: u64,
    recent: VecDeque<u64>,
    recent_set: HashSet<u64>,
}

fn block_hash(block: &[i64]) -> u64 {
    block.iter().fold(0x5151_u64, |h, &t| hash2(h, t as u64))
}

fn bigram_bucket(prev: i64, t: i64) -> usize {
    (hash2(prev as u64, t as u64) as usize) % BUCKETS
}

impl Stats {
    fn new() -> Self {
        Self { uni: vec![0; BUCKETS], bi: vec![0; BUCKETS], ..Self::default() }
    }

    /// Mean bigram surprisal of a block under the counts so far (nats per token).
    fn surprisal(&self, block: &[i64]) -> f64 {
        let n = self.total as f64 + BUCKETS as f64;
        let p_uni = |t: i64| (self.uni[t as usize % BUCKETS] as f64 + 1.0) / n;
        let mut sum = 0.0;
        for w in block.windows(2) {
            let (prev, t) = (w[0], w[1]);
            let c_prev = self.uni[prev as usize % BUCKETS] as f64;
            let p =
                (self.bi[bigram_bucket(prev, t)] as f64 + BACKOFF * p_uni(t)) / (c_prev + BACKOFF);
            sum -= p.ln();
        }
        sum / block.len().saturating_sub(1).max(1) as f64
    }

    fn add(&mut self, block: &[i64]) {
        for &t in block {
            self.uni[t as usize % BUCKETS] += 1;
        }
        self.total += block.len() as u64;
        for w in block.windows(2) {
            self.bi[bigram_bucket(w[0], w[1])] += 1;
        }
    }

    fn remember(&mut self, hash: u64) {
        if self.recent_set.insert(hash) {
            self.recent.push_back(hash);
            if self.recent.len() > RECENT
                && let Some(old) = self.recent.pop_front()
            {
                self.recent_set.remove(&old);
            }
        }
    }

    fn to_json(&self) -> Value {
        let sparse = |v: &[u32]| -> Vec<[u64; 2]> {
            v.iter()
                .enumerate()
                .filter(|(_, c)| **c > 0)
                .map(|(i, c)| [i as u64, *c as u64])
                .collect()
        };
        json!({
            "uni": sparse(&self.uni), "bi": sparse(&self.bi), "total": self.total,
            "recent": self.recent.iter().copied().collect::<Vec<u64>>(),
        })
    }

    fn restore(&mut self, v: &Value) -> Result<()> {
        let bad = || Error::Checkpoint("select mode: malformed statistics".into());
        let load = |key: &str, into: &mut Vec<u32>| -> Result<()> {
            into.iter_mut().for_each(|c| *c = 0);
            for pair in v.get(key).and_then(Value::as_array).ok_or_else(bad)? {
                let (i, c) = (pair[0].as_u64().ok_or_else(bad)?, pair[1].as_u64().ok_or_else(bad)?);
                *into.get_mut(i as usize).ok_or_else(bad)? = c as u32;
            }
            Ok(())
        };
        load("uni", &mut self.uni)?;
        load("bi", &mut self.bi)?;
        self.total = v.get("total").and_then(Value::as_u64).ok_or_else(bad)?;
        self.recent.clear();
        self.recent_set.clear();
        for h in v.get("recent").and_then(Value::as_array).ok_or_else(bad)? {
            self.remember(h.as_u64().ok_or_else(bad)?);
        }
        Ok(())
    }
}

pub struct SelectMode {
    cfg: SelectConfig,
    /// Blocks seen and blocks selected so far (the rounding carry).
    seen: u64,
    selected: u64,
    stats: Option<Stats>,
    reference: Option<TokenLm>,
}

impl SelectMode {
    pub fn new(cfg: SelectConfig) -> Self {
        let stats = (cfg.strategy == Strategy::Stats).then(Stats::new);
        Self { cfg, seen: 0, selected: 0, stats, reference: None }
    }

    pub fn from_params(params: &toml::Table) -> Result<Self> {
        Ok(Self::new(SelectConfig::from_params(params)?))
    }

    /// The share of blocks selected so far.
    pub fn selected_fraction(&self) -> f64 {
        if self.seen == 0 { 0.0 } else { self.selected as f64 / self.seen as f64 }
    }

    /// How many of `total` blocks to select now: the carry keeps `selected` at `round(f * seen)`.
    fn quota(&self, total: usize) -> usize {
        let want = (self.cfg.fraction * (self.seen + total as u64) as f64).round() as i64;
        (want - self.selected as i64).clamp(1, total as i64) as usize
    }

    fn jitter(&self, first_sequence: u64, index: usize) -> u64 {
        hash2(hash2(self.cfg.seed, first_sequence), index as u64)
    }

    /// Per-block scores, higher = more wanted, `[b * nb]` row-major.
    fn scores(&mut self, cx: &ModeCx<'_>, batch: &Batch, nb: usize) -> Result<Vec<f64>> {
        let [b, _] = batch.input.dims();
        match self.cfg.strategy {
            Strategy::Random => Ok(vec![0.0; b * nb]),
            Strategy::Stats => {
                let tokens = batch
                    .input
                    .clone()
                    .into_data()
                    .convert::<i64>()
                    .try_to_vec::<i64>()
                    .expect("ints");
                let stats = self.stats.as_mut().expect("stats strategy");
                let blocks: Vec<&[i64]> = tokens.chunks(self.cfg.block).collect();
                let mut scores = Vec::with_capacity(blocks.len());
                let mut batch_hashes = HashSet::new();
                for block in &blocks {
                    let h = block_hash(block);
                    let duplicate = stats.recent_set.contains(&h) || !batch_hashes.insert(h);
                    scores.push(if duplicate { f64::NEG_INFINITY } else { stats.surprisal(block) });
                }
                // Counts and memory are updated after the whole batch is scored.
                for block in &blocks {
                    stats.add(block);
                    stats.remember(block_hash(block));
                }
                Ok(scores)
            }
            Strategy::Reference => self.reference_scores(cx.device, batch, nb),
        }
    }

    fn load_reference(&mut self, device: &Device) -> Result<()> {
        if self.reference.is_some() {
            return Ok(());
        }
        let path =
            std::path::PathBuf::from(self.cfg.reference_weights.as_deref().expect("checked"));
        let cfg = match read_config(&path).map_err(|e| Error::Config(format!("reference: {e}")))? {
            Some(Config::Tok(c)) => c,
            _ => {
                return Err(Error::Config(format!(
                    "reference {}: needs a token-baseline weight file with its config",
                    path.display()
                )));
            }
        };
        let plain = device.clone().without_autodiff();
        let dtype = if self.cfg.reference_bf16 { FloatDType::BF16 } else { FloatDType::F32 };
        let model = load_weights(TokenLm::new(&cfg, &plain), &path, dtype)
            .map_err(|e| Error::Config(format!("reference: {e}")))?;
        self.reference = Some(model);
        Ok(())
    }

    /// Mean cross-entropy of each block under the reference model, plain forward, one sequence
    /// at a time (the logits of a long row are large); one host read per micro-batch.
    fn reference_scores(&mut self, device: &Device, batch: &Batch, nb: usize) -> Result<Vec<f64>> {
        self.load_reference(device)?;
        let model = self.reference.as_ref().expect("loaded");
        let [b, n] = batch.input.dims();
        let l = self.cfg.block;
        let mut per_row = Vec::with_capacity(b);
        for r in 0..b {
            let input = batch.input.clone().narrow(0, r, 1).inner();
            let target = batch.target.clone().narrow(0, r, 1).inner();
            let logits = model.forward(input, None);
            let logp = log_softmax(logits.cast(FloatDType::F32), 2)
                .gather(2, target.unsqueeze_dim::<3>(2))
                .reshape([nb, l])
                .neg()
                .mean_dim(1)
                .reshape([nb]);
            per_row.push(logp);
        }
        debug_assert_eq!(nb * l, n);
        let all = Tensor::cat(per_row, 0);
        let scores = all.into_data().convert::<f32>().try_to_vec::<f32>().expect("f32");
        let sign = if self.cfg.prefer_surprising { 1.0 } else { -1.0 };
        Ok(scores.into_iter().map(|s| sign * s as f64).collect())
    }
}

impl<K: TrainKind> TrainMode<K> for SelectMode {
    fn name(&self) -> &str {
        "select"
    }

    fn block_mask(&mut self, cx: &mut ModeCx<'_>, batch: &Batch) -> Option<BlockMask> {
        let [b, n] = batch.input.dims();
        let nb = n / self.cfg.block;
        let total = b * nb;
        if total == 0 {
            return None;
        }
        // A scoring failure (an unreadable reference file) must not train unmasked unnoticed.
        let scores = self.scores(cx, batch, nb).expect("select mode: scoring failed");
        let quota = self.quota(total);
        let mut order: Vec<usize> = (0..total).collect();
        order.sort_by(|&x, &y| {
            scores[y].total_cmp(&scores[x]).then_with(|| {
                self.jitter(batch.first_sequence, x).cmp(&self.jitter(batch.first_sequence, y))
            })
        });
        let mut mask = vec![false; total];
        for &i in &order[..quota] {
            mask[i] = true;
        }
        self.seen += total as u64;
        self.selected += quota as u64;
        Some(Tensor::<2, Bool>::from_data(TensorData::new(mask, [b, nb]), cx.device))
    }

    fn step_fields(&self) -> Option<Value> {
        Some(json!({ "select_fraction": self.selected_fraction() }))
    }

    fn state(&self) -> Option<Value> {
        Some(json!({
            "seen": self.seen, "selected": self.selected,
            "stats": self.stats.as_ref().map(Stats::to_json),
        }))
    }

    fn restore(&mut self, state: &Value) -> Result<()> {
        let bad = || Error::Checkpoint("select mode: malformed state".into());
        self.seen = state.get("seen").and_then(Value::as_u64).ok_or_else(bad)?;
        self.selected = state.get("selected").and_then(Value::as_u64).ok_or_else(bad)?;
        if let (Some(stats), Some(saved)) = (self.stats.as_mut(), state.get("stats")) {
            stats.restore(saved)?;
        }
        Ok(())
    }
}

/// The registry constructor (the hybrid kind).
pub fn ctor(params: &toml::Table) -> Result<Box<dyn TrainMode<HybridKind>>> {
    Ok(Box::new(SelectMode::from_params(params)?))
}
