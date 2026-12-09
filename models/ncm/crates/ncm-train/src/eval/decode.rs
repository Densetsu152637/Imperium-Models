//! Hybrid decode metrics (node N2b): how much of a block the generator's draft gets accepted.
//!
//! For held-out windows, each block of a reply is decoded from the true text before it and the
//! block's [`BlockStats`] are recorded, per cell of
//!
//! | axis | values |
//! |---|---|
//! | mode | verified (checked on the autoregressive path), parallel (checked with ẑ, accepted while the pass agrees and its top probability is at least τ) |
//! | temperature | 0 and 0.65 (codes sample at it; verified acceptance uses the speculative-sampling rule) |
//! | ẑ | `Teacher`: the tokenizer's codes of the true block replace the generator's samples, so the draft is the tokenizer's reconstruction of the true text; `Generated`: the generator's own samples; `GeneratedFree`: generated, with the reply running on the model's own text instead of the true text |
//!
//! `Teacher` and `Generated` decode each block on the true prefix (the session is rewound and
//! the true block appended after each block), so they differ only in where ẑ comes from.
//!
//! **Histograms.** The first check pass of a block accepts `a` draft tokens and rejects the next
//! one (first rejection at position `a`), or accepts the whole block (bin `L`, "none"). A
//! re-decode then runs on what is fixed so far; its pass accepts `b` of the `L - a - 1`
//! remaining positions. [`Cell::first`] counts the first, [`Cell::second`]`[a][b]` the second;
//! the second-pass marginal by position is [`Cell::second_by_position`]. The re-decode
//! threshold is [`DecodeConfig::redecode_min`] (8 by default, the sweep's lowest), so a pass
//! is observed whenever any threshold of 8 or more would have run it; `ncm-bench predict
//! --histogram` prices every threshold from these counts ([`Cell::histogram_json`] writes its
//! input).
//!
//! Decoding runs the eager reference session on a plain (`valid()`) model, one block at a time.

use std::collections::BTreeMap;

use burn::module::Module;
use burn::tensor::{Device, Int, Tensor, TensorData};
use ncm_model::hybrid::{DecodeOptions, Hooks, HybridLm, HybridSession};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{Error, Result};
use crate::rng::hash2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Verified,
    Parallel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZSource {
    Teacher,
    Generated,
    GeneratedFree,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Verified => "verified",
            Mode::Parallel => "parallel",
        }
    }
}

impl ZSource {
    pub fn name(self) -> &'static str {
        match self {
            ZSource::Teacher => "teacher",
            ZSource::Generated => "generated",
            ZSource::GeneratedFree => "generated_free",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DecodeConfig {
    pub modes: Vec<Mode>,
    pub temperatures: Vec<f64>,
    pub zsources: Vec<ZSource>,
    /// Whole blocks of each window used as the prompt.
    pub prompt_blocks: usize,
    /// Whole blocks decoded after it.
    pub reply_blocks: usize,
    /// Re-decode when at least this many positions remain (8: the sweep's lowest threshold).
    pub redecode_min: usize,
    /// Parallel mode's threshold (None: the model config's).
    pub tau: Option<f64>,
    pub seed: u64,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            modes: vec![Mode::Verified, Mode::Parallel],
            temperatures: vec![0.0, 0.65],
            zsources: vec![ZSource::Teacher, ZSource::Generated],
            prompt_blocks: 8,
            reply_blocks: 8,
            redecode_min: 8,
            tau: None,
            seed: 1,
        }
    }
}

/// One cell's results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    pub mode: Mode,
    pub temperature: f64,
    pub zsource: ZSource,
    pub block: usize,
    pub blocks: u64,
    /// Draft tokens the first check pass accepted per block: the mean accepted prefix.
    pub mean_accepted: f64,
    /// Share of blocks accepted whole by the first pass (no fallback).
    pub whole_block_share: f64,
    /// Share of blocks that re-decoded.
    pub redecode_share: f64,
    /// Mean tokens the re-decode pass accepted, over re-decoded blocks (None: no re-decode).
    pub mean_accepted_second: Option<f64>,
    /// Tokens per block written one per pass on the autoregressive path.
    pub mean_ar_tokens: f64,
    pub mean_check_passes: f64,
    /// First-rejection histogram, `block + 1` bins: bin `a` rejected at position `a`, the last
    /// bin none.
    pub first: Vec<u64>,
    /// `second[a][b]`: blocks first rejected at `a` whose re-decode accepted `b`.
    pub second: Vec<Vec<u64>>,
}

impl Cell {
    pub fn key(&self) -> String {
        format!("{}/T{}/{}", self.mode.name(), self.temperature, self.zsource.name())
    }

    /// The second pass's first-rejection histogram by block position (`block + 1` bins, last =
    /// none), summed over the first rejection's position: a re-decode started after a
    /// rejection at `a` and accepting `b` rejects at `a + 1 + b`, or accepts to the end.
    pub fn second_by_position(&self) -> Vec<u64> {
        let l = self.block;
        let mut out = vec![0u64; l + 1];
        for (a, row) in self.second.iter().enumerate() {
            let left = l - a - 1;
            for (b, &n) in row.iter().enumerate() {
                out[if b >= left { l } else { a + 1 + b }] += n;
            }
        }
        out
    }

    /// The input `ncm-bench predict --histogram` reads. A `teacher` cell has no `second`: its
    /// re-decode codes are rewritten to the true block's, so its second pass repeats the first
    /// and is not what the re-decode sweep should price. Sweep input must come from `generated`
    /// or `generated_free` cells.
    pub fn histogram_json(&self) -> Value {
        if self.zsource == ZSource::Teacher {
            json!({ "block": self.block, "first": self.first })
        } else {
            json!({ "block": self.block, "first": self.first, "second": self.second })
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DecodeReport {
    pub cells: Vec<Cell>,
}

impl DecodeReport {
    /// `metric name -> value` for [`super::report::EvalReport::flatten`].
    pub fn flatten(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        for c in &self.cells {
            let k = c.key();
            m.insert(format!("decode/{k}/mean_accepted"), c.mean_accepted);
            m.insert(format!("decode/{k}/whole_block_share"), c.whole_block_share);
            m.insert(format!("decode/{k}/redecode_share"), c.redecode_share);
        }
        m
    }

    pub fn cell(&self, mode: Mode, temperature: f64, z: ZSource) -> Option<&Cell> {
        self.cells.iter().find(|c| c.mode == mode && c.temperature == temperature && c.zsource == z)
    }
}

#[derive(Default)]
struct Acc {
    blocks: u64,
    accepted: u64,
    second_accepted: u64,
    redecoded: u64,
    ar: u64,
    passes: u64,
    first: Vec<u64>,
    second: Vec<Vec<u64>>,
}

impl Acc {
    fn new(l: usize) -> Self {
        Self {
            first: vec![0; l + 1],
            second: (0..l).map(|a| vec![0; l - a]).collect(),
            ..Self::default()
        }
    }

    fn add(&mut self, s: &ncm_model::hybrid::BlockStats, l: usize) -> Result<()> {
        // Only whole blocks decoded from their start have comparable positions.
        if s.known != 0 {
            return Err(Error::Config(
                "decode metrics need blocks decoded from their start".into(),
            ));
        }
        let a = s.first_accepted.unwrap_or(0).min(l);
        self.blocks += 1;
        self.accepted += a as u64;
        self.first[a] += 1;
        self.ar += s.ar_tokens as u64;
        self.passes += s.check_passes as u64;
        if let (true, Some(b)) = (s.redecoded && a < l, s.second_accepted) {
            let left = l - a - 1;
            self.redecoded += 1;
            self.second_accepted += b as u64;
            self.second[a][b.min(left)] += 1;
        }
        Ok(())
    }

    fn finish(self, mode: Mode, temperature: f64, zsource: ZSource, l: usize) -> Cell {
        let n = self.blocks.max(1) as f64;
        Cell {
            mode,
            temperature,
            zsource,
            block: l,
            blocks: self.blocks,
            mean_accepted: self.accepted as f64 / n,
            whole_block_share: self.first[l] as f64 / n,
            redecode_share: self.redecoded as f64 / n,
            mean_accepted_second: (self.redecoded > 0)
                .then(|| self.second_accepted as f64 / self.redecoded as f64),
            mean_ar_tokens: self.ar as f64 / n,
            mean_check_passes: self.passes as f64 / n,
            first: self.first,
            second: self.second,
        }
    }
}

/// The tokenizer's codes of each block of `tokens`, one `Σℓ` row per block.
fn teacher_codes(model: &HybridLm, tokens: &[i32], device: &Device) -> Vec<Vec<i32>> {
    let l = model.config().block;
    let nb = tokens.len() / l;
    let t = Tensor::<2, Int>::from_data(TensorData::new(tokens.to_vec(), [nb, l]), device);
    let codes = model.tokenizer().encode(t);
    let per = codes.dims()[1];
    let flat: Vec<i32> = codes.into_data().convert::<i32>().try_to_vec::<i32>().expect("int codes");
    flat.chunks(per).map(<[i32]>::to_vec).collect()
}

/// Runs every cell of `cfg` over `windows` (each at least `prompt_blocks + reply_blocks` whole
/// blocks of tokens; `windows` hold the true text, which the teacher and the context come from).
pub fn run(
    model: &HybridLm,
    device: &Device,
    windows: &[Vec<u16>],
    cfg: &DecodeConfig,
) -> Result<DecodeReport> {
    let model = model.valid();
    let device = device.clone().without_autodiff();
    let h = model.config().clone();
    let l = h.block;
    let (pb, rb) = (cfg.prompt_blocks, cfg.reply_blocks);
    if pb == 0 || rb == 0 {
        return Err(Error::Config("decode metrics need a prompt and a reply".into()));
    }
    if windows.iter().any(|w| w.len() < (pb + rb) * l) {
        return Err(Error::Config(format!(
            "each window needs {} tokens ({pb} + {rb} blocks of {l})",
            (pb + rb) * l
        )));
    }
    let mut report = DecodeReport::default();
    for &mode in &cfg.modes {
        for &temperature in &cfg.temperatures {
            for &z in &cfg.zsources {
                let mut acc = Acc::new(l);
                for (wi, w) in windows.iter().enumerate() {
                    let truth: Vec<i32> =
                        w[..(pb + rb) * l].iter().map(|&t| i32::from(t)).collect();
                    let mut session = HybridSession::new(&model, truth.len() + l, &device);
                    session.prefill(&model, &truth[..pb * l]);
                    let seed = hash2(cfg.seed, wi as u64);
                    let opts = |j: usize| DecodeOptions {
                        temperature,
                        verified: mode == Mode::Verified,
                        seed: hash2(seed, j as u64),
                        redecode_min: Some(cfg.redecode_min),
                        tau: cfg.tau,
                        ..DecodeOptions::default()
                    };
                    if z == ZSource::GeneratedFree {
                        let (_, stats) =
                            session.generate_reply(&model, rb * l, &opts(0), &mut Hooks::default());
                        for s in &stats {
                            acc.add(s, l)?;
                        }
                        continue;
                    }
                    let codes = teacher_codes(&model, &truth[pb * l..], &device);
                    for (j, row) in codes.iter().enumerate().take(rb) {
                        let at = (pb + j) * l;
                        let snapshot = session.snapshot();
                        let mut teach = |level: usize, v: &mut Vec<i32>| {
                            let (off, n) = (h.level_offset(level), h.levels[level]);
                            *v = row[off..off + n].to_vec();
                        };
                        let mut hooks = Hooks::default();
                        if z == ZSource::Teacher {
                            hooks.codes = Some(&mut teach);
                        }
                        let (_, stats) = session.generate_reply(&model, l, &opts(j), &mut hooks);
                        acc.add(&stats[0], l)?;
                        // Back to the true text for the next block.
                        session.restore(&snapshot);
                        session.prefill(&model, &truth[at..at + l]);
                    }
                }
                report.cells.push(acc.finish(mode, temperature, z, l));
            }
        }
    }
    Ok(report)
}

/// Self-drafting metrics (arm 8f): how far the token decoder's own drafts get accepted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct SelfDraftConfig {
    pub prompt_blocks: usize,
    pub reply_blocks: usize,
    pub temperature: f64,
    pub seed: u64,
}

impl Default for SelfDraftConfig {
    fn default() -> Self {
        Self { prompt_blocks: 8, reply_blocks: 8, temperature: 0.0, seed: 1 }
    }
}

/// The rounds of self-drafted blocks decoded from the true text, and what they say.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelfDraftReport {
    pub block: usize,
    /// The draft adapter's rank (the replay prices the adapter by it).
    pub draft_rank: usize,
    pub temperature: f64,
    pub blocks: u64,
    /// Tokens accepted per round: the first token (the path's own, sampled from the draft
    /// pass's first row) plus the accepted drafts.
    pub mean_accepted: f64,
    /// Drafted tokens accepted per round, counted apart from the first token. Arm 8f fails below
    /// 1.5 on this figure.
    pub mean_accepted_drafts: f64,
    pub mean_rounds: f64,
    /// First-rejection histogram of each block's first round, `block + 1` bins (the last: the
    /// whole block accepted), in N2b's form.
    pub first: Vec<u64>,
    /// Per block, its rounds `(start, first rejection)`: the replay's input.
    pub rounds: Vec<Vec<(usize, usize)>>,
}

impl SelfDraftReport {
    /// Aggregates the stats of blocks decoded from their start with `self_draft` on.
    pub fn from_stats(
        stats: &[ncm_model::hybrid::BlockStats],
        l: usize,
        draft_rank: usize,
        temperature: f64,
    ) -> Result<Self> {
        let mut first = vec![0u64; l + 1];
        let mut rounds = Vec::new();
        let (mut accepted, mut drafts, mut count) = (0u64, 0u64, 0u64);
        for s in stats {
            if s.known != 0 {
                return Err(Error::Config(
                    "decode metrics need blocks decoded from their start".into(),
                ));
            }
            let Some(&(_, r0)) = s.draft_rounds.first() else {
                return Err(Error::Config("a block recorded no self-drafting round".into()));
            };
            first[r0.min(l)] += 1;
            for &(start, rejection) in &s.draft_rounds {
                accepted += (rejection - start) as u64;
                drafts += (rejection - start).saturating_sub(1) as u64;
                count += 1;
            }
            rounds.push(s.draft_rounds.clone());
        }
        let (n, c) = (stats.len().max(1) as f64, count.max(1) as f64);
        Ok(Self {
            block: l,
            draft_rank,
            temperature,
            blocks: stats.len() as u64,
            mean_accepted: accepted as f64 / c,
            mean_accepted_drafts: drafts as f64 / c,
            mean_rounds: count as f64 / n,
            first,
            rounds,
        })
    }

    /// The input `ncm-bench predict --self-draft` reads (with N2b's `first` array beside the
    /// rounds, no `second`).
    pub fn histogram_json(&self) -> Value {
        json!({
            "block": self.block, "draft_rank": self.draft_rank,
            "first": self.first, "rounds": self.rounds,
        })
    }
}

/// Runs self-drafting over `windows` (each at least `prompt_blocks + reply_blocks` whole blocks
/// of true text), each reply block decoded from the true text before it: the first
/// `prompt_blocks` are the prompt, the next `reply_blocks` are decoded one after another with
/// the session rewound to the truth after each.
pub fn run_self_draft(
    model: &HybridLm,
    device: &Device,
    windows: &[Vec<u16>],
    cfg: &SelfDraftConfig,
) -> Result<SelfDraftReport> {
    if !model.has_draft() {
        return Err(Error::Config("the model has no draft adapter (`hybrid.draft_rank`)".into()));
    }
    let model = model.valid();
    let device = device.clone().without_autodiff();
    let l = model.config().block;
    let (pb, rb) = (cfg.prompt_blocks, cfg.reply_blocks);
    if pb == 0 || rb == 0 {
        return Err(Error::Config("decode metrics need a prompt and a reply".into()));
    }
    if windows.iter().any(|w| w.len() < (pb + rb) * l) {
        return Err(Error::Config(format!(
            "each window needs {} tokens ({pb} + {rb} blocks of {l})",
            (pb + rb) * l
        )));
    }
    let mut all = Vec::new();
    for (wi, w) in windows.iter().enumerate() {
        let truth: Vec<i32> = w[..(pb + rb) * l].iter().map(|&t| i32::from(t)).collect();
        let mut session = HybridSession::new(&model, truth.len() + l, &device);
        session.prefill(&model, &truth[..pb * l]);
        for j in 0..rb {
            let at = (pb + j) * l;
            let snapshot = session.snapshot();
            let opts = DecodeOptions {
                temperature: cfg.temperature,
                self_draft: true,
                seed: hash2(hash2(cfg.seed, wi as u64), j as u64),
                ..DecodeOptions::default()
            };
            let (_, stats) = session.generate_reply(&model, l, &opts, &mut Hooks::default());
            all.push(stats[0].clone());
            session.restore(&snapshot);
            session.prefill(&model, &truth[at..at + l]);
        }
    }
    SelfDraftReport::from_stats(&all, l, model.config().draft_rank, cfg.temperature)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(l: usize, first: Vec<u64>, second: Vec<Vec<u64>>) -> Cell {
        Cell {
            mode: Mode::Verified,
            temperature: 0.0,
            zsource: ZSource::Teacher,
            block: l,
            blocks: first.iter().sum(),
            mean_accepted: 0.0,
            whole_block_share: 0.0,
            redecode_share: 0.0,
            mean_accepted_second: None,
            mean_ar_tokens: 0.0,
            mean_check_passes: 0.0,
            first,
            second,
        }
    }

    #[test]
    fn the_second_pass_marginal_is_by_position() {
        // L = 4. Rejected at 0 (3 left): accepted 1 -> rejects at 2; accepted 3 (all) -> none.
        // Rejected at 2 (1 left): accepted 0 -> rejects at 3; accepted 1 (all) -> none.
        let c = cell(4, vec![2, 0, 3, 0, 1], vec![vec![0, 2, 0, 1], vec![], vec![4, 5], vec![]]);
        assert_eq!(c.second_by_position(), vec![0, 0, 2, 4, 6]);
        assert_eq!(c.histogram_json()["block"], 4);
        // A teacher cell's histogram has no second pass; a generated cell's does.
        assert!(c.histogram_json().get("second").is_none());
        let g = Cell { zsource: ZSource::Generated, ..c.clone() };
        assert_eq!(g.histogram_json()["second"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn a_cell_without_a_redecode_round_trips_through_json() {
        let c = Cell {
            mean_accepted_second: None,
            ..cell(4, vec![1, 0, 0, 0, 3], vec![vec![0; 4], vec![0; 3], vec![0; 2], vec![0; 1]])
        };
        let text = serde_json::to_string(&c).unwrap();
        assert_eq!(serde_json::from_str::<Cell>(&text).unwrap(), c);
        // And inside a whole eval report (what `ncm-train spread` reads).
        let report = crate::eval::report::EvalReport {
            arm: "hybrid".into(),
            decode: Some(DecodeReport {
                cells: vec![c, cell(4, vec![2, 0, 0, 0, 0], vec![vec![1, 1, 0, 0]; 4])],
            }),
            ..Default::default()
        };
        let text = serde_json::to_string(&report).unwrap();
        let back: crate::eval::report::EvalReport = serde_json::from_str(&text).unwrap();
        assert_eq!(back, report);
        assert!(!report.flatten().is_empty());
    }

    #[test]
    fn a_self_draft_report_aggregates_hand_rounds() {
        use ncm_model::hybrid::BlockStats;
        let block = |rounds: Vec<(usize, usize)>| BlockStats {
            draft_rounds: rounds,
            ..BlockStats::default()
        };
        let stats = vec![block(vec![(0, 3), (4, 6), (7, 8)]), block(vec![(0, 8)])];
        let r = SelfDraftReport::from_stats(&stats, 8, 16, 0.0).unwrap();
        assert_eq!(r.blocks, 2);
        // First rounds reject at 3 and (whole block) 8.
        assert_eq!(r.first, vec![0, 0, 0, 1, 0, 0, 0, 0, 1]);
        // Runs 3, 2, 1, 8 over four rounds; without each round's first token 2, 1, 0, 7.
        assert!((r.mean_accepted - 3.5).abs() < 1e-12);
        assert!((r.mean_accepted_drafts - 2.5).abs() < 1e-12);
        assert!((r.mean_rounds - 2.0).abs() < 1e-12);
        let j = r.histogram_json();
        assert_eq!(j["block"], 8);
        assert_eq!(j["draft_rank"], 16);
        assert_eq!(j["rounds"][0][1][1], 6);
        assert!(j.get("second").is_none());
        let mid = BlockStats { known: 2, draft_rounds: vec![(2, 4)], ..BlockStats::default() };
        assert!(SelfDraftReport::from_stats(&[mid], 8, 16, 0.0).is_err());
    }
}
