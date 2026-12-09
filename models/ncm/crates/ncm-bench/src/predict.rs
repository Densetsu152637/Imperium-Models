//! `ncm-bench predict`: the decode-speed model of the research plan (architecture.md, "Expected
//! decode speed"), pure arithmetic, so the speed gate's predictions sit next to its
//! measurements.
//!
//! At batch 1 a decode unit costs a fixed latency per layer pass plus the time to read the
//! weights it touches: `time = passes × c + weight bytes / bandwidth`, with the plan's fitted
//! `c` = 41 µs and 960 GB/s (RTX 5080) as defaults. Context adds a measured cost per backbone
//! step (k = 4 NCM: 0.15 ms at 16k, 0.30 ms at 128k, interpolated over log2 of the context and
//! scaled by the retrieval layers against its 8). Units:
//!
//! - token baseline: one token = its layers and the head;
//! - k = 4 NCM: one concept (k tokens) = the backbone once, then per token the encoder, the
//!   decoder and the head;
//! - hybrid: one block of L tokens = the backbone step and pooling, the memory, K generator
//!   levels (its layers plus one pass for sampling and reconstruction), the tokenizer draft, one
//!   check pass, and the encoder over the block; after a rejection one re-decode (generator,
//!   draft, check, known-prefix memory) when at least `redecode_min` positions remain, then the
//!   autoregressive fill at one check pass per token. Acceptance is geometric: each draft token
//!   agrees with probability p, and block times are expectations over that process.
//!
//! **Histogram mode.** `--histogram acceptance.json` replaces the geometric assumption with
//! measured acceptance ([`Histograms`], written by `ncm-train`'s decode metrics): the first-pass
//! histogram of where each block's first rejection falls, and, per first-rejection position, the
//! second pass's histogram after a re-decode. The block time is the same expectation as the
//! geometric one with those empirical probabilities, so a geometric histogram reproduces the
//! geometric result. `--sweep` prices every re-decode threshold from 8 to the block length minus
//! one, and "never", on the measured histogram. A position with no second-pass data is priced as
//! an autoregressive fill (the re-decode is not paid for). Beside each sweep row `predict`
//! prints how many first-rejection positions the threshold re-decodes, how many of those rest
//! on no second-pass data (priced as fill), and the second-pass sample size
//! ([`SweepPoint`]); a threshold whose positions are mostly fill or whose sample is small is
//! not evidence. Sweep input must come from `generated` or `generated_free` cells, never
//! `teacher` ones.
//!
//! Weight bytes per parameter: bf16 2, q8 1 (one scale per output channel, negligible), q4
//! 0.5 plus one 2-byte scale per 64 inputs.

use clap::Parser;
use ncm_model::hybrid::HybridLm;
use ncm_model::{NcmConfig, NcmLm, TokConfig, TokenLm};
use serde_json::{Value, json};

#[derive(Parser, Debug, Clone)]
#[command(name = "ncm-bench predict", about = "Decode-speed predictions of the latency model.")]
pub struct PredictCli {
    /// Latency per layer pass, µs.
    #[arg(long, default_value_t = 41.0)]
    pub c_us: f64,
    /// Weight-read bandwidth, GB/s.
    #[arg(long, default_value_t = 960.0)]
    pub bandwidth_gbs: f64,
    /// Sizes: 250m, 1b or both.
    #[arg(long, default_value = "both")]
    pub size: String,
    /// Contexts in tokens.
    #[arg(long, num_args = 1.., default_values_t = [2048usize, 16384, 131072])]
    pub context: Vec<usize>,
    /// The hybrid's per-token agreement rates.
    #[arg(long, num_args = 1.., default_values_t = [1.0, 0.986, 0.967, 0.950])]
    pub p: Vec<f64>,
    /// Measured acceptance histograms (JSON, see the module docs): adds rows priced on them.
    #[arg(long)]
    pub histogram: Option<std::path::PathBuf>,
    /// With `--histogram`: price every re-decode threshold (8 to block length - 1, and never).
    #[arg(long)]
    pub sweep: bool,
    /// Recorded self-drafting rounds (arm 8f; JSON, see [`SelfDraftRounds`]): adds a row priced
    /// by replaying them through the measured pass costs.
    #[arg(long)]
    pub self_draft: Option<std::path::PathBuf>,
    /// The draft adapter's rank when the rounds file does not record one.
    #[arg(long, default_value_t = 16)]
    pub draft_rank: usize,
    /// Also write the predictions as JSON.
    #[arg(long)]
    pub json: Option<std::path::PathBuf>,
}

/// Weight formats.
const FORMATS: [(&str, f64); 3] = [("bf16", 2.0), ("q8", 1.0), ("q4", 0.5 + 2.0 / 64.0)];

/// Per-backbone-step context cost, ms, measured on the k = 4 NCM (8 retrieval layers).
fn context_ms(context: usize, retrieval_layers: usize) -> f64 {
    let x = (context.max(2048) as f64).log2();
    let ms = if x <= 14.0 { 0.15 * (x - 11.0) / 3.0 } else { 0.15 + 0.15 * (x - 14.0) / 3.0 };
    ms.max(0.0) * retrieval_layers as f64 / 8.0
}

/// One unit of work: passes and parameters read.
#[derive(Clone, Copy, Default)]
pub struct Cost {
    pub passes: f64,
    pub params: f64,
}

impl Cost {
    fn ms(self, cli: &PredictCli, bytes_per: f64) -> f64 {
        self.passes * cli.c_us / 1000.0 + self.params * bytes_per / (cli.bandwidth_gbs * 1e6)
    }
}

fn retrieval_layers(n: usize) -> usize {
    n / 2
}

fn tok_rate(c: &TokConfig, cli: &PredictCli, bytes: f64, context: usize) -> f64 {
    let device = burn::tensor::Device::flex();
    let params = TokenLm::new(c, &device).parts().total() as f64;
    let cost = Cost { passes: c.n_layers as f64 + 1.0, params };
    1000.0 / (cost.ms(cli, bytes) + context_ms(context, retrieval_layers(c.n_layers)))
}

fn ncm_rate(c: &NcmConfig, cli: &PredictCli, bytes: f64, context: usize) -> f64 {
    let device = burn::tensor::Device::flex();
    let p = NcmLm::new(c, &device).parts();
    let k = c.k as f64;
    let local_layers = (c.enc_layers + 1 + c.dec_layers + 1) as f64;
    let backbone = Cost { passes: c.bb_layers as f64, params: (p.backbone + p.projections) as f64 };
    let per_token =
        Cost { passes: local_layers, params: (p.encoder + p.decoder + p.embeddings) as f64 };
    let ms = backbone.ms(cli, bytes)
        + k * per_token.ms(cli, bytes)
        + context_ms(context, retrieval_layers(c.bb_layers));
    1000.0 * k / ms
}

/// The hybrid's costs per block part.
pub struct HybridCosts {
    pub backbone: Cost,
    pub memory: Cost,
    pub generator: Cost,
    pub draft: Cost,
    pub check: Cost,
    pub encoder: Cost,
    pub l: usize,
    pub redecode_min: usize,
    pub retrieval: usize,
}

pub fn hybrid_costs(c: &NcmConfig) -> HybridCosts {
    let device = burn::tensor::Device::flex();
    let h = c.hybrid.as_ref().expect("a hybrid config");
    let p = HybridLm::new(c, &device).parts();
    let k = h.depth() as f64;
    HybridCosts {
        backbone: Cost {
            passes: c.bb_layers as f64 + 1.0,
            params: (p.backbone + p.pooling) as f64,
        },
        memory: Cost { passes: 2.0, params: p.memory as f64 },
        generator: Cost {
            passes: k * (h.gen_layers as f64 + 1.0),
            params: k * (p.generator + p.generator_io) as f64 + (p.codebooks + p.phi) as f64,
        },
        draft: Cost { passes: 2.0, params: (p.tokenizer_decoder + p.embeddings) as f64 },
        check: Cost {
            passes: c.dec_layers as f64 + 2.0,
            params: (p.token_decoder + p.token_decoder_io + p.embeddings) as f64,
        },
        encoder: Cost { passes: (c.enc_layers + 1) as f64, params: p.encoder as f64 },
        l: h.block,
        redecode_min: h.redecode_min,
        retrieval: retrieval_layers(c.bb_layers),
    }
}

/// Expected ms to finish `r` remaining positions after a check pass's outcome is due, with
/// per-token agreement `p` (None: no generator, every position on the autoregressive path).
fn remaining_ms(
    r: usize,
    p: Option<f64>,
    redecoded: bool,
    redecode_ms: f64,
    ar_ms: f64,
    min: usize,
) -> f64 {
    let Some(p) = p else { return r as f64 * ar_ms };
    if r == 0 {
        return 0.0;
    }
    // a accepted then a rejection (a < r), emitting a + 1; or all r accepted.
    let mut e = 0.0;
    for a in 0..r {
        let prob = p.powi(a as i32) * (1.0 - p);
        if prob == 0.0 {
            continue;
        }
        let left = r - (a + 1);
        let next = if !redecoded && left >= min && left > 0 {
            redecode_ms + remaining_ms(left, Some(p), true, redecode_ms, ar_ms, min)
        } else {
            left as f64 * ar_ms
        };
        e += prob * next;
    }
    e
}

pub fn hybrid_rate(
    h: &HybridCosts,
    cli: &PredictCli,
    bytes: f64,
    context: usize,
    p: Option<f64>,
) -> f64 {
    let ms = |c: Cost| c.ms(cli, bytes);
    let fixed = ms(h.backbone) + ms(h.memory) + ms(h.encoder) + context_ms(context, h.retrieval);
    let pass = ms(h.generator) + ms(h.draft) + ms(h.check);
    let redecode = pass + ms(h.memory);
    let ar = ms(h.check);
    let block = match p {
        None => fixed + h.l as f64 * ar,
        Some(p) => fixed + pass + remaining_ms(h.l, Some(p), false, redecode, ar, h.redecode_min),
    };
    1000.0 * h.l as f64 / block
}

/// Measured acceptance of the hybrid's generator (bins are counts or weights).
///
/// - `first[a]`, `a < block`: blocks whose first check pass accepted `a` draft tokens and then
///   rejected one (the first rejection is at position `a`); `first[block]`: blocks accepted
///   whole (no rejection). Length `block + 1`.
/// - `second[a][b]`: of the blocks rejected first at `a`, those whose second pass (after a
///   re-decode of the `block - a - 1` remaining positions) accepted `b` tokens (`b` equal to the
///   remaining count: all accepted). Optional; rows may be shorter or empty.
///
/// JSON: `{"block": 32, "first": [...], "second": [[...], ...]}`.
#[derive(Clone, Debug, PartialEq)]
pub struct Histograms {
    pub block: usize,
    pub first: Vec<f64>,
    pub second: Option<Vec<Vec<f64>>>,
}

impl Histograms {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let nums = |v: &Value, what: &str| -> Result<Vec<f64>, String> {
            v.as_array()
                .ok_or_else(|| format!("{what} is not an array"))?
                .iter()
                .map(|x| {
                    x.as_f64()
                        .filter(|x| x.is_finite() && *x >= 0.0)
                        .ok_or(format!("{what}: a bin is not a count"))
                })
                .collect()
        };
        let block = v["block"].as_u64().ok_or("block is missing")? as usize;
        let first = nums(&v["first"], "first")?;
        if first.len() != block + 1 || first.iter().sum::<f64>() <= 0.0 {
            return Err(format!("first needs block + 1 = {} bins with some weight", block + 1));
        }
        let second = match v.get("second").filter(|s| !s.is_null()) {
            None => None,
            Some(rows) => {
                let rows = rows.as_array().ok_or("second is not an array")?;
                if rows.len() > block {
                    return Err("second has more rows than positions".into());
                }
                Some(rows.iter().map(|r| nums(r, "second")).collect::<Result<Vec<_>, _>>()?)
            }
        };
        Ok(Self { block, first, second })
    }

    pub fn to_json(&self) -> Value {
        json!({ "block": self.block, "first": self.first, "second": self.second })
    }

    /// The histograms of the geometric process (agreement `p` per token) at block length `l`,
    /// as probabilities; with `second`, the second pass after a re-decode likewise.
    pub fn geometric(l: usize, p: f64, with_second: bool) -> Self {
        let dist = |n: usize| -> Vec<f64> {
            let mut v: Vec<f64> = (0..n).map(|a| p.powi(a as i32) * (1.0 - p)).collect();
            v.push(p.powi(n as i32));
            v
        };
        let second = with_second.then(|| (0..l).map(|a| dist(l - a - 1)).collect());
        Self { block: l, first: dist(l), second }
    }
}

/// The draft adapter as the replay prices it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AdapterCost {
    /// Parameters read per draft pass (`2 * d * rank * layers`).
    pub params: f64,
    /// Decoder layers the adapter sits after (two extra launches each).
    pub layers: usize,
}

impl AdapterCost {
    pub fn new(d: usize, rank: usize, layers: usize) -> Self {
        Self { params: 2.0 * d as f64 * rank as f64 * layers as f64, layers }
    }
}

/// Recorded self-drafting rounds (arm 8f), written by `ncm-train`'s decode metrics
/// (`SelfDraftReport::histogram_json`): per decoded block the rounds `(fixed positions at the
/// round's start, position of the check pass's first rejection)`, the rejection at `block` when
/// the whole draft was accepted. JSON: `{"block": 32, "draft_rank": 16, "rounds": [[[0, 5],
/// [6, 32]], ...]}` (an optional `"first"` array, the first rounds' rejection histogram in N2b's
/// form, is ignored here; `draft_rank` sets the adapter's price in the replay).
#[derive(Clone, Debug, PartialEq)]
pub struct SelfDraftRounds {
    pub block: usize,
    /// The draft adapter's rank the rounds were recorded with (None: not recorded).
    pub draft_rank: Option<usize>,
    pub blocks: Vec<Vec<(usize, usize)>>,
}

impl SelfDraftRounds {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let block = v["block"].as_u64().ok_or("block is missing")? as usize;
        let blocks = v["rounds"]
            .as_array()
            .ok_or("rounds is not an array")?
            .iter()
            .map(|b| {
                b.as_array()
                    .ok_or("a block's rounds are not an array")?
                    .iter()
                    .map(|r| {
                        let pair =
                            r.as_array().filter(|p| p.len() == 2).ok_or("a round is not a pair")?;
                        let (start, rejection) = (
                            pair[0].as_u64().ok_or("a round start is not a count")? as usize,
                            pair[1].as_u64().ok_or("a round rejection is not a count")? as usize,
                        );
                        if start >= block || rejection < start || rejection > block {
                            return Err(format!(
                                "round ({start}, {rejection}) outside block {block}"
                            ));
                        }
                        Ok((start, rejection))
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .collect::<Result<Vec<_>, String>>()?;
        if blocks.iter().all(Vec::is_empty) {
            return Err("no rounds recorded".into());
        }
        let draft_rank = v.get("draft_rank").and_then(Value::as_u64).map(|r| r as usize);
        Ok(Self { block, draft_rank, blocks })
    }

    /// Rounds over all blocks.
    pub fn rounds(&self) -> usize {
        self.blocks.iter().map(Vec::len).sum()
    }

    /// Tokens accepted per round (the match run, counting the draft pass's own first token),
    /// averaged over rounds.
    pub fn mean_accepted(&self) -> f64 {
        let total: usize = self.blocks.iter().flatten().map(|&(s, r)| r - s).sum();
        total as f64 / self.rounds() as f64
    }

    /// Drafted tokens accepted per round: the accepted run without its first token (the draft
    /// pass's own, the autoregressive path's next token), averaged over rounds. The pass
    /// criterion of arm 8f is on this figure.
    pub fn mean_accepted_drafts(&self) -> f64 {
        let total: usize =
            self.blocks.iter().flatten().map(|&(s, r)| (r - s).saturating_sub(1)).sum();
        total as f64 / self.rounds() as f64
    }
}

/// Tokens per second of self-drafting, replaying `rounds` (each block one `fixed` part, then
/// per round a draft pass and a check pass) through the pass costs. The draft pass costs a
/// decoder pass plus the adapter: two extra launches per decoder layer (`adapter.layers`) and
/// its weight reads, `adapter.params` read dense at 2 bytes each whatever the model's weight
/// format (the adapter is never quantised); the whole block is produced (`block` tokens per
/// recorded block).
pub fn self_draft_rate(
    h: &HybridCosts,
    cli: &PredictCli,
    bytes: f64,
    context: usize,
    rounds: &SelfDraftRounds,
    adapter: AdapterCost,
) -> f64 {
    let ms = |c: Cost| c.ms(cli, bytes);
    let fixed = ms(h.backbone) + ms(h.memory) + ms(h.encoder) + context_ms(context, h.retrieval);
    let draft =
        ms(Cost { passes: h.check.passes + 2.0 * adapter.layers as f64, params: h.check.params })
            + adapter.params * 2.0 / (cli.bandwidth_gbs * 1e6);
    let check = ms(h.check);
    let blocks = rounds.blocks.iter().filter(|b| !b.is_empty());
    let (mut total, mut n) = (0.0, 0usize);
    for b in blocks {
        total += fixed + b.len() as f64 * (draft + check);
        n += 1;
    }
    1000.0 * (n * rounds.block) as f64 / total
}

/// Expected time after the first check pass, from measured histograms: the counterpart of
/// [`remaining_ms`] with empirical probabilities.
fn remaining_ms_hist(hist: &Histograms, redecode_ms: f64, ar_ms: f64, min: usize) -> f64 {
    let l = hist.block;
    let total: f64 = hist.first.iter().sum();
    let mut e = 0.0;
    for a in 0..l {
        let w = hist.first[a] / total;
        if w == 0.0 {
            continue;
        }
        let left = l - (a + 1);
        let row =
            hist.second.as_ref().and_then(|s| s.get(a)).filter(|r| r.iter().sum::<f64>() > 0.0);
        let next = match row {
            Some(row) if left >= min && left > 0 => {
                let sum: f64 = row.iter().sum();
                let fill: f64 = row
                    .iter()
                    .enumerate()
                    .take(left)
                    .map(|(b, n)| n / sum * (left - (b + 1)) as f64 * ar_ms)
                    .sum();
                redecode_ms + fill
            }
            _ => left as f64 * ar_ms,
        };
        e += w * next;
    }
    e
}

/// Tokens per second of the hybrid on measured histograms, re-decoding when at least `min`
/// positions remain (`min > block`: never).
pub fn hybrid_rate_hist(
    h: &HybridCosts,
    cli: &PredictCli,
    bytes: f64,
    context: usize,
    hist: &Histograms,
    min: usize,
) -> f64 {
    let ms = |c: Cost| c.ms(cli, bytes);
    let fixed = ms(h.backbone) + ms(h.memory) + ms(h.encoder) + context_ms(context, h.retrieval);
    let pass = ms(h.generator) + ms(h.draft) + ms(h.check);
    let redecode = pass + ms(h.memory);
    let block = fixed + pass + remaining_ms_hist(hist, redecode, ms(h.check), min);
    1000.0 * h.l as f64 / block
}

/// What a sweep threshold's price rests on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepPoint {
    /// `Some(min)`: re-decode when at least `min` positions remain; `None`: never.
    pub min: Option<usize>,
    pub rate: f64,
    /// First-rejection positions that would re-decode at this threshold and were observed.
    pub eligible_rows: usize,
    /// Of those, rows with no second-pass count, priced as an autoregressive fill (the
    /// re-decode is not paid for and gains nothing): the price is then optimistic about cost
    /// and blind to the gain.
    pub fill_rows: usize,
    /// Second-pass samples behind the eligible rows (blocks, in the histogram's own units).
    pub second_samples: f64,
}

/// The re-decode threshold sweep on measured histograms: `(Some(min), tok/s)` for `min` from 8
/// to the block length minus one, then `(None, tok/s)` for never.
pub fn redecode_sweep(
    h: &HybridCosts,
    cli: &PredictCli,
    bytes: f64,
    context: usize,
    hist: &Histograms,
) -> Vec<(Option<usize>, f64)> {
    redecode_sweep_detail(h, cli, bytes, context, hist)
        .into_iter()
        .map(|p| (p.min, p.rate))
        .collect()
}

/// [`redecode_sweep`] with each threshold's data support ([`SweepPoint`]).
pub fn redecode_sweep_detail(
    h: &HybridCosts,
    cli: &PredictCli,
    bytes: f64,
    context: usize,
    hist: &Histograms,
) -> Vec<SweepPoint> {
    let mins = (8..h.l).map(Some).chain(std::iter::once(None));
    mins.map(|min| {
        let at = min.unwrap_or(h.l + 1);
        let (mut eligible_rows, mut fill_rows, mut second_samples) = (0, 0, 0.0);
        for a in 0..hist.block {
            let left = hist.block - a - 1;
            if hist.first[a] <= 0.0 || left < at || left == 0 {
                continue;
            }
            eligible_rows += 1;
            let n: f64 =
                hist.second.as_ref().and_then(|s| s.get(a)).map_or(0.0, |r| r.iter().sum());
            second_samples += n;
            if n <= 0.0 {
                fill_rows += 1;
            }
        }
        SweepPoint {
            min,
            rate: hybrid_rate_hist(h, cli, bytes, context, hist, at),
            eligible_rows,
            fill_rows,
            second_samples,
        }
    })
    .collect()
}

/// Prints and returns the predictions.
pub fn run(cli: &PredictCli) -> Value {
    println!(
        "decode-speed model: {} µs per pass, {} GB/s (estimates, tok/s at batch 1)",
        cli.c_us, cli.bandwidth_gbs
    );
    let sizes: Vec<(&str, TokConfig, NcmConfig, NcmConfig)> = [
        ("250m", ncm_model::tok_250m_v2(), ncm_model::ncm_250m_v2(), ncm_model::ncm_250m_hybrid()),
        ("1b", ncm_model::tok_1b(), ncm_model::ncm_1b(), ncm_model::ncm_hybrid_1b()),
    ]
    .into_iter()
    .filter(|(s, ..)| cli.size == "both" || cli.size == *s)
    .collect();
    let measured = cli.histogram.as_ref().map(|path| {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
        let v: Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Histograms::from_json(&v).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    });
    let self_draft = cli.self_draft.as_ref().map(|path| {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
        let v: Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        SelfDraftRounds::from_json(&v).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    });
    let mut rows = Vec::new();
    for (size, tok, ncm, hybrid) in &sizes {
        let costs = hybrid_costs(hybrid);
        for (format, bytes) in FORMATS {
            for &context in &cli.context {
                let mut row_with = |model: String, rate: f64, note: String, extra: Value| {
                    println!(
                        "  {size:<5} {format:<5} ctx {context:>7}  {model:<28} {rate:>8.0} tok/s{note}"
                    );
                    let mut r = json!({
                        "size": size, "format": format, "context": context,
                        "model": model, "tok_s": rate,
                    });
                    if let (Some(base), Value::Object(more)) = (r.as_object_mut(), extra) {
                        base.extend(more);
                    }
                    rows.push(r);
                };
                let mut row =
                    |model: String, rate: f64| row_with(model, rate, String::new(), Value::Null);
                row("token baseline".into(), tok_rate(tok, cli, bytes, context));
                row("ncm k=4".into(), ncm_rate(ncm, cli, bytes, context));
                row("hybrid, AR path only".into(), hybrid_rate(&costs, cli, bytes, context, None));
                for &p in cli.p.iter().chain(&[0.0]) {
                    row(
                        format!("hybrid, p = {p}"),
                        hybrid_rate(&costs, cli, bytes, context, Some(p)),
                    );
                }
                if let Some(rounds) = self_draft.as_ref().filter(|r| r.block == costs.l) {
                    let rank = rounds.draft_rank.unwrap_or(cli.draft_rank);
                    let adapter = AdapterCost::new(hybrid.local_dim, rank, hybrid.dec_layers);
                    let rate = self_draft_rate(&costs, cli, bytes, context, rounds, adapter);
                    row(
                        format!(
                            "hybrid, self-drafting ({:.2} drafted/round)",
                            rounds.mean_accepted_drafts()
                        ),
                        rate,
                    );
                }
                if let Some(hist) = measured.as_ref().filter(|m| m.block == costs.l) {
                    let min = costs.redecode_min;
                    let rate = hybrid_rate_hist(&costs, cli, bytes, context, hist, min);
                    row(format!("hybrid, measured histogram (min {min})"), rate);
                    if cli.sweep {
                        for pt in redecode_sweep_detail(&costs, cli, bytes, context, hist) {
                            let label = pt.min.map_or("never".to_string(), |m| m.to_string());
                            let note = format!(
                                "  [{} positions, {} priced as fill, {} second-pass samples]",
                                pt.eligible_rows, pt.fill_rows, pt.second_samples
                            );
                            row_with(
                                format!("hybrid, measured, redecode min {label}"),
                                pt.rate,
                                note,
                                json!({
                                    "eligible_rows": pt.eligible_rows,
                                    "fill_rows": pt.fill_rows,
                                    "second_samples": pt.second_samples,
                                }),
                            );
                        }
                    }
                }
            }
        }
    }
    json!({ "c_us": cli.c_us, "bandwidth_gbs": cli.bandwidth_gbs, "rows": rows })
}

#[cfg(test)]
mod self_draft_tests {
    use super::*;

    fn costs() -> HybridCosts {
        let one = Cost { passes: 1.0, params: 0.0 };
        let none = Cost::default();
        HybridCosts {
            backbone: one,
            memory: none,
            generator: none,
            draft: none,
            check: one,
            encoder: none,
            l: 8,
            redecode_min: 8,
            retrieval: 0,
        }
    }

    /// A hand-made rollout: two blocks of 8, three rounds and one. Per pass 41 µs: a block is its
    /// fixed pass plus (draft + check) per round, so 2 * 0.041 + 4 * 0.082 = 0.41 ms for 16
    /// tokens.
    #[test]
    fn replay_matches_the_hand_values() {
        let v = json!({"block": 8, "rounds": [[[0, 3], [4, 6], [7, 8]], [[0, 8]]]});
        let rounds = SelfDraftRounds::from_json(&v).unwrap();
        assert_eq!(rounds.rounds(), 4);
        // Accepted runs 3, 2, 1, 8; drafted (without each round's first token) 2, 1, 0, 7.
        assert!((rounds.mean_accepted() - 14.0 / 4.0).abs() < 1e-12);
        assert!((rounds.mean_accepted_drafts() - 10.0 / 4.0).abs() < 1e-12);
        let cli = PredictCli::parse_from(["predict"]);
        let rate = self_draft_rate(&costs(), &cli, 2.0, 2048, &rounds, AdapterCost::default());
        let want = 1000.0 * 16.0 / 0.41;
        assert!((rate - want).abs() < 1e-6 * want, "{rate} vs {want}");
        // The adapter: 4 layers add 8 launches (8 * 41 µs) to each of the 4 rounds' draft
        // passes, and 2e9 parameters read dense at 2 bytes cost 4 GB / 960 GB/s = 4.1667 ms.
        let adapter = AdapterCost { params: 2e9, layers: 4 };
        let slower = self_draft_rate(&costs(), &cli, 2.0, 2048, &rounds, adapter);
        let extra = 4.0 * (8.0 * 0.041 + 4e9 / (960.0 * 1e6));
        let want = 1000.0 * 16.0 / (0.41 + extra);
        assert!((slower - want).abs() < 1e-6 * want, "{slower} vs {want}");
        let v = json!({"block": 8, "draft_rank": 16, "rounds": [[[0, 8]]]});
        assert_eq!(SelfDraftRounds::from_json(&v).unwrap().draft_rank, Some(16));
        assert_eq!(rounds.draft_rank, None);
    }

    #[test]
    fn malformed_rounds_are_refused() {
        for bad in [
            json!({"block": 8, "rounds": [[[0, 9]]]}),
            json!({"block": 8, "rounds": [[[8, 8]]]}),
            json!({"block": 8, "rounds": [[[3, 2]]]}),
            json!({"block": 8, "rounds": []}),
            json!({"rounds": [[[0, 1]]]}),
        ] {
            assert!(SelfDraftRounds::from_json(&bad).is_err(), "{bad}");
        }
    }
}
