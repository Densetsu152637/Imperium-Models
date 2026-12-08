//! One run's evaluation as a report, and the seed-spread report over runs.
//!
//! [`Suite`] runs the configured metrics for one model and returns an [`EvalReport`]; the report
//! [flattens](EvalReport::flatten) to `metric name -> value` (names like `bpb/ar/overall`,
//! `copy/exact`, `retrieval/exact`, `json/valid_rate`, `gen_ppl/greedy`) so [`seed_spread`] can
//! compare arms without knowing the metrics. The arms' pass rules read "better than the other by
//! more than the seed spread": [`beats`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::Filler;
use super::bpb::{Bpb, BpbOptions, heldout_bpb};
use super::bytes::TokenBytes;
use super::copy::{self, CopyConfig, CopyScore};
use super::genppl::{GenPpl, GenPplConfig, gen_ppl};
use super::json::{JsonOptions, JsonReport, JsonTask, run_tasks};
use super::predict::{NextToken, Predictor};
use super::retrieval::{self, RetrievalConfig, RetrievalScore};
use crate::data::{Corpus, HeldOut};
use crate::error::Result;

/// Every metric of one model at one seed. Missing parts were not run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    /// The arm (a model kind and config, like `hybrid-20m`).
    pub arm: String,
    pub seed: u64,
    /// Bits per byte by predictor label (`tok`, `fallback`, `ar`, `bound`), then slice.
    pub bpb: BTreeMap<String, BTreeMap<String, Bpb>>,
    pub copy: Option<CopyScore>,
    pub retrieval: Option<RetrievalScore>,
    pub json: Option<JsonReport>,
    pub gen_ppl: Option<GenPpl>,
    /// The hybrid's decode metrics ([`super::decode::run`]), when run.
    #[serde(default)]
    pub decode: Option<super::decode::DecodeReport>,
}

impl EvalReport {
    /// `metric name -> value` of every number the report holds.
    pub fn flatten(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        for (label, slices) in &self.bpb {
            for (slice, b) in slices {
                m.insert(format!("bpb/{label}/{slice}"), b.bits_per_byte());
            }
        }
        if let Some(c) = &self.copy {
            m.insert("copy/exact".into(), c.overall.exact);
            m.insert("copy/token_accuracy".into(), c.overall.token_accuracy);
            for (k, g) in &c.groups {
                m.insert(format!("copy/{k}/exact"), g.exact);
            }
        }
        if let Some(r) = &self.retrieval {
            m.insert("retrieval/exact".into(), r.exact);
            m.insert("retrieval/token_accuracy".into(), r.token_accuracy);
            m.insert("retrieval/answer_nll".into(), r.answer_nll);
        }
        if let Some(j) = &self.json {
            m.insert("json/valid_rate".into(), j.valid_rate);
            m.insert("json/complete_rate".into(), j.complete_rate);
            m.insert("json/dead_end_rate".into(), j.dead_end_rate);
            m.insert("json/intervention_rate".into(), j.intervention_rate);
            m.insert("json/mean_tokens".into(), j.mean_tokens);
        }
        if let Some(g) = &self.gen_ppl {
            m.insert("gen_ppl/greedy".into(), g.greedy);
            m.insert("gen_ppl/sampled".into(), g.sampled);
        }
        if let Some(d) = &self.decode {
            m.extend(d.flatten());
        }
        m
    }
}

/// Exact copy: predictor (with argmax), config, filler, span encoder.
pub type CopyPart<'a> = (&'a dyn Predictor, CopyConfig, Filler<'a>, &'a dyn Fn(&str) -> Vec<u16>);
/// Retrieval: predictor (with argmax), config, filler, cases.
pub type RetrievalPart<'a> = (&'a dyn Predictor, RetrievalConfig, Filler<'a>, usize);
/// Constrained tool-call decoding: model, token bytes, tasks, calls per task, options.
pub type JsonPart<'a> = (&'a dyn NextToken, &'a TokenBytes, Vec<JsonTask>, usize, JsonOptions);
/// Generative perplexity: generator, the token baseline as scorer, prompts, config.
pub type GenPplPart<'a> = (&'a dyn NextToken, &'a dyn Predictor, Vec<Vec<u16>>, GenPplConfig);
/// Held-out bits per byte: corpus, held-out windows, bytes per token, options.
pub type HeldoutPart<'a> = (&'a Corpus, &'a HeldOut, &'a TokenBytes, BpbOptions);

/// The metrics to run for one model; a `None` part is skipped.
pub struct Suite<'a> {
    pub arm: String,
    pub seed: u64,
    /// Held-out bits per byte of each labelled predictor.
    pub bpb: Vec<(String, &'a dyn Predictor)>,
    pub heldout: Option<HeldoutPart<'a>>,
    pub copy: Option<CopyPart<'a>>,
    pub retrieval: Option<RetrievalPart<'a>>,
    pub json: Option<JsonPart<'a>>,
    pub gen_ppl: Option<GenPplPart<'a>>,
}

impl Suite<'_> {
    pub fn run(&self) -> Result<EvalReport> {
        let mut report =
            EvalReport { arm: self.arm.clone(), seed: self.seed, ..EvalReport::default() };
        if let Some((corpus, held, bytes, opts)) = &self.heldout {
            for (label, pred) in &self.bpb {
                report.bpb.insert(label.clone(), heldout_bpb(*pred, corpus, held, bytes, opts)?);
            }
        }
        if let Some((pred, cfg, filler, encode)) = &self.copy {
            let cases = copy::generate(cfg, self.seed, filler, *encode)?;
            report.copy = Some(copy::score(*pred, &cases)?);
        }
        if let Some((pred, cfg, filler, count)) = &self.retrieval {
            let cases = retrieval::generate(cfg, self.seed, *count, filler)?;
            report.retrieval = Some(retrieval::score(*pred, &cases)?);
        }
        if let Some((model, bytes, tasks, per_task, opts)) = &self.json {
            let opts = JsonOptions { seed: opts.seed ^ self.seed, ..opts.clone() };
            report.json = Some(run_tasks(*model, bytes, tasks, *per_task, &opts)?);
        }
        if let Some((generator, scorer, prompts, cfg)) = &self.gen_ppl {
            let cfg = GenPplConfig { seed: cfg.seed ^ self.seed, ..cfg.clone() };
            report.gen_ppl = Some(gen_ppl(*generator, *scorer, prompts, &cfg)?);
        }
        Ok(report)
    }
}

/// The spread of one metric over seeds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Spread {
    pub n: usize,
    pub mean: f64,
    pub min: f64,
    pub max: f64,
    /// `max - min`: the seed spread the pass rules compare against.
    pub range: f64,
    /// Sample standard deviation (0 for one seed).
    pub std: f64,
}

pub fn spread(values: &[f64]) -> Spread {
    let n = values.len();
    if n == 0 {
        return Spread {
            n: 0,
            mean: f64::NAN,
            min: f64::NAN,
            max: f64::NAN,
            range: f64::NAN,
            std: f64::NAN,
        };
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let var = if n > 1 {
        values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };
    Spread { n, mean, min, max, range: max - min, std: var.sqrt() }
}

/// Whether `a` beats `b` by more than the seed spread: the means differ by more than the larger
/// of the two ranges, in the better direction.
pub fn beats(a: &Spread, b: &Spread, lower_is_better: bool) -> bool {
    let gain = if lower_is_better { b.mean - a.mean } else { a.mean - b.mean };
    gain > a.range.max(b.range)
}

/// Per arm, per metric: the spread over the arm's seeds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpreadReport {
    pub arms: BTreeMap<String, BTreeMap<String, Spread>>,
    pub seeds: BTreeMap<String, Vec<u64>>,
}

/// Groups reports by arm and computes each metric's spread over seeds (non-finite values are
/// left out of the metric).
pub fn seed_spread(reports: &[EvalReport]) -> SpreadReport {
    let mut values: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();
    let mut out = SpreadReport::default();
    for r in reports {
        out.seeds.entry(r.arm.clone()).or_default().push(r.seed);
        let arm = values.entry(r.arm.clone()).or_default();
        for (k, v) in r.flatten() {
            if v.is_finite() {
                arm.entry(k).or_default().push(v);
            }
        }
    }
    for (arm, metrics) in values {
        out.arms.insert(arm, metrics.into_iter().map(|(k, v)| (k, spread(&v))).collect());
    }
    out
}

impl SpreadReport {
    /// A Markdown table: one row per metric, one column group per arm (mean, range).
    pub fn to_markdown(&self) -> String {
        let arms: Vec<&String> = self.arms.keys().collect();
        let mut metrics: Vec<&String> = self.arms.values().flat_map(|m| m.keys()).collect();
        metrics.sort();
        metrics.dedup();
        let mut s = String::from("| metric |");
        for a in &arms {
            let seeds = self.seeds.get(*a).map_or(0, Vec::len);
            s.push_str(&format!(" {a} mean ({seeds} seeds) | {a} range |"));
        }
        s.push_str("\n|---|");
        s.push_str(&"---|---|".repeat(arms.len()));
        s.push('\n');
        for m in metrics {
            s.push_str(&format!("| {m} |"));
            for a in &arms {
                match self.arms[*a].get(m) {
                    Some(sp) => s.push_str(&format!(" {:.6} | {:.6} |", sp.mean, sp.range)),
                    None => s.push_str(" - | - |"),
                }
            }
            s.push('\n');
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(arm: &str, seed: u64, bpb: f64) -> EvalReport {
        let mut r = EvalReport { arm: arm.into(), seed, ..EvalReport::default() };
        // bits per byte = nats / ln2 / bytes: 1 byte per token.
        let b =
            Bpb { windows: 1, tokens: 10, bytes: 10, nats: bpb * 10.0 * std::f64::consts::LN_2 };
        r.bpb.insert("tok".into(), [("overall".to_string(), b)].into());
        r
    }

    #[test]
    fn spread_over_two_seeds() {
        let s = spread(&[1.0, 1.5]);
        assert_eq!((s.n, s.mean, s.range), (2, 1.25, 0.5));
        assert!((s.std - 0.5f64.hypot(0.0) / 2f64.sqrt()).abs() < 1e-12);
        assert_eq!(spread(&[2.0]).range, 0.0);
    }

    #[test]
    fn the_report_groups_arms_and_beats_uses_the_range() {
        let reports = [
            report("a", 1, 1.00),
            report("a", 2, 1.02),
            report("b", 1, 1.10),
            report("b", 2, 1.11),
        ];
        let sr = seed_spread(&reports);
        let a = sr.arms["a"]["bpb/tok/overall"];
        let b = sr.arms["b"]["bpb/tok/overall"];
        assert!((a.mean - 1.01).abs() < 1e-9 && (a.range - 0.02).abs() < 1e-9);
        assert!(beats(&a, &b, true), "0.09 lower is more than 0.02");
        assert!(!beats(&b, &a, true));
        assert!(!beats(&a, &spread(&[1.0, 1.05]), true), "within the other's range");
        assert_eq!(sr.seeds["a"], vec![1, 2]);
        let md = sr.to_markdown();
        assert!(md.contains("bpb/tok/overall") && md.contains("a mean (2 seeds)"), "{md}");
    }
}
