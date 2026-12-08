//! The synthetic retrieval task at long context (plan.md step 4 and step 8).
//!
//! A case is a haystack of filler tokens with `facts` planted key-value facts and a query at the
//! end that names one key; the model must produce that fact's value.
//!
//! ```text
//! filler .. [M0 key M1 value M2] .. [M0 key M1 value M2] .. filler  M0 key M1 | value | pad
//!                                                                   (query)   (answer)
//! ```
//!
//! Keys and values are runs of random symbol ids (`symbol_low..vocab`); `M0..M2` are three marker
//! ids that the filler never contains. The target fact sits at a chosen depth (fraction of the
//! haystack); the other facts are distractors with distinct keys at random places. The answer
//! counts as retrieved when the model's argmax equals the value at every answer position
//! (teacher-forced, see the [module docs](super)).

use std::ops::Range;

use serde::{Deserialize, Serialize};

use super::Filler;
use super::predict::Predictor;
use crate::error::{Error, Result};
use crate::rng::Rng;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RetrievalConfig {
    /// Model input length; the case window is `seq + 1` tokens. A multiple of 32 suits every kind.
    pub seq: usize,
    /// Planted facts including the target (at least 1).
    pub facts: usize,
    pub key_len: usize,
    pub value_len: usize,
    /// Marker ids (the reserved special tokens 11-13 by default).
    pub markers: [u16; 3],
    /// Key and value symbols are drawn from `symbol_low..vocab`.
    pub symbol_low: u16,
    pub vocab: u16,
    /// Target depths (fraction of the haystack, 0 = start), cycled over the cases.
    pub depths: Vec<f64>,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            seq: 32_768,
            facts: 8,
            key_len: 6,
            value_len: 6,
            markers: [11, 12, 13],
            symbol_low: 16,
            vocab: 32_000,
            depths: vec![0.05, 0.25, 0.5, 0.75, 0.95],
        }
    }
}

impl RetrievalConfig {
    fn fact_len(&self) -> usize {
        self.key_len + self.value_len + 3
    }

    /// Query plus answer: `M0 key M1 value`.
    fn tail_len(&self) -> usize {
        self.key_len + self.value_len + 2
    }

    pub fn validate(&self) -> Result<()> {
        let room = self.facts * self.fact_len() + self.tail_len() + 1;
        if self.facts == 0 || self.key_len == 0 || self.value_len == 0 {
            return Err(Error::Config("retrieval needs a fact, a key and a value".into()));
        }
        if self.seq < 2 * room {
            return Err(Error::Config(format!(
                "retrieval seq {} is too short for {} facts",
                self.seq, self.facts
            )));
        }
        if self.vocab <= self.symbol_low + 2 {
            return Err(Error::Config("retrieval vocab leaves no symbols".into()));
        }
        if self.depths.is_empty() || self.depths.iter().any(|d| !(0.0..=1.0).contains(d)) {
            return Err(Error::Config("retrieval depths are fractions in [0, 1]".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalCase {
    /// `seq + 1` tokens.
    pub tokens: Vec<u16>,
    /// Window positions of the answer (the value tokens).
    pub answer: Range<usize>,
    /// Target fact's start as a fraction of `seq`.
    pub depth: f64,
    pub facts: usize,
}

fn symbols(cfg: &RetrievalConfig, n: usize, rng: &mut Rng) -> Vec<u16> {
    let span = u64::from(cfg.vocab - cfg.symbol_low);
    (0..n).map(|_| cfg.symbol_low + rng.below(span) as u16).collect()
}

/// Case `index` of the task under `seed`: a function of the config, seed, index and filler.
pub fn generate_case(
    cfg: &RetrievalConfig,
    seed: u64,
    index: u64,
    filler: &Filler,
) -> RetrievalCase {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xA11));
    let (fl, tail) = (cfg.fact_len(), cfg.tail_len());
    let n = cfg.seq;
    let mut tokens = vec![0u16; n + 1];
    filler.fill(&mut tokens, &mut rng);
    // Filler must not carry a marker.
    for t in &mut tokens {
        if cfg.markers.contains(t) {
            *t = cfg.symbol_low;
        }
    }
    // The haystack is [0, n - tail - 1); the final token is padding.
    let hay = n - tail - 1;
    let depth = cfg.depths[(index % cfg.depths.len() as u64) as usize];
    let target_start = ((hay - fl) as f64 * depth).round() as usize;
    let mut taken: Vec<Range<usize>> = Vec::with_capacity(cfg.facts);
    taken.push(target_start..target_start + fl);
    // Distractors at random non-overlapping places.
    let mut guard = 0;
    while taken.len() < cfg.facts {
        guard += 1;
        let at = rng.below((hay - fl + 1) as u64) as usize;
        let span = at..at + fl;
        if taken.iter().all(|t| span.end <= t.start || span.start >= t.end) {
            taken.push(span);
        } else if guard > 100_000 {
            break;
        }
    }
    let mut keys: Vec<Vec<u16>> = Vec::new();
    let mut target_key = Vec::new();
    let mut target_value = Vec::new();
    for (i, span) in taken.iter().enumerate() {
        let key = loop {
            let k = symbols(cfg, cfg.key_len, &mut rng);
            if !keys.contains(&k) {
                break k;
            }
        };
        let value = symbols(cfg, cfg.value_len, &mut rng);
        let mut at = span.start;
        tokens[at] = cfg.markers[0];
        at += 1;
        tokens[at..at + cfg.key_len].copy_from_slice(&key);
        at += cfg.key_len;
        tokens[at] = cfg.markers[1];
        at += 1;
        tokens[at..at + cfg.value_len].copy_from_slice(&value);
        at += cfg.value_len;
        tokens[at] = cfg.markers[2];
        if i == 0 {
            target_key = key.clone();
            target_value = value;
        }
        keys.push(key);
    }
    // The query and the answer end at n.
    let q = n - tail;
    tokens[q] = cfg.markers[0];
    tokens[q + 1..q + 1 + cfg.key_len].copy_from_slice(&target_key);
    tokens[q + 1 + cfg.key_len] = cfg.markers[1];
    let answer = n - cfg.value_len..n;
    tokens[answer.clone()].copy_from_slice(&target_value);
    RetrievalCase { tokens, answer, depth: target_start as f64 / n as f64, facts: taken.len() }
}

/// `count` cases.
pub fn generate(
    cfg: &RetrievalConfig,
    seed: u64,
    count: usize,
    filler: &Filler,
) -> Result<Vec<RetrievalCase>> {
    cfg.validate()?;
    Ok((0..count as u64).map(|i| generate_case(cfg, seed, i, filler)).collect())
}

/// How a predictor did on a set of cases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalScore {
    pub cases: usize,
    /// Share of cases whose whole answer was reproduced.
    pub exact: f64,
    /// Share of answer tokens whose argmax was right.
    pub token_accuracy: f64,
    /// Mean nll (nats) of an answer token.
    pub answer_nll: f64,
    /// Exact share by target depth: `(depth range start, end, cases, exact)` in quarters.
    pub by_depth: Vec<(f64, f64, usize, f64)>,
}

/// Scores `cases` (one forward pass each).
pub fn score(pred: &dyn Predictor, cases: &[RetrievalCase]) -> Result<RetrievalScore> {
    let outcomes = score_answers(pred, cases.iter().map(|c| (&c.tokens[..], c.answer.clone())))?;
    let mut quarters = [(0usize, 0usize); 4];
    for (c, o) in cases.iter().zip(&outcomes) {
        let q = ((c.depth * 4.0) as usize).min(3);
        quarters[q].0 += 1;
        quarters[q].1 += usize::from(o.exact);
    }
    let by_depth = quarters
        .iter()
        .enumerate()
        .filter(|(_, (n, _))| *n > 0)
        .map(|(i, &(n, hit))| (i as f64 / 4.0, (i + 1) as f64 / 4.0, n, hit as f64 / n as f64))
        .collect();
    let (exact, token_accuracy, answer_nll) = summarise(&outcomes);
    Ok(RetrievalScore { cases: cases.len(), exact, token_accuracy, answer_nll, by_depth })
}

/// One case's outcome.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    pub exact: bool,
    pub correct: usize,
    pub tokens: usize,
    pub nll: f64,
}

/// Teacher-forced scores of `answer` in each `(window, answer range)`.
pub fn score_answers<'a>(
    pred: &dyn Predictor,
    cases: impl Iterator<Item = (&'a [u16], Range<usize>)>,
) -> Result<Vec<Outcome>> {
    let mut out = Vec::new();
    for (window, answer) in cases {
        let s = pred
            .score_batch(&[window], answer.start, true)?
            .pop()
            .ok_or_else(|| Error::Config("predictor returned no scores".into()))?;
        if !s.covers(answer.clone()) {
            return Err(Error::Config(format!(
                "the predictor scores positions {}..{}, the answer is {}..{}",
                s.first,
                s.end(),
                answer.start,
                answer.end
            )));
        }
        let correct = answer.clone().filter(|&p| s.argmax_at(p) == window[p]).count();
        let nll: f64 = answer.clone().map(|p| f64::from(s.nll_at(p))).sum();
        out.push(Outcome { exact: correct == answer.len(), correct, tokens: answer.len(), nll });
    }
    Ok(out)
}

/// `(exact share, token accuracy, mean answer nll)`.
pub fn summarise(outcomes: &[Outcome]) -> (f64, f64, f64) {
    if outcomes.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let n = outcomes.len() as f64;
    let toks: usize = outcomes.iter().map(|o| o.tokens).sum();
    (
        outcomes.iter().filter(|o| o.exact).count() as f64 / n,
        outcomes.iter().map(|o| o.correct).sum::<usize>() as f64 / toks as f64,
        outcomes.iter().map(|o| o.nll).sum::<f64>() / toks as f64,
    )
}
