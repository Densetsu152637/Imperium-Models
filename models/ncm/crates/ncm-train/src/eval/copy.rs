//! Exact copy of spans (file paths and JSON) from a long way back.
//!
//! A case holds a span of `span_len` tokens early in a haystack of filler; at the end the first
//! `cue_len` tokens of the span appear again and the model must continue with the rest, `distance`
//! tokens after the span's start. A case is correct when the model's argmax reproduces every
//! remaining token (teacher-forced, equivalent to greedy generation copying exactly; see the
//! [module docs](super)).
//!
//! ```text
//! filler [ span ............ ] filler ........ cue | rest of the span | pad
//!        ^ s                                   ^ s + distance
//! ```
//!
//! The window is `seq + 1` tokens with `seq = align_up(distance + span_len)`; the rest of the
//! span ends at `seq`.

use std::ops::Range;

use serde::{Deserialize, Serialize};

use super::Filler;
use super::predict::Predictor;
use super::retrieval::{Outcome, score_answers, summarise};
use crate::error::{Error, Result};
use crate::rng::Rng;

/// What a span's text looks like.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpanKind {
    Path,
    Json,
}

impl SpanKind {
    pub fn name(self) -> &'static str {
        match self {
            SpanKind::Path => "path",
            SpanKind::Json => "json",
        }
    }
}

const WORDS: [&str; 32] = [
    "src", "lib", "core", "models", "train", "config", "tests", "utils", "render", "cache",
    "index", "parser", "server", "client", "assets", "docs", "build", "target", "kernel", "driver",
    "plugin", "schema", "layout", "export", "import", "memory", "tokens", "shards", "eval",
    "bench", "data", "runtime",
];
const EXTS: [&str; 8] = ["rs", "toml", "json", "md", "py", "ts", "txt", "yaml"];
const KEYS: [&str; 16] = [
    "name", "path", "id", "query", "limit", "offset", "mode", "enabled", "timeout", "retries",
    "url", "pattern", "count", "version", "tag", "value",
];

fn path_text(rng: &mut Rng) -> String {
    let depth = 2 + rng.below(5) as usize;
    let mut parts: Vec<String> =
        (0..depth).map(|_| WORDS[rng.below(32) as usize].to_string()).collect();
    let n = rng.below(1000);
    parts.push(format!("{}_{}.{}", WORDS[rng.below(32) as usize], n, EXTS[rng.below(8) as usize]));
    format!("/{}\n", parts.join("/"))
}

fn json_text(rng: &mut Rng) -> String {
    let fields = 2 + rng.below(4) as usize;
    let mut out = String::from("{");
    for i in 0..fields {
        if i > 0 {
            out.push_str(", ");
        }
        let key = KEYS[rng.below(16) as usize];
        let value = match rng.below(4) {
            0 => format!("{}", rng.below(100_000)),
            1 => {
                if rng.below(2) == 0 {
                    "true".into()
                } else {
                    "false".into()
                }
            }
            2 => format!("\"{}\"", WORDS[rng.below(32) as usize]),
            _ => format!(
                "\"{}/{}.{}\"",
                WORDS[rng.below(32) as usize],
                WORDS[rng.below(32) as usize],
                EXTS[rng.below(8) as usize]
            ),
        };
        out.push_str(&format!("\"{key}\": {value}"));
    }
    out.push_str("}\n");
    out
}

/// `len` tokens of generated text of `kind` (items one per line, concatenated and cut), encoded
/// by `encode`. A function of the kind, seed and `index`.
pub fn span_tokens(
    kind: SpanKind,
    seed: u64,
    index: u64,
    len: usize,
    encode: &dyn Fn(&str) -> Vec<u16>,
) -> Vec<u16> {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ (kind as u64) << 56);
    let mut text = String::new();
    loop {
        text.push_str(&match kind {
            SpanKind::Path => path_text(&mut rng),
            SpanKind::Json => json_text(&mut rng),
        });
        let tokens = encode(&text);
        if tokens.len() >= len {
            return tokens[..len].to_vec();
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CopyConfig {
    pub span_lens: Vec<usize>,
    /// Tokens between a span's start and its copy's start.
    pub distances: Vec<usize>,
    pub kinds: Vec<SpanKind>,
    /// Tokens of the span repeated as the cue.
    pub cue_len: usize,
    /// Cases per (kind, span length, distance).
    pub per_cell: usize,
    /// `seq` is rounded up to this (32: the hybrid's block).
    pub align: usize,
}

impl Default for CopyConfig {
    fn default() -> Self {
        Self {
            span_lens: vec![32, 128, 256],
            distances: vec![1024, 4096, 16_384, 32_768],
            kinds: vec![SpanKind::Path, SpanKind::Json],
            cue_len: 8,
            per_cell: 4,
            align: 32,
        }
    }
}

impl CopyConfig {
    pub fn validate(&self) -> Result<()> {
        if self.span_lens.is_empty()
            || self.distances.is_empty()
            || self.kinds.is_empty()
            || self.per_cell == 0
        {
            return Err(Error::Config(
                "copy needs span lengths, distances, kinds and cases".into(),
            ));
        }
        if self.span_lens.iter().any(|&l| l <= self.cue_len + 1) || self.cue_len == 0 {
            return Err(Error::Config("copy spans must be longer than the cue".into()));
        }
        for &d in &self.distances {
            if self.span_lens.iter().any(|&l| d < l) {
                return Err(Error::Config(format!("copy distance {d} is shorter than a span")));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CopyCase {
    /// `seq + 1` tokens.
    pub tokens: Vec<u16>,
    /// Window positions of the span's remainder (what the model must produce).
    pub answer: Range<usize>,
    pub kind: SpanKind,
    pub span_len: usize,
    pub distance: usize,
}

/// Every case of the task, in (kind, span length, distance, index) order.
pub fn generate(
    cfg: &CopyConfig,
    seed: u64,
    filler: &Filler,
    encode: &dyn Fn(&str) -> Vec<u16>,
) -> Result<Vec<CopyCase>> {
    cfg.validate()?;
    let mut cases = Vec::new();
    let mut counter = 0u64;
    for &kind in &cfg.kinds {
        for &span_len in &cfg.span_lens {
            for &distance in &cfg.distances {
                for _ in 0..cfg.per_cell {
                    cases.push(generate_case(
                        cfg, seed, counter, kind, span_len, distance, filler, encode,
                    ));
                    counter += 1;
                }
            }
        }
    }
    Ok(cases)
}

#[allow(clippy::too_many_arguments)]
fn generate_case(
    cfg: &CopyConfig,
    seed: u64,
    index: u64,
    kind: SpanKind,
    span_len: usize,
    distance: usize,
    filler: &Filler,
    encode: &dyn Fn(&str) -> Vec<u16>,
) -> CopyCase {
    let seq = super::align_up(distance + span_len, cfg.align);
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xC0B1);
    let mut tokens = vec![0u16; seq + 1];
    filler.fill(&mut tokens, &mut rng);
    let span = span_tokens(kind, seed, index, span_len, encode);
    // The copy ends at seq; the cue is its first cue_len tokens.
    let copy_start = seq - (span_len - cfg.cue_len) - cfg.cue_len;
    let span_start = copy_start - distance;
    tokens[span_start..span_start + span_len].copy_from_slice(&span);
    tokens[copy_start..copy_start + span_len].copy_from_slice(&span);
    CopyCase {
        tokens,
        answer: copy_start + cfg.cue_len..copy_start + span_len,
        kind,
        span_len,
        distance,
    }
}

/// Exact-copy results for one group of cases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopyGroup {
    pub cases: usize,
    pub exact: f64,
    pub token_accuracy: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopyScore {
    pub overall: CopyGroup,
    /// By `kind`, by `span_len` and by `distance`, keyed `kind=path`, `len=128`, `dist=4096`.
    pub groups: std::collections::BTreeMap<String, CopyGroup>,
}

fn group(outcomes: &[&Outcome]) -> CopyGroup {
    let owned: Vec<Outcome> = outcomes.iter().map(|o| **o).collect();
    let (exact, token_accuracy, _) = summarise(&owned);
    CopyGroup { cases: owned.len(), exact, token_accuracy }
}

/// Scores the cases (one forward pass each).
pub fn score(pred: &dyn Predictor, cases: &[CopyCase]) -> Result<CopyScore> {
    let outcomes = score_answers(pred, cases.iter().map(|c| (&c.tokens[..], c.answer.clone())))?;
    let mut keyed: std::collections::BTreeMap<String, Vec<&Outcome>> = Default::default();
    for (c, o) in cases.iter().zip(&outcomes) {
        for key in [
            format!("kind={}", c.kind.name()),
            format!("len={}", c.span_len),
            format!("dist={}", c.distance),
        ] {
            keyed.entry(key).or_default().push(o);
        }
    }
    Ok(CopyScore {
        overall: group(&outcomes.iter().collect::<Vec<_>>()),
        groups: keyed.into_iter().map(|(k, v)| (k, group(&v))).collect(),
    })
}
