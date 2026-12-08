//! Evaluation: the metrics the test plan's steps 7 and 8 and arms 8e-8j score, as library calls
//! any kind or mode can use.
//!
//! - [`predict`]: [`predict::Predictor`] (teacher-forced scores of a window: per-token
//!   negative log-likelihood and the argmax) for the token baseline, the fallback decoder, the
//!   hybrid's autoregressive path and the hybrid's parallel-path upper bound, and
//!   [`predict::NextToken`] (next-token logits of a prefix) for generation.
//! - [`bytes`], [`bpb`]: held-out bits per byte, per named slice.
//! - [`decode`]: the hybrid's decode metrics: accepted prefix and first-rejection histograms in
//!   verified and parallel mode, with teacher and generated z-hat.
//! - [`copy`]: exact copy of 32-256 token spans from 1k to 32k tokens back.
//! - [`retrieval`]: the synthetic key-value retrieval task at 32k tokens.
//! - [`json`]: schema-constrained decoding of tool-call JSON and its validity check.
//! - [`genppl`]: generative perplexity of greedy and sampled output, scored by the token
//!   baseline.
//! - [`report`]: the per-run [`report::EvalReport`] and the seed-spread report.
//!
//! **Teacher-forced copy and retrieval.** A task whose answer is `a` tokens long is a window
//! `context + prompt + answer`; the model passes it in one forward pass and the answer counts as
//! produced exactly when its argmax at every answer position equals the true token. That is
//! equivalent to greedy generation reproducing the answer (by induction on the first
//! difference), costs one pass instead of one per token, and is what makes 32k contexts
//! affordable. The windows are `seq + 1` tokens: the model reads the first `seq`, so the answer
//! must end by `seq` (the last token is never scored by every predictor).
//!
//! **Determinism.** Generators draw from [`crate::rng`] only, so a case is a function of the
//! seed, its index and the config.

pub mod bpb;
pub mod bytes;
pub mod copy;
pub mod decode;
pub mod genppl;
pub mod json;
pub mod predict;
pub mod report;
pub mod retrieval;

use crate::rng::Rng;

/// Where a task's filler tokens (the haystack) come from.
#[derive(Debug, Clone, Copy)]
pub enum Filler<'a> {
    /// Uniform random ids in `low..vocab`.
    Random { low: u16, vocab: u16 },
    /// A contiguous run of the pool (real held-out text), starting at a seeded offset and
    /// wrapping. Ids in `avoid` are replaced by the next pool token.
    Pool { tokens: &'a [u16], avoid: &'a [u16] },
}

impl Filler<'_> {
    /// Fills `out`.
    pub fn fill(&self, out: &mut [u16], rng: &mut Rng) {
        match *self {
            Filler::Random { low, vocab } => {
                let span = u64::from(vocab.saturating_sub(low)).max(1);
                for t in out.iter_mut() {
                    *t = low + rng.below(span) as u16;
                }
            }
            Filler::Pool { tokens, avoid } => {
                if tokens.is_empty() {
                    out.fill(0);
                    return;
                }
                let mut at = rng.below(tokens.len() as u64) as usize;
                for t in out.iter_mut() {
                    while avoid.contains(&tokens[at]) && avoid.len() < tokens.len() {
                        at = (at + 1) % tokens.len();
                    }
                    *t = tokens[at];
                    at = (at + 1) % tokens.len();
                }
            }
        }
    }
}

/// `n` rounded up to a multiple of `align` (at least `align`).
pub fn align_up(n: usize, align: usize) -> usize {
    let align = align.max(1);
    n.max(1).div_ceil(align) * align
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filler_is_deterministic_and_avoids() {
        let pool: Vec<u16> = (0..50).collect();
        let f = Filler::Pool { tokens: &pool, avoid: &[3, 4] };
        let mut a = vec![0u16; 40];
        let mut b = vec![0u16; 40];
        f.fill(&mut a, &mut Rng::new(1));
        f.fill(&mut b, &mut Rng::new(1));
        assert_eq!(a, b);
        assert!(a.iter().all(|t| *t != 3 && *t != 4));
        let r = Filler::Random { low: 16, vocab: 32 };
        r.fill(&mut a, &mut Rng::new(2));
        assert!(a.iter().all(|t| (16..32).contains(t)));
    }

    #[test]
    fn align_up_rounds() {
        assert_eq!(align_up(1, 32), 32);
        assert_eq!(align_up(32, 32), 32);
        assert_eq!(align_up(33, 32), 64);
    }
}
