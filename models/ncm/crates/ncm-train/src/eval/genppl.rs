//! Generative perplexity: text a model writes, scored by the token baseline.
//!
//! For each prompt (the first `prompt_len` tokens of a held-out window) the generator writes
//! `gen_len` tokens, greedily and by sampling at `temperature`; the scorer, the token baseline,
//! reads prompt plus output and the perplexity is `exp` of its mean nll over the generated
//! tokens. Scoring the baseline's own output with the baseline gives the reference the plan's
//! pass rule compares against (the same temperature, within 10%): call [`gen_ppl`] once with the
//! generator under test and once with the baseline as generator.

use serde::{Deserialize, Serialize};

use super::predict::{NextToken, Predictor};
use crate::error::Result;
use crate::rng::Rng;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    Greedy,
    /// Softmax sampling at this temperature.
    Temperature(f64),
}

/// A token from `logits`, restricted to `allowed` when given. Greedy takes the largest allowed
/// logit (lowest id on ties); sampling draws from the allowed softmax.
pub fn pick_token(
    logits: &[f32],
    allowed: Option<&[bool]>,
    sampling: Sampling,
    rng: &mut Rng,
) -> u16 {
    let ok = |i: usize| allowed.is_none_or(|a| a.get(i).copied().unwrap_or(false));
    let best = (0..logits.len())
        .filter(|&i| ok(i))
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a)))
        .unwrap_or(0);
    match sampling {
        Sampling::Greedy => best as u16,
        Sampling::Temperature(t) => {
            let t = t.max(1e-6);
            let top = f64::from(logits[best]);
            let weights: Vec<f64> = (0..logits.len())
                .map(|i| if ok(i) { ((f64::from(logits[i]) - top) / t).exp() } else { 0.0 })
                .collect();
            let total: f64 = weights.iter().sum();
            let mut u = rng.uniform() * total;
            for (i, w) in weights.iter().enumerate() {
                if *w > 0.0 {
                    if u < *w {
                        return i as u16;
                    }
                    u -= w;
                }
            }
            best as u16
        }
    }
}

/// Writes `n` tokens after `prompt`.
pub fn generate(
    model: &dyn NextToken,
    prompt: &[u16],
    n: usize,
    sampling: Sampling,
    rng: &mut Rng,
) -> Result<Vec<u16>> {
    let mut seq = prompt.to_vec();
    for _ in 0..n {
        let logits = model.next_logits(&seq)?;
        seq.push(pick_token(&logits, None, sampling, rng));
    }
    Ok(seq.split_off(prompt.len()))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GenPplConfig {
    pub prompt_len: usize,
    pub gen_len: usize,
    pub temperature: f64,
    pub seed: u64,
}

impl Default for GenPplConfig {
    fn default() -> Self {
        Self { prompt_len: 64, gen_len: 128, temperature: 0.7, seed: 1 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GenPpl {
    pub greedy: f64,
    pub sampled: f64,
    /// Generated tokens scored per mode.
    pub tokens: usize,
}

fn perplexity(
    scorer: &dyn Predictor,
    prompts: &[Vec<u16>],
    outputs: &[Vec<u16>],
) -> Result<(f64, usize)> {
    let mut nats = 0.0;
    let mut tokens = 0;
    for (p, o) in prompts.iter().zip(outputs) {
        let mut window = p.clone();
        window.extend_from_slice(o);
        // The scorer must see the generated tokens as targets: from = prompt length.
        let s = scorer.score_batch(&[&window], p.len(), false)?.pop().expect("one window");
        for pos in p.len().max(s.first)..window.len().min(s.end()) {
            nats += f64::from(s.nll_at(pos));
            tokens += 1;
        }
    }
    Ok(((nats / tokens.max(1) as f64).exp(), tokens))
}

/// Generates from each prompt under `generator`, greedily and sampled, and scores the outputs
/// with `scorer`.
pub fn gen_ppl(
    generator: &dyn NextToken,
    scorer: &dyn Predictor,
    prompts: &[Vec<u16>],
    cfg: &GenPplConfig,
) -> Result<GenPpl> {
    let mut rng = Rng::new(cfg.seed);
    let greedy: Vec<Vec<u16>> = prompts
        .iter()
        .map(|p| generate(generator, p, cfg.gen_len, Sampling::Greedy, &mut rng))
        .collect::<Result<_>>()?;
    let sampled: Vec<Vec<u16>> = prompts
        .iter()
        .map(|p| {
            generate(generator, p, cfg.gen_len, Sampling::Temperature(cfg.temperature), &mut rng)
        })
        .collect::<Result<_>>()?;
    let (g, tokens) = perplexity(scorer, prompts, &greedy)?;
    let (s, _) = perplexity(scorer, prompts, &sampled)?;
    Ok(GenPpl { greedy: g, sampled: s, tokens })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_the_largest_allowed_logit() {
        let logits = [0.1, 2.0, 1.0, 2.0];
        let mut rng = Rng::new(1);
        assert_eq!(
            pick_token(&logits, None, Sampling::Greedy, &mut rng),
            1,
            "ties go to the lowest id"
        );
        let allowed = [true, false, true, false];
        assert_eq!(pick_token(&logits, Some(&allowed), Sampling::Greedy, &mut rng), 2);
    }

    #[test]
    fn sampling_only_draws_allowed_tokens_and_follows_the_logits() {
        let logits = [0.0, 3.0, 0.0, 3.0];
        let allowed = [true, true, true, false];
        let mut rng = Rng::new(9);
        let mut counts = [0usize; 4];
        for _ in 0..2000 {
            counts[pick_token(&logits, Some(&allowed), Sampling::Temperature(1.0), &mut rng)
                as usize] += 1;
        }
        assert_eq!(counts[3], 0);
        assert!(counts[1] > counts[0] * 5, "{counts:?}");
        // The same seed gives the same draws.
        let draw = |s| pick_token(&logits, None, Sampling::Temperature(1.0), &mut Rng::new(s));
        assert_eq!(draw(4), draw(4));
    }
}
