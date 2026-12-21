//! Request-local log probabilities from the full, unmasked model distribution.

use std::sync::{Arc, Mutex};

use serde::Serialize;
use serde_json::{Value, json};

use crate::constrain::Constraint;
use crate::sampling::top;

#[derive(Serialize)]
struct Alternative {
    token_id: u32,
    logprob: f64,
}

#[derive(Serialize)]
struct Score {
    token_id: u32,
    logprob: f64,
    top_logprobs: Vec<Alternative>,
}

fn validate_row(row: &[f32], token_id: u32) -> Result<f32, String> {
    let Some(&selected) = row.get(token_id as usize) else {
        return Err("token outside model vocabulary".into());
    };
    if !selected.is_finite() || row.iter().any(|x| x.is_nan() || *x == f32::INFINITY) {
        return Err("invalid model logits".into());
    }
    Ok(selected)
}

fn score(row: &[f32], token_id: u32, n: usize) -> Result<Score, String> {
    let selected = validate_row(row, token_id)?;
    // Subtract before summing, keeping even very unlikely forced tokens in log space.
    let peak = f64::from(row.iter().copied().fold(selected, f32::max));
    let shifted = |x: f32| f64::from(x) - peak;
    let normalizer = row.iter().map(|&x| shifted(x).exp()).sum::<f64>().ln();
    let logprob = |x| shifted(x) - normalizer;
    let top_logprobs = if n == 0 {
        Vec::new()
    } else {
        top(row, n)
            .into_iter()
            .filter(|(_, x)| x.is_finite())
            .map(|(token_id, x)| Alternative { token_id, logprob: logprob(x) })
            .collect()
    };
    Ok(Score { token_id, logprob: logprob(selected), top_logprobs })
}

/// Scores shared by the decode worker and the request that consumes the result.
#[derive(Clone)]
pub(crate) struct Trace {
    scores: Arc<Mutex<Result<Vec<Score>, String>>>,
    expected: usize,
}

impl Trace {
    /// Return the scored sequence or an error for invalid rows or incomplete forcing.
    pub(crate) fn finish(&self) -> Result<Value, String> {
        let scores = self.scores.lock().map_err(|_| "score collection interrupted")?;
        let content = scores.as_ref().map_err(Clone::clone)?;
        if self.expected != 0 && content.len() != self.expected {
            return Err("forced continuation incomplete".into());
        }
        let total: f64 = content.iter().map(|s| s.logprob).sum();
        Ok(json!({ "content": content, "sequence_logprob": total }))
    }
}

struct Observer {
    inner: Option<Box<dyn Constraint>>,
    n: usize,
    forced: Vec<u32>,
    position: usize,
    trace: Trace,
}

/// Wrap an optional grammar and record the selected token and up to n alternatives.
/// An empty continuation leaves selection to the sampler.
pub(crate) fn track(
    inner: Option<Box<dyn Constraint>>,
    n: usize,
    forced: Vec<u32>,
) -> (Box<dyn Constraint>, Trace) {
    let scores = Arc::new(Mutex::new(Ok(Vec::new())));
    let trace = Trace { scores, expected: forced.len() };
    let observer = Observer { inner, n, forced, position: 0, trace: trace.clone() };
    (Box::new(observer), trace)
}

impl Constraint for Observer {
    fn needs_logits(&self) -> bool {
        true
    }

    fn masks_tokens(&self) -> bool {
        !self.forced.is_empty() || self.inner.is_some()
    }

    fn allows(&self, token: u32) -> bool {
        (self.forced.is_empty() || self.forced.get(self.position) == Some(&token))
            && self.inner.as_ref().is_none_or(|c| c.allows(token))
    }

    fn observe_boundary(&self, token: Option<u32>, logits: &[f32]) {
        let result = token
            .ok_or_else(|| "no token selected from model logits".to_owned())
            .and_then(|id| validate_row(logits, id));
        if let Err(error) = result
            && let Ok(mut scores) = self.trace.scores.lock()
            && scores.is_ok()
        {
            *scores = Err(error);
        }
    }

    fn observe(&self, token: u32, logits: &[f32]) {
        let result = score(logits, token, self.n);
        let Ok(mut scores) = self.trace.scores.lock() else { return };
        let Ok(content) = &mut *scores else { return };
        if content.len() != self.position || !self.allows(token) {
            *scores = Err("token score out of sequence".into());
            return;
        }
        match result {
            Ok(entry) => content.push(entry),
            Err(err) => *scores = Err(err),
        }
    }

    fn advance(&mut self, token: u32) {
        if let Some(c) = &mut self.inner {
            c.advance(token);
        }
        self.position += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{Sampler, SamplingParams};

    #[test]
    fn forced_tail_uses_full_mass_even_beyond_the_candidate_limit() {
        let mut row = vec![0.0; 300];
        row[299] = -1000.0;
        let (mut observer, trace) = track(None, 3, vec![299, 0]);
        let mut sampler = Sampler::new(SamplingParams { top_k: 1, ..Default::default() });
        for expected in [299, 0] {
            let token = sampler.pick(&row, Some(&*observer)).unwrap();
            assert_eq!(token, expected);
            observer.observe(token, &row);
            observer.advance(token);
        }
        let result = trace.finish().unwrap();
        let first = &result["content"][0];
        let log_mass = 299_f64.ln();
        assert!((first["logprob"].as_f64().unwrap() + 1000.0 + log_mass).abs() < 1e-6);
        let alternatives = first["top_logprobs"].as_array().unwrap();
        assert_eq!(alternatives.len(), 3);
        let mass: f64 = alternatives.iter().map(|a| a["logprob"].as_f64().unwrap().exp()).sum();
        assert!((mass - 3.0 / 299.0).abs() < 1e-10);
        let total = result["sequence_logprob"].as_f64().unwrap();
        assert!((total + 1000.0 + 2.0 * log_mass).abs() < 1e-3);
    }

    #[test]
    fn scores_are_ordered_and_stable_with_a_large_common_offset() {
        let (observer, trace) = track(None, 3, vec![]);
        assert!(!observer.masks_tokens());
        observer.observe(0, &[10001.0, 10000.0, 10002.0]);
        let result = trace.finish().unwrap();
        let top = result["content"][0]["top_logprobs"].as_array().unwrap();
        assert_eq!(top[0]["token_id"], 2);
        assert_eq!(top[1]["token_id"], 0);
        assert_eq!(top[2]["token_id"], 1);
        assert_eq!(top[1]["logprob"], result["sequence_logprob"]);
        let mass: f64 = top.iter().map(|a| a["logprob"].as_f64().unwrap().exp()).sum();
        assert!((mass - 1.0).abs() < 1e-10);
    }

    #[test]
    fn boundary_rows_are_validated_without_becoming_content() {
        use crate::testing::{BYTE_TOKENIZER_SIZE, byte_tokenizer};
        use crate::vocab::Vocab;

        let ids = Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap().ids;
        let mut sampler = Sampler::new(SamplingParams::GREEDY);
        for boundary in [ids.im_end, ids.eoc] {
            let mut row = vec![0.0; BYTE_TOKENIZER_SIZE];
            row[boundary as usize] = 1.0;
            let (observer, trace) = track(None, 0, vec![]);
            let mask = Some(observer.as_ref());
            assert_eq!(sampler.pick_next(&row, mask, ids, Some(ids.eoc)), boundary);
            assert_eq!(trace.finish().unwrap()["content"], json!([]));

            row[65] = f32::NAN;
            assert_eq!(sampler.pick_next(&row, mask, ids, Some(ids.eoc)), boundary);
            assert!(trace.finish().is_err());
        }
    }

    #[test]
    fn invalid_or_incomplete_scores_fail() {
        let (observer, trace) = track(None, 0, vec![0, 1]);
        observer.observe(0, &[0.0, 1.0]);
        assert!(trace.finish().is_err());
        for row in [vec![], vec![0.0, f32::NAN], vec![f32::NEG_INFINITY]] {
            let (observer, trace) = track(None, 0, vec![]);
            observer.observe(0, &row);
            assert!(trace.finish().is_err());
        }
    }
}
