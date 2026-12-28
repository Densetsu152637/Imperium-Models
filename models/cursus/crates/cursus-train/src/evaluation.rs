use burn::module::Module;
use cursus_model::looped::LoopLm;
use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Purpose, StagedShards},
    trainer::Trainer,
};

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeRecord {
    pub position: usize,
    pub observed_id: usize,
    pub next_id: usize,
    pub score_bits: u32,
    pub logical_passes: usize,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Decoded {
    pub generated: Vec<usize>,
    pub records: Vec<DecodeRecord>,
}

/// Greedy causal replay. Observers receive committed rows and cannot supply tokens or modify state.
pub fn decode(
    model: &LoopLm,
    prompt: &[usize],
    steps: usize,
    mut observer: Option<&mut dyn FnMut(&DecodeRecord)>,
) -> Result<Decoded> {
    if prompt.is_empty() || steps == 0 {
        return Err(Error::Invalid("decode requires a prompt and a positive answer bound"));
    }
    let limit = prompt.len().checked_add(steps - 1).ok_or(Error::Invalid("decode extent"))?;
    let mut state = model.new_state(0, limit)?;
    let schedule = model.config().full_schedule();
    let mut records = Vec::with_capacity(limit);
    let mut generated = Vec::with_capacity(steps);
    let mut next = prompt[0];
    for position in 0..limit {
        let token = prompt.get(position).copied().unwrap_or(next);
        let logits = model
            .step(&mut state, token, schedule)?
            .logits
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|_| Error::Invalid("decode precision differs"))?;
        let (best, score) = best_finite(&logits)?;
        next = best;
        let committed = DecodeRecord {
            position,
            observed_id: token,
            next_id: next,
            score_bits: score.to_bits(),
            logical_passes: schedule.executed,
        };
        if position >= prompt.len() - 1 {
            generated.push(next);
        }
        if let Some(observer) = &mut observer {
            observer(&committed);
        }
        records.push(committed);
    }
    Ok(Decoded { generated, records })
}

fn best_finite(logits: &[f32]) -> Result<(usize, f32)> {
    let mut tokens = logits.iter().copied().enumerate();
    let mut best = tokens.next().ok_or(Error::Invalid("empty decoder readout"))?;
    for item in tokens {
        if !item.1.is_finite() {
            return Err(Error::Invalid("nonfinite decoder score"));
        }
        if item.1 > best.1 {
            best = item;
        }
    }
    if !best.1.is_finite() {
        return Err(Error::Invalid("nonfinite decoder score"));
    }
    Ok(best)
}

impl Trainer {
    /// Decodes from an expressly admitted development shard using a request-local cache.
    pub fn evaluate(
        &self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        shard: usize,
        steps: usize,
        trace: Option<&mut dyn FnMut(&DecodeRecord)>,
    ) -> Result<Decoded> {
        let ids: Vec<_> =
            self.plan.sample(authority, Purpose::Evaluate, staged, shard, |bytes| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| u32::from_le_bytes(*bytes) as usize)
                    .collect()
            })?;
        let model = self.model().valid();
        decode(&model, &ids, steps, trace)
    }
}
