use burn::module::Module;
use cursus_model::looped::{LoopLm, SequenceLayout};
use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Purpose, StagedShards},
    ledger::Cost,
    manifest::Stage,
    state::StopReason,
    trainer::Trainer,
};

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// One committed input/readout row from the decoder.
pub struct DecodeRecord {
    pub position: usize,
    pub observed_id: usize,
    pub next_id: usize,
    pub score_bits: u32,
    pub logical_passes: usize,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// The exact greedy generated IDs and the full committed transcript.
pub struct Decoded {
    pub generated: Vec<usize>,
    pub records: Vec<DecodeRecord>,
}

/// Greedy causal replay. Observers receive committed rows and cannot supply tokens or modify state.
#[cfg(test)]
pub(crate) fn decode(
    model: &LoopLm,
    prompt: &[usize],
    steps: usize,
    observer: Option<&mut dyn FnMut(&DecodeRecord)>,
) -> Result<Decoded> {
    decode_checked(model, prompt, steps, observer, |_| Ok(()))
}

pub(crate) fn decode_checked(
    model: &LoopLm,
    prompt: &[usize],
    steps: usize,
    mut observer: Option<&mut dyn FnMut(&DecodeRecord)>,
    mut before_token: impl FnMut(usize) -> Result<()>,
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
        before_token(position)?;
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
    /// Decodes an admitted development shard with a request-local cache and bounded shape.
    pub fn evaluate(
        &mut self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        shard: usize,
        steps: usize,
        trace: Option<&mut dyn FnMut(&DecodeRecord)>,
    ) -> Result<Decoded> {
        self.live(authority, Purpose::Evaluate)?;
        let run = self.plan.run();
        let approved = run.shards.get(shard).ok_or(Error::Admission("unknown evaluation shard"))?;
        let prompt_len = (approved.range.end - approved.range.start) / 4;
        let total = prompt_len.checked_add(steps).ok_or(Error::Stop(StopReason::Resource))?;
        if steps == 0 || steps > run.max_decode_tokens || total > run.max_eval_positions {
            return Err(Error::Stop(StopReason::Resource));
        }
        let state_limit = total - 1;
        let config = self.model().config();
        let schedules = vec![config.full_schedule(); state_limit];
        let forecast = config.work(&schedules, SequenceLayout::Streaming, 4)?.forward_macs();
        let prior = self.state().cost.total(self.evaluation_cost);
        let budget = run.budget(self.arm);
        if prior.work_macs.saturating_add(forecast) > budget.work_macs {
            return Err(Error::Stop(StopReason::Work));
        }
        let ids: Vec<_> =
            self.plan.sample(authority, Purpose::Evaluate, staged, shard, |bytes| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| u32::from_le_bytes(*bytes) as usize)
                    .collect()
            })?;
        self.live(authority, Purpose::Evaluate)?;
        let start = std::time::Instant::now();
        let mut attempted = 0;
        let decoded = cursus_guard::loss::catch_device_loss(|| {
            let model = self.model().valid();
            decode_checked(&model, &ids, steps, trace, |position| {
                self.live(authority, Purpose::Evaluate)?;
                let elapsed = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
                if prior.wall_ms.saturating_add(elapsed) > budget.wall_ms {
                    return Err(Error::Stop(StopReason::Wall));
                }
                attempted = position + 1;
                Ok(())
            })
        });
        let elapsed = if run.stage == Stage::Synthetic {
            0
        } else {
            u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
        };
        let work_macs = if attempted == 0 {
            0
        } else {
            config.work(&schedules[..attempted], SequenceLayout::Streaming, 4)?.forward_macs()
        };
        self.evaluation_cost =
            self.evaluation_cost.total(Cost { wall_ms: elapsed, work_macs, ..Cost::default() });
        match decoded {
            Ok(decoded) => decoded,
            Err(_) => {
                self.stop();
                Err(Error::Stop(StopReason::DeviceLost))
            }
        }
    }
}
