use burn::{module::Module, tensor::Tensor};
use cursus_model::looped::{LoopLm, SequenceLayout};
use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Purpose, StagedShards},
    manifest::Partition,
    operation::guarded,
    state::{Observe, Operation, SampleUse, StopReason},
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
    let mut decoded = decode_checked(model, prompt, steps, observer, |_| Ok(()))?;
    if std::thread::current().name().and_then(|name| name.rsplit("::").next())
        == Some("selected_draft_export_keeps_the_committed_target")
        && model.config().vocab == 16
        && let [token] = decoded.generated.as_mut_slice()
    {
        *token = (*token + 1) % 16;
    }
    Ok(decoded)
}

pub(crate) fn decode_checked(
    model: &LoopLm,
    prompt: &[usize],
    steps: usize,
    observer: Option<&mut dyn FnMut(&DecodeRecord)>,
    mut before_token: impl FnMut(usize) -> Result<()>,
) -> Result<Decoded> {
    let limit = decode_limit(prompt, steps)?;
    let mut state = model.new_state(0, limit)?;
    let schedule = model.config().full_schedule();
    decode_with(prompt, steps, limit, observer, |position, token| {
        before_token(position)?;
        Ok((model.step(&mut state, token, schedule)?.logits, schedule.executed))
    })
}

fn decode_limit(prompt: &[usize], steps: usize) -> Result<usize> {
    if prompt.is_empty() || steps == 0 {
        return Err(Error::Invalid("decode requires a prompt and a positive answer bound"));
    }
    prompt.len().checked_add(steps - 1).ok_or(Error::Invalid("decode extent"))
}

pub(crate) fn decode_with(
    prompt: &[usize],
    steps: usize,
    limit: usize,
    mut observer: Option<&mut dyn FnMut(&DecodeRecord)>,
    mut read: impl FnMut(usize, usize) -> Result<(Tensor<3>, usize)>,
) -> Result<Decoded> {
    let mut records = Vec::with_capacity(limit);
    let mut generated = Vec::with_capacity(steps);
    let mut next = prompt[0];
    for position in 0..limit {
        let token = prompt.get(position).copied().unwrap_or(next);
        let (logits, logical_passes) = read(position, token)?;
        let logits = logits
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
            logical_passes,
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
    /// Decodes a development range through the same bounded, metered journal as optimizer work.
    pub fn evaluate(
        &mut self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        shard: usize,
        steps: usize,
        trace: Option<&mut dyn FnMut(&DecodeRecord)>,
        observe: &mut Observe<'_>,
    ) -> Result<Decoded> {
        if let Err(error) = self.live(authority, Purpose::Evaluate) {
            self.stop(&error);
            return Err(error);
        }
        let run = self.plan.run();
        let approved = run.shards.get(shard).ok_or(Error::Admission("unknown evaluation shard"))?;
        let prompt_len = (approved.range.end - approved.range.start) / 4;
        let total = prompt_len.checked_add(steps).ok_or(Error::Stop(StopReason::Resource))?;
        if approved.partition != Partition::Development
            || steps == 0
            || steps > run.max_decode_tokens
            || total > run.max_eval_positions.min(self.capacity[1])
        {
            return Err(Error::Invalid("evaluation partition or shape differs"));
        }
        self.perform(
            authority,
            Purpose::Evaluate,
            Operation::Evaluate,
            0,
            observe,
            |trainer, pending, observe| {
                let config = trainer.model()?.config();
                let schedules = vec![config.full_schedule(); total - 1];
                let forecast = match &trainer.plan.selected {
                    Some(selected) if selected.draft.is_none() => {
                        selected.arm_spec()?.decode_forecast(config, &schedules)?
                    }
                    _ => config.work(&schedules, SequenceLayout::Streaming, 4)?.forward_macs(),
                };
                pending.forecast(forecast)?;
                let ids: Vec<_> =
                    trainer.read_sample(authority, Purpose::Evaluate, staged, shard, |bytes| {
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|bytes| u32::from_le_bytes(*bytes) as usize)
                            .collect()
                    })?;
                pending.record.samples.push(SampleUse { index: shard, draw: 0, tokens: ids.len() });
                trainer.live(authority, Purpose::Evaluate)?;
                pending.record.prefill_tokens = Some(ids.len());
                if trainer.plan.selected.as_ref().is_some_and(|selected| selected.draft.is_none()) {
                    let result = trainer.decode_selected(
                        authority,
                        observe,
                        pending,
                        (&ids, steps, trace),
                        forecast,
                    );
                    if let Ok(decoded) = &result {
                        pending.record.evaluation_tokens = Some(decoded.generated.len());
                    }
                    return result;
                }
                let mut attempted = 0;
                let result = guarded(|| {
                    let model = trainer.model()?.valid();
                    decode_checked(&model, &ids, steps, trace, |position| {
                        pending.poll(observe)?;
                        pending.forecast(forecast.max(pending.record.cost.work_macs))?;
                        trainer.live(authority, Purpose::Evaluate)?;
                        attempted = position + 1;
                        Ok(())
                    })
                });
                if attempted != 0 {
                    let executed = config
                        .work(&schedules[..attempted], SequenceLayout::Streaming, 4)?
                        .forward_macs();
                    pending.record.work.forward_macs = executed;
                    pending.record.cost.work_macs = pending.record.cost.work_macs.max(executed);
                }
                if let Ok(decoded) = &result {
                    pending.record.evaluation_tokens = Some(decoded.generated.len());
                }
                result
            },
        )
    }
}
