use crate::{
    Error, Result,
    arms::selected::SelectedRun,
    ledger::evidence::SelectedAttemptLog,
    state::{Operation, SampleUse, State},
};

use super::CheckedSelectedCase;

struct Lane {
    shard: usize,
    tokens: usize,
    observed: bool,
}

/// Runs only after the durable journal bound has limited the complete Step schedule, including
/// each accumulation. Failed attempts reuse the sampler prefix and never advance its state.
pub(super) fn check(
    case: &CheckedSelectedCase,
    history: Option<&SelectedAttemptLog>,
) -> Result<()> {
    let plan = &case.plan;
    let selected = plan.selected.as_deref().ok_or(Error::Invalid("no arm selected"))?;
    let lanes = plan
        .training_shards()
        .map(|index| {
            let range = plan.input().token_shards[index].range;
            let tokens = (range.end - range.start) / 4;
            lane(selected, index, tokens)
        })
        .collect::<Result<Vec<_>>>()?;
    let width = case.shape[0].min(lanes.len());
    if width == 0 {
        return Err(Error::Invalid("no training lane for the selected sampler"));
    }
    let mut sampler = State::new(plan.run().seeds.data);
    let mut settled = history
        .into_iter()
        .flat_map(SelectedAttemptLog::records)
        .filter(|row| row.operation == Operation::Step)
        .peekable();
    let mut expected = Vec::new();
    for step in 1..=plan.run().schedule.steps {
        expected.clear();
        for _ in 0..plan.run().accumulation {
            draw(&lanes, width, &mut sampler, &mut expected)?;
        }
        while let Some(row) = settled.next_if(|row| row.next_step == step) {
            if !expected.starts_with(&row.samples)
                || (row.commits_step() && expected.len() != row.samples.len())
            {
                return Err(Error::Journal(
                    "settled selected sample prefix differs from the sampler",
                ));
            }
        }
    }
    if settled.next().is_some() {
        return Err(Error::Journal("settled selected samples exceed the optimizer schedule"));
    }
    Ok(())
}

fn lane(selected: &SelectedRun, index: usize, tokens: usize) -> Result<Lane> {
    Ok(Lane { shard: index, tokens, observed: selected.position(index, tokens)?.has_supervision() })
}

fn draw(
    lanes: &[Lane],
    width: usize,
    state: &mut State,
    samples: &mut Vec<SampleUse>,
) -> Result<()> {
    let (draw, start) = state.draw_training_batch(lanes.len());
    let batch = (0..width).map(|i| &lanes[(start + i) % lanes.len()]);
    if !batch.clone().any(|lane| lane.observed) {
        return Err(Error::Admission("scheduled training batch has no supervised targets"));
    }
    samples.extend(batch.map(|lane| SampleUse { index: lane.shard, draw, tokens: lane.tokens }));
    state.cursor =
        state.cursor.checked_add(width as u64).ok_or(Error::Invalid("data cursor overflow"))?;
    Ok(())
}
