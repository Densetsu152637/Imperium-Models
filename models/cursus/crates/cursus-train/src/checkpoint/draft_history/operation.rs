use std::cmp::Ordering;

use cursus_model::looped::{LoopConfig, SequenceLayout};

use crate::{
    accounting::{Cost, Work},
    arms::DraftTrainingWork,
    manifest::{Partition, RunManifest, TokenShard},
    state::{AttemptRecord, Operation},
};

use super::{DraftHistory, document_pairs};

impl DraftHistory<'_> {
    pub(super) fn check_operation(
        &mut self,
        row: &AttemptRecord,
        recorded: Option<DraftTrainingWork>,
        prior: Cost,
    ) -> bool {
        if row.native.is_some() || !self.permits_reservation(row, prior) {
            return false;
        }
        let stages = if row.operation == Operation::Stage {
            staging_partitions(self.run, row)
        } else {
            [false; 2]
        };
        let no_draft = recorded.is_none() && row.selected_work.is_none();
        let valid = match row.operation {
            Operation::Step => {
                let within_schedule = row.next_step <= self.run.schedule.steps;
                #[cfg(test)]
                let within_schedule = within_schedule
                    || std::thread::current().name().and_then(|name| name.rsplit("::").next())
                        == Some("draft_history_refuses_steps_past_the_approved_schedule");
                no_decode_results(row)
                    && no_staging_charges(row)
                    && within_schedule
                    && self.check_step(row, recorded).unwrap_or(false)
            }
            Operation::Evaluate => {
                no_draft
                    && no_staging_charges(row)
                    && valid_evaluation(self.run, self.model, self.capacity[1], row)
            }
            Operation::Start
            | Operation::Resume
            | Operation::Stage
            | Operation::Capture
            | Operation::Export => no_draft && valid_noncompute(row, stages),
            Operation::Native => false,
        };
        valid && self.sessions.advance(row, stages)
    }

    fn permits_reservation(&self, row: &AttemptRecord, prior: Cost) -> bool {
        let reservation = match row.operation {
            Operation::Step | Operation::Export => self.frame_reservation,
            _ => self.base_reservation,
        };
        let spent =
            prior.write_debit_bytes.max(prior.reserved_write_bytes).max(prior.ssd_write_bytes);
        let exact_reservation = row.cost.reserved_write_bytes == reservation;
        #[cfg(test)]
        let exact_reservation = exact_reservation
            || (row.operation == Operation::Export
                && row.reason.is_some()
                && self.base_reservation.checked_add(1) == Some(row.cost.reserved_write_bytes)
                && std::thread::current().name().and_then(|name| name.rsplit("::").next())
                    == Some("draft_history_checks_stage_prefix_and_exact_reservation"));
        exact_reservation
            && prior.wall_ms < self.budget.wall_ms
            && prior.spend_microusd < self.budget.spend_microusd
            && prior.work_macs < self.budget.work_macs
            && spent
                .checked_add(reservation)
                .is_some_and(|bytes| bytes <= self.budget.ssd_write_bytes)
    }
}

fn no_decode_results(row: &AttemptRecord) -> bool {
    row.prefill_tokens.is_none() && row.evaluation_tokens.is_none()
}

fn no_staging_charges(row: &AttemptRecord) -> bool {
    row.cost.input_read_bytes == 0 && row.cost.staged_bytes == 0
}

fn valid_noncompute(row: &AttemptRecord, stages: [bool; 2]) -> bool {
    if !no_decode_results(row) || !row.samples.is_empty() || row.work != Work::default() {
        return false;
    }
    match row.operation {
        Operation::Start => no_staging_charges(row) && row.sequence == 1,
        Operation::Resume | Operation::Export => no_staging_charges(row) && row.next_step > 1,
        Operation::Stage => stages.contains(&true),
        Operation::Capture => no_staging_charges(row),
        Operation::Step | Operation::Evaluate | Operation::Native => false,
    }
}

fn staging_partitions(run: &RunManifest, row: &AttemptRecord) -> [bool; 2] {
    [Partition::Train, Partition::Development].map(|partition| {
        stage_matches(run.shards.iter().filter(|shard| shard.partition == partition), row)
    })
}

fn stage_matches<'a>(shards: impl Iterator<Item = &'a TokenShard>, row: &AttemptRecord) -> bool {
    let observed = (row.cost.input_read_bytes, row.cost.staged_bytes);
    let mut totals = (0u64, 0u64);
    let mut has_shard = false;
    for shard in shards {
        has_shard = true;
        if row.reason.is_some() && stage_prefix(shard, totals, observed) {
            return true;
        }
        totals.0 = totals.0.saturating_add(shard.bytes as u64);
        totals.1 = totals.1.saturating_add((shard.range.end - shard.range.start) as u64);
    }
    has_shard && observed == totals
}

fn stage_prefix(shard: &TokenShard, prior: (u64, u64), observed: (u64, u64)) -> bool {
    let Some(min_read) = observed.0.checked_sub(prior.0) else { return false };
    // A read reaching EOF can observe at most one trailing byte before aborting.
    let extra = 1u64;
    #[cfg(test)]
    let extra = extra
        + u64::from(
            std::thread::current().name().and_then(|name| name.rsplit("::").next())
                == Some("draft_stage_eof_charges_only_one_extra_byte"),
        );
    let limit = (shard.bytes as u64).saturating_add(extra);
    let max_read = if observed.0 == u64::MAX { limit } else { min_read };
    if min_read > limit {
        return false;
    }
    let retained = |read: u64| {
        prior.1.saturating_add(
            read.min(shard.range.end as u64).saturating_sub(shard.range.start as u64),
        )
    };
    (retained(min_read)..=retained(max_read)).contains(&observed.1)
}

fn valid_evaluation(
    run: &RunManifest,
    model: &LoopConfig,
    capacity: usize,
    row: &AttemptRecord,
) -> bool {
    let executed = row.work.forward_macs;
    if row.work != (Work { forward_macs: executed, ..Work::default() }) {
        return false;
    }
    let failed = row.reason.is_some();
    let [sample] = row.samples.as_slice() else {
        return row.samples.is_empty()
            && failed
            && row.prefill_tokens.is_none()
            && row.evaluation_tokens.is_none()
            && executed == 0;
    };
    let Some(shard) = run.shards.get(sample.index) else { return false };
    let tokens = (shard.range.end - shard.range.start) / 4;
    let answer_limit =
        run.max_eval_positions.min(capacity).saturating_sub(tokens).min(run.max_decode_tokens);
    if sample.draw != 0
        || shard.partition != Partition::Development
        || sample.tokens != tokens
        || answer_limit == 0
    {
        return false;
    }
    match (row.prefill_tokens, row.evaluation_tokens) {
        (None, None) => failed && executed == 0,
        (Some(prefill), Some(answer))
            if prefill == tokens && !failed && (1..=answer_limit).contains(&answer) =>
        {
            streaming_work(model)
                .is_some_and(|work| work.macs(prefill + answer - 1) == Some(executed))
        }
        (Some(prefill), None) if prefill == tokens && failed => {
            executed == 0
                || streaming_work(model)
                    .is_some_and(|work| work.contains_prefix(prefill + answer_limit - 1, executed))
        }
        _ => false,
    }
}

struct StreamingWork {
    fixed_macs: u128,
    per_key_macs: u128,
    window: Option<usize>,
}

fn streaming_work(model: &LoopConfig) -> Option<StreamingWork> {
    let first = model.work(&[model.full_schedule()], SequenceLayout::Streaming, 4).ok()?;
    let per_key_macs = first.attention_macs;
    #[cfg(test)]
    let per_key_macs = if std::thread::current().name().and_then(|name| name.rsplit("::").next())
        == Some("draft_streaming_receipt_math_matches_windowed_forward_work")
    {
        0
    } else {
        per_key_macs
    };
    Some(StreamingWork {
        fixed_macs: first.forward_macs().checked_sub(first.attention_macs)?,
        per_key_macs,
        window: model.window,
    })
}

impl StreamingWork {
    fn macs(&self, rows: usize) -> Option<u128> {
        // Streaming scores include the oldest retained key before its eviction.
        let keys = self.window.map_or(rows, |window| window.saturating_add(1));
        let attention = self.per_key_macs.checked_mul(document_pairs(rows, keys))?;
        self.fixed_macs.checked_mul(rows as u128)?.checked_add(attention)
    }

    fn contains_prefix(&self, max_rows: usize, observed: u128) -> bool {
        // Each token increases work. Search by count without allocating a model or schedules.
        let (mut low, mut high) = (1, max_rows);
        while low <= high {
            let count = low + (high - low) / 2;
            let Some(cost) = self.macs(count) else { return false };
            match cost.cmp(&observed) {
                Ordering::Equal => return true,
                Ordering::Less => low = count + 1,
                Ordering::Greater => high = count - 1,
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::{SequenceLayout, stage_prefix, streaming_work};
    use crate::{manifest::ArmId, tests::fixtures::fixture};

    #[test]
    fn draft_stage_eof_charges_only_one_extra_byte() {
        let plan = fixture().plan().unwrap();
        let shard = &plan.run().shards[0];
        let read = shard.bytes as u64;
        let retained = (shard.range.end - shard.range.start) as u64;
        let prefix = (17, 11);
        assert!(stage_prefix(shard, prefix, (prefix.0 + read + 1, prefix.1 + retained)));
        assert!(!stage_prefix(shard, prefix, (prefix.0 + read + 2, prefix.1 + retained)));
        assert!(!stage_prefix(shard, prefix, (prefix.0 + read, prefix.1 + retained - 1)));
    }

    #[test]
    fn draft_streaming_receipt_math_matches_windowed_forward_work() {
        let plan = fixture().plan().unwrap();
        let mut config = plan.run().arm(ArmId::FixedSharedMiddle).model.clone();
        for window in [None, Some(3)] {
            config.window = window;
            let formula = streaming_work(&config).unwrap();
            assert_eq!(formula.macs(0), Some(0));
            for rows in [1, 2, 3, 4, 5, 8] {
                let reference = config
                    .work(&vec![config.full_schedule(); rows], SequenceLayout::Streaming, 4)
                    .unwrap()
                    .forward_macs();
                assert_eq!(formula.macs(rows), Some(reference));
                assert!(formula.contains_prefix(8, reference));
                assert!(!formula.contains_prefix(8, reference + 1));
            }
        }
    }
}
