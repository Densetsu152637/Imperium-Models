use std::cmp::Ordering;

use cursus_model::looped::{LoopConfig, SequenceLayout};

use crate::{
    accounting::Work,
    arms::DraftTrainingWork,
    manifest::{Partition, RunManifest},
    operation::write_reservation,
    state::{AttemptRecord, Operation},
};

use super::{DraftHistory, document_pairs};

impl DraftHistory<'_> {
    pub(super) fn check_operation(
        &mut self,
        row: &AttemptRecord,
        recorded: Option<DraftTrainingWork>,
    ) -> bool {
        if row.native.is_some() {
            return false;
        }
        let Ok(base_reservation) = write_reservation(0) else { return false };
        let no_draft = recorded.is_none() && row.selected_work.is_none();
        match row.operation {
            Operation::Step => {
                no_decode_results(row)
                    && no_staging_charges(row)
                    && row.cost.reserved_write_bytes > base_reservation
                    && self.check_step(row, recorded).unwrap_or(false)
            }
            Operation::Evaluate => {
                no_draft
                    && no_staging_charges(row)
                    && row.cost.reserved_write_bytes == base_reservation
                    && valid_evaluation(self.run, self.model, self.capacity[1], row)
            }
            Operation::Start
            | Operation::Resume
            | Operation::Stage
            | Operation::Capture
            | Operation::Export => no_draft && valid_noncompute(self.run, row, base_reservation),
            Operation::Native => false,
        }
    }
}

fn no_decode_results(row: &AttemptRecord) -> bool {
    row.prefill_tokens.is_none() && row.evaluation_tokens.is_none()
}

fn no_staging_charges(row: &AttemptRecord) -> bool {
    row.cost.input_read_bytes == 0 && row.cost.staged_bytes == 0
}

fn valid_noncompute(run: &RunManifest, row: &AttemptRecord, base_reservation: u64) -> bool {
    if !no_decode_results(row) || !row.samples.is_empty() || row.work != Work::default() {
        return false;
    }
    let no_payload = row.cost.reserved_write_bytes == base_reservation;
    let journal_only = no_payload && no_staging_charges(row);
    match row.operation {
        Operation::Start => journal_only && row.sequence == 1,
        Operation::Resume => journal_only && row.next_step > 1,
        Operation::Stage => no_payload && valid_stage(run, row),
        Operation::Capture => journal_only,
        Operation::Export => {
            row.cost.reserved_write_bytes > base_reservation
                && no_staging_charges(row)
                && row.next_step > 1
        }
        Operation::Step | Operation::Evaluate | Operation::Native => false,
    }
}

fn valid_stage(run: &RunManifest, row: &AttemptRecord) -> bool {
    let (read, retained) = (row.cost.input_read_bytes, row.cost.staged_bytes);
    [Partition::Train, Partition::Development].into_iter().any(|partition| {
        let (full_read, full_retained) = run
            .shards
            .iter()
            .filter(|shard| shard.partition == partition)
            .fold((0u64, 0u64), |(read, retained), shard| {
                (
                    read.saturating_add(shard.bytes as u64),
                    retained.saturating_add((shard.range.end - shard.range.start) as u64),
                )
            });
        if row.reason.is_none() {
            (read, retained) == (full_read, full_retained)
        } else {
            // A size refusal may have consumed one byte in the EOF probe.
            read <= full_read.saturating_add(1) && retained <= full_retained && retained <= read
        }
    })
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
    Some(StreamingWork {
        fixed_macs: first.forward_macs().checked_sub(first.attention_macs)?,
        per_key_macs: first.attention_macs,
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
    use super::{SequenceLayout, streaming_work};
    use crate::{manifest::ArmId, tests::fixtures::fixture};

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
