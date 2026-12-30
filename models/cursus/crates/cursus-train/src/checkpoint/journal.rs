use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    accounting::{Cost, JOURNAL_LIMIT, JOURNAL_TRAILER_BYTES, Work},
    admission::Plan,
    manifest::{ArmId, is_digest, sha256},
    state::{AttemptRecord, Operation, StopReason},
};

use super::{
    VerifiedFrame, atomic,
    draft_history::{DraftHistory, check_attempt},
    verify_frame,
};

const SETTLEMENT_BYTES: usize = 9;
const LEGACY_VERSION: u32 = 3;
const CPU_FIT_VERSION: u32 = 4;
const ROW_ALLOWANCE: usize = 2_048;
const SAMPLE_ALLOWANCE: usize = 128;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Intent {
    sequence: u64,
    operation: Operation,
    reserved_write_bytes: u64,
    unresolved: Option<Unresolved>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Unresolved {
    reason: StopReason,
    observed_cost_floor: Cost,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Prepared {
    attempt: AttemptRecord,
    frame: String,
}

/// Final wall sample, taken after the receipt body has been flushed.
#[derive(Clone, Copy, Default)]
pub(crate) struct Settlement {
    pub wall_ms: u64,
    pub late: bool,
}

impl Settlement {
    fn encode(self) -> [u8; SETTLEMENT_BYTES] {
        let mut bytes = [0; SETTLEMENT_BYTES];
        bytes[..8].copy_from_slice(&self.wall_ms.to_le_bytes());
        bytes[8] = u8::from(self.late);
        bytes
    }

    fn decode(bytes: [u8; SETTLEMENT_BYTES]) -> Result<Self> {
        let wall_ms = u64::from_le_bytes(*bytes.first_chunk::<8>().unwrap());
        let late = match bytes[8] {
            0 => false,
            1 => true,
            _ => return Err(Error::Journal("invalid settlement deadline marker")),
        };
        Ok(Self { wall_ms, late })
    }

    pub fn apply(self, attempt: &mut AttemptRecord) {
        attempt.cost.wall_ms = attempt.cost.wall_ms.max(self.wall_ms);
        if self.late && attempt.reason.is_none() {
            if attempt.commits_step() {
                attempt.reason = Some(StopReason::Wall);
            } else {
                attempt.roll_back(StopReason::Wall);
            }
        }
    }
}

/// Bounded, checksummed operation history under the checkpoint's exclusive lock.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Journal {
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "cpu_lineage")]
    cpu_lineage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "cpu_transition")]
    cpu_settlement: Option<CpuTransition>,
    run: String,
    arm: ArmId,
    shape: [usize; 2],
    frame: Option<String>,
    history: Vec<AttemptRecord>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    draft_training: std::collections::BTreeMap<u64, crate::arms::DraftTrainingWork>,
    intent: Option<Intent>,
    prepared: Option<Prepared>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CpuTransition {
    invocation: String,
    operation: Operation,
    sequence: u64,
}

/// Frames supplied by a live model must still have the expected exact identity.
pub(crate) enum ExpectedFrame<'a> {
    Any,
    Exact(Option<&'a str>),
}

pub(crate) struct LockedJournal {
    lock: File,
    selection_sha256: Option<String>,
    pub journal: Journal,
    pub frame: Option<VerifiedFrame>,
    pub opened: Instant,
}

/// Commitment to the complete validated journal after normalizing the settlement footer.
#[derive(Serialize)]
pub(crate) struct SettledHistory<'a> {
    pub(crate) frame_sha256: Option<&'a str>,
    pub(crate) rows: u64,
    cpu_settlement: Option<&'a CpuTransition>,
    history_sha256: String,
    settled: Cost,
    step: u64,
}

impl LockedJournal {
    /// Worst-case compact JSON history plus one prepared attempt and its intent. The cap covers
    /// the footer too. Keep the framing allowances next to the actual journal representation.
    pub(crate) fn planned_bytes(rows: u64, samples: u64, transient_samples: u64) -> Result<u64> {
        Self::check_planned_size(Self::planned_bytes_required(rows, samples, transient_samples)?)
    }

    pub(crate) fn planned_bytes_required(
        rows: u64,
        samples: u64,
        transient_samples: u64,
    ) -> Result<u64> {
        // The current version stores only bounded numeric fields and fixed strings. A base row
        // allows wider counters, both costs, the native receipt, and its history separator.
        // The header and transient intent include digests, shape, operation and charge floor.
        const HEADER_AND_INTENT: u64 = 1_024;
        rows.checked_add(1)
            .and_then(|rows| rows.checked_mul(ROW_ALLOWANCE as u64))
            .and_then(|rows| {
                samples
                    .checked_add(transient_samples)
                    .and_then(|samples| samples.checked_mul(SAMPLE_ALLOWANCE as u64))
                    .and_then(|samples| rows.checked_add(samples))
            })
            .and_then(|bytes| bytes.checked_add(HEADER_AND_INTENT + JOURNAL_TRAILER_BYTES as u64))
            .ok_or(Error::Admission("unbounded journal schedule"))
    }

    pub(crate) fn check_planned_size(required: u64) -> Result<u64> {
        if required > JOURNAL_LIMIT {
            return Err(Error::Admission("schedule cannot fit in the bounded journal"));
        }
        Ok(required)
    }

    pub fn open(
        path: &Path,
        plan: &Plan,
        arm: ArmId,
        shape: [usize; 2],
        expected: ExpectedFrame<'_>,
    ) -> Result<Self> {
        Self::open_profile(path, plan, arm, shape, expected, None)
    }

    pub(crate) fn open_profile(
        path: &Path,
        plan: &Plan,
        arm: ArmId,
        shape: [usize; 2],
        expected: ExpectedFrame<'_>,
        cpu_lineage: Option<&str>,
    ) -> Result<Self> {
        let opened = Instant::now();
        let lock = atomic::lock(path)?;
        let frame = verify_frame(path, plan, arm, shape)?;
        let actual = frame.as_ref().map(|frame| frame.digest.as_str());
        if let ExpectedFrame::Exact(expected) = expected
            && actual != expected
        {
            return Err(Error::Admission("checkpoint identity changed before publication"));
        }
        let journal = Journal::recover(
            path,
            plan,
            arm,
            shape,
            frame.as_ref(),
            lock.metadata()?.len() != 0,
            cpu_lineage,
        )?;
        let selection_sha256 = plan.selected.as_ref().map(|selection| selection.digest.clone());
        Ok(Self { lock, selection_sha256, journal, frame, opened })
    }

    #[cfg(test)]
    pub(crate) fn rewrite_for_test(&self, path: &Path) -> Result<()> {
        self.journal.save(path)
    }

    pub fn begin(
        &mut self,
        path: &Path,
        operation: Operation,
        reserved_write_bytes: u64,
        max_samples: usize,
    ) -> Result<AttemptRecord> {
        self.journal.reserve_row(max_samples)?;
        let next_step = self.frame.as_ref().map_or(1, |frame| frame.state.step + 1);
        let sequence = self.journal.history.len() as u64 + 1;
        self.journal.intent =
            Some(Intent { sequence, operation, reserved_write_bytes, unresolved: None });
        if self.lock.metadata()?.len() == 0 {
            self.lock.seek(SeekFrom::Start(0))?;
            self.lock.write_all(b"cursus operation history\n")?;
            self.lock.sync_all()?;
        }
        self.journal.save(path)?;
        let mut attempt = AttemptRecord::new(sequence, next_step, operation);
        attempt.selection_sha256 = self.selection_sha256.clone();
        attempt.cost.reserved_write_bytes = reserved_write_bytes;
        attempt.cost.write_debit_bytes = reserved_write_bytes;
        Ok(attempt)
    }
}

impl Journal {
    fn recover(
        path: &Path,
        plan: &Plan,
        arm: ArmId,
        shape: [usize; 2],
        actual: Option<&VerifiedFrame>,
        initialized: bool,
        cpu_lineage: Option<&str>,
    ) -> Result<Self> {
        let journal = Self::load(path, plan, arm, shape, initialized, cpu_lineage)?;
        let actual_digest = actual.map(|frame| frame.digest.as_str());
        if let Some(prepared) = &journal.prepared {
            if actual_digest != Some(prepared.frame.as_str())
                && actual_digest != journal.frame.as_deref()
            {
                return Err(Error::Journal(
                    "interrupted publication matches neither recorded frame",
                ));
            }
            return Err(Error::Journal("prepared frame publication lacks a durable settlement"));
        }
        if journal.intent.is_some() {
            return Err(Error::Journal(
                "an interrupted operation requires an external terminal cost receipt",
            ));
        }
        if journal.frame.as_deref() != actual_digest {
            return Err(Error::Journal("checkpoint is substituted or its journal is missing"));
        }
        let selected = plan.selected.as_ref().map(|selected| selected.digest.as_str());
        journal.check_history(actual, plan.run().budget(arm).wall_ms, selected, plan)?;
        Ok(journal)
    }

    fn check_history(
        &self,
        actual: Option<&VerifiedFrame>,
        wall_limit_ms: u64,
        selected: Option<&str>,
        plan: &Plan,
    ) -> Result<()> {
        if self
            .draft_training
            .keys()
            .any(|&sequence| sequence == 0 || sequence > self.history.len() as u64)
        {
            return Err(Error::Journal("draft training record has no settled attempt"));
        }
        let mut draft = DraftHistory::new(plan, self.shape)?;
        if draft.is_some() && LockedJournal::planned_bytes(self.history.len() as u64, 0, 0).is_err()
        {
            return Err(Error::Journal("draft history exceeds the planned row bound"));
        }
        let mut step = 0;
        let mut work = Work::default();
        let mut cost = Cost::default();
        let mut committed_cost = Cost::default();
        for (index, attempt) in self.history.iter().enumerate() {
            let committed = attempt.commits_step();
            let settled_cost = cost.total(attempt.cost);
            let late = settled_cost.wall_ms > wall_limit_ms;
            if attempt.sequence != index as u64 + 1
                || attempt.next_step != step + 1
                || attempt.selection_sha256.as_deref() != selected
                || (selected.is_none() && attempt.selected_work.is_some())
                || (selected.is_some() && committed && attempt.selected_work.is_none())
                || !check_attempt(
                    draft.as_mut(),
                    attempt,
                    self.draft_training.get(&attempt.sequence).copied(),
                    cost,
                )
                || attempt.cost.work_macs < attempt.work.macs()
                || attempt.cost.write_debit_bytes
                    < attempt.cost.ssd_write_bytes.max(attempt.cost.reserved_write_bytes)
                || !valid_optimizer_outcome(attempt, late)
                || !valid_operation_evidence(attempt)
            {
                return Err(Error::Journal("attempt sequence, counters or outcome differ"));
            }
            if let Some(anchor) = attempt.frame_cost {
                if !anchor.covered_by(attempt.cost) {
                    return Err(Error::Journal(
                        "frame charge anchor exceeds settled operation cost",
                    ));
                }
                step += 1;
                work.add(attempt.work);
                committed_cost = cost.total(anchor);
            }
            cost = settled_cost;
        }
        if let Some(frame) = actual {
            if frame.state.step != step
                || frame.state.cost != committed_cost
                || frame.state.work != work
                || draft.as_ref().is_some_and(|draft| !draft.matches_frame(frame))
            {
                return Err(Error::Journal(
                    "history does not reconcile with the committed optimizer boundary",
                ));
            }
        } else if step != 0 {
            return Err(Error::Journal("attempt history lacks the committed optimizer boundary"));
        }
        Ok(())
    }

    fn load(
        path: &Path,
        plan: &Plan,
        arm: ArmId,
        shape: [usize; 2],
        initialized: bool,
        cpu_lineage: Option<&str>,
    ) -> Result<Self> {
        let file = match File::open(atomic::sidecar(path, ".attempts.json")) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && !initialized => {
                return Ok(Self {
                    version: version(cpu_lineage),
                    cpu_lineage: cpu_lineage.map(str::to_owned),
                    cpu_settlement: None,
                    run: plan.journal_digest().into(),
                    arm,
                    shape,
                    frame: None,
                    history: Vec::new(),
                    draft_training: std::collections::BTreeMap::new(),
                    intent: None,
                    prepared: None,
                });
            }
            Err(_) => return Err(Error::Journal("required attempt history could not be opened")),
        };
        let mut bytes = Vec::new();
        file.take(JOURNAL_LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| Error::Journal("attempt history could not be read"))?;
        if !initialized
            || bytes.len() as u64 > JOURNAL_LIMIT
            || bytes.len() <= JOURNAL_TRAILER_BYTES
        {
            return Err(Error::Journal("attempt history storage marker or extent differs"));
        }
        let (authenticated, checksum) = bytes.split_at(bytes.len() - 32);
        if &Sha256::digest(authenticated)[..] != checksum {
            return Err(Error::Journal("attempt history checksum differs"));
        }
        let (body, footer) = authenticated.split_at(authenticated.len() - SETTLEMENT_BYTES);
        let mut journal: Self =
            serde_json::from_slice(body).map_err(|_| Error::Journal("damaged attempt history"))?;
        let settlement = Settlement::decode(
            footer.try_into().map_err(|_| Error::Journal("invalid settlement footer"))?,
        )?;
        if settlement.late || settlement.wall_ms != 0 {
            if journal.intent.is_some() || journal.prepared.is_some() {
                return Err(Error::Journal("unsettled intent carries a final receipt"));
            }
            settlement.apply(
                journal.history.last_mut().ok_or(Error::Journal("settlement has no attempt"))?,
            );
        }
        if journal.version != version(cpu_lineage)
            || journal.cpu_lineage.as_deref() != cpu_lineage
            || !journal.valid_cpu_settlement()
            || journal.run != plan.journal_digest()
            || journal.arm != arm
            || journal.shape != shape
            || journal.frame.as_ref().is_some_and(|sha| !is_digest(sha))
            || journal.prepared.as_ref().is_some_and(|prepared| {
                !is_digest(&prepared.frame)
                    || !prepared.attempt.commits_step()
                    || prepared.attempt.reason.is_some()
                    || journal.intent.as_ref().is_none_or(|intent| {
                        intent.unresolved.is_some()
                            || intent.sequence != prepared.attempt.sequence
                            || intent.operation != Operation::Step
                            || intent.reserved_write_bytes
                                != prepared.attempt.cost.reserved_write_bytes
                    })
            })
        {
            return Err(Error::Journal("attempt history identity or preparation differs"));
        }
        Ok(journal)
    }

    fn valid_cpu_settlement(&self) -> bool {
        match (self.cpu_only(), &self.cpu_settlement, self.history.last()) {
            (false, None, _) | (true, None, None) => true,
            (true, Some(transition), Some(last)) => {
                is_digest(&transition.invocation)
                    && transition.sequence == last.sequence
                    && transition.operation == last.operation
            }
            _ => false,
        }
    }

    pub(crate) fn bind_cpu_settlement(&mut self, invocation: &str, attempt: &AttemptRecord) {
        self.cpu_settlement = Some(CpuTransition {
            invocation: invocation.into(),
            operation: attempt.operation,
            sequence: attempt.sequence,
        });
    }

    pub(crate) fn cpu_only(&self) -> bool {
        self.cpu_lineage.is_some()
    }

    pub(crate) fn settled_history(&self) -> Result<SettledHistory<'_>> {
        if !self.cpu_only()
            || !self.valid_cpu_settlement()
            || self.intent.is_some()
            || self.prepared.is_some()
        {
            return Err(Error::Journal("CPU FIT history is absent or unresolved"));
        }
        let step = self.history.last().map_or(0, |last| {
            if last.commits_step() { last.next_step } else { last.next_step - 1 }
        });
        Ok(SettledHistory {
            frame_sha256: self.frame.as_deref(),
            rows: self.history.len() as u64,
            cpu_settlement: self.cpu_settlement.as_ref(),
            history_sha256: sha256(&encode(self)?),
            settled: self.cost(),
            step,
        })
    }

    pub fn history(&self) -> &[AttemptRecord] {
        &self.history
    }

    pub fn cost(&self) -> Cost {
        self.history.iter().fold(Cost::default(), |sum, attempt| sum.total(attempt.cost))
    }

    pub fn draft_training(
        &self,
    ) -> &std::collections::BTreeMap<u64, crate::arms::DraftTrainingWork> {
        &self.draft_training
    }

    pub fn record_draft(
        &mut self,
        sequence: u64,
        work: Option<crate::arms::DraftTrainingWork>,
    ) -> Result<()> {
        if let Some(prior) = self.draft_training.get(&sequence) {
            if Some(prior) != work.as_ref() {
                return Err(Error::Journal("draft training work changed after preparation"));
            }
        } else if let Some(work) = work {
            self.draft_training.insert(sequence, work);
        }
        Ok(())
    }

    pub fn finish_settled(
        &mut self,
        path: &Path,
        attempt: AttemptRecord,
        frame: Option<&str>,
        sample: impl FnOnce() -> Settlement,
    ) -> Result<Settlement> {
        if attempt.commits_step() != frame.is_some() {
            return Err(Error::Journal("settlement frame and optimizer attempt differ"));
        }
        if let Some(frame) = frame {
            let prepared =
                self.prepared.as_ref().ok_or(Error::Journal("frame was not prepared"))?;
            if prepared.frame != frame
                || prepared.attempt.frame_cost != attempt.frame_cost
                || attempt.reason.is_some()
            {
                return Err(Error::Journal("settlement differs from the prepared frame"));
            }
            self.frame = Some(frame.into());
        }
        self.prepared = None;
        self.intent = None;
        let index = self.history.len();
        self.history.push(attempt);
        let settlement = self.save_with(path, Some(sample))?;
        // Later saves serialize the settled row in the body and replace the footer.
        settlement.apply(&mut self.history[index]);
        Ok(settlement)
    }

    pub fn mark_unresolved(&mut self, path: &Path, attempt: &AttemptRecord) -> Result<()> {
        let intent = self.intent.as_mut().ok_or(Error::Journal("no open operation"))?;
        intent.unresolved = Some(Unresolved {
            reason: attempt.reason.unwrap_or(StopReason::Resource),
            observed_cost_floor: attempt.cost,
        });
        self.save(path)
    }

    pub fn prepare(&mut self, path: &Path, attempt: AttemptRecord, frame: &str) -> Result<()> {
        self.prepared = Some(Prepared { attempt, frame: frame.into() });
        self.save(path)
    }

    fn reserve_row(&self, max_samples: usize) -> Result<()> {
        let extension = max_samples
            .checked_mul(SAMPLE_ALLOWANCE)
            .and_then(|bytes| bytes.checked_add(ROW_ALLOWANCE))
            .ok_or(Error::Journal("unbounded attempt sample inventory"))?;
        let body = encode(self)?;
        if body.len().saturating_add(extension).saturating_add(JOURNAL_TRAILER_BYTES)
            > JOURNAL_LIMIT as usize
        {
            return Err(Error::Journal("attempt inventory cannot fit in the bounded journal"));
        }
        Ok(())
    }

    fn save(&self, path: &Path) -> Result<()> {
        self.save_with(path, None::<fn() -> Settlement>).map(|_| ())
    }

    fn save_with(
        &self,
        path: &Path,
        sample: Option<impl FnOnce() -> Settlement>,
    ) -> Result<Settlement> {
        let bytes = encode(self)?;
        let write = || -> std::io::Result<(atomic::Durability, Settlement)> {
            let target = atomic::sidecar(path, ".attempts.json");
            let mut temp = atomic::temp(&target)?;
            temp.write_all(&bytes)?;
            let settlement = if let Some(sample) = sample {
                temp.as_file().sync_data()?;
                sample()
            } else {
                Settlement::default()
            };
            let footer = settlement.encode();
            let mut checksum = Sha256::new();
            checksum.update(&bytes);
            checksum.update(footer);
            temp.write_all(&footer)?;
            temp.write_all(&checksum.finalize())?;
            temp.as_file().sync_all()?;
            Ok((atomic::publish(temp, &target)?, settlement))
        };
        match write() {
            Ok((atomic::Durability::Synced, settlement)) => Ok(settlement),
            _ => Err(Error::Journal("attempt history could not be durably published")),
        }
    }
}

fn valid_optimizer_outcome(attempt: &AttemptRecord, late: bool) -> bool {
    let committed = attempt.commits_step();
    let valid_step_outcome = match (attempt.operation, attempt.reason) {
        (Operation::Step, None) => committed && !late,
        (Operation::Step, Some(StopReason::Wall)) => !committed || late,
        _ => !committed,
    };
    let valid_work = if committed {
        attempt.work.skipped_steps == 0
    } else {
        attempt.work.changed_values == 0 && attempt.work.optimizer_states == 0
    };
    valid_step_outcome
        && valid_work
        && attempt.frame_cost.is_some() == committed
        && attempt.work.optimizer_steps == u128::from(committed)
}

fn valid_operation_evidence(attempt: &AttemptRecord) -> bool {
    let successful = attempt.reason.is_none();
    let valid_native = match &attempt.native {
        Some(receipt) => attempt.operation == Operation::Native && successful && receipt.valid(),
        None => attempt.operation != Operation::Native || !successful,
    };
    let valid_evaluation = match attempt.evaluation_tokens {
        Some(tokens) => {
            attempt.operation == Operation::Evaluate
                && successful
                && attempt.samples.len() == 1
                && tokens != 0
        }
        None => attempt.operation != Operation::Evaluate || !successful,
    };
    valid_native && valid_evaluation
}

fn cpu_lineage<'de, D: Deserializer<'de>>(
    decoder: D,
) -> std::result::Result<Option<String>, D::Error> {
    String::deserialize(decoder).map(Some)
}

fn cpu_transition<'de, D: Deserializer<'de>>(
    decoder: D,
) -> std::result::Result<Option<CpuTransition>, D::Error> {
    CpuTransition::deserialize(decoder).map(Some)
}

fn version(cpu_lineage: Option<&str>) -> u32 {
    if cpu_lineage.is_some() { CPU_FIT_VERSION } else { LEGACY_VERSION }
}

fn encode(journal: &Journal) -> Result<Vec<u8>> {
    let mut writer = super::BoundedBytes::new(JOURNAL_LIMIT as usize - JOURNAL_TRAILER_BYTES);
    serde_json::to_writer(&mut writer, journal)
        .map_err(|_| Error::Journal("attempt history exceeds its encoding bound"))?;
    Ok(writer.into_vec())
}

#[cfg(test)]
impl Journal {
    pub(crate) fn edit_draft_for_test(
        &mut self,
        sequence: u64,
        edit: impl FnOnce(&mut crate::arms::DraftTrainingWork),
    ) {
        edit(self.draft_training.get_mut(&sequence).unwrap());
    }

    pub(crate) fn edit_attempt_for_test(
        &mut self,
        sequence: u64,
        edit: impl FnOnce(&mut AttemptRecord),
    ) {
        let row = self.history.iter_mut().find(|row| row.sequence == sequence).unwrap();
        edit(row);
    }

    pub(crate) fn remove_draft_for_test(&mut self, sequence: u64) {
        assert!(self.draft_training.remove(&sequence).is_some());
    }

    pub(crate) fn save_for_test(&self, path: &Path, frame: Option<String>) -> Result<()> {
        let mut copy = self.clone();
        if let Some(frame) = frame {
            copy.frame = Some(frame);
        }
        copy.save(path)
    }
}

#[cfg(test)]
mod tests {
    use super::{JOURNAL_LIMIT, ROW_ALLOWANCE, SAMPLE_ALLOWANCE};
    use crate::accounting::{Cost, Work};
    use crate::admission::SELECTED_RECEIPT_METADATA_UNITS;
    use crate::arms::{DraftTrainingWork, MAX_STRATUM_BYTES, SelectedWork};
    use crate::checkpoint::{ExpectedFrame, LockedJournal};
    use crate::manifest::ArmId;
    use crate::state::{
        AttemptRecord, NativeOrigin, NativeReceipt, Operation, SampleUse, StopReason,
    };
    use crate::tests::fixtures::fixture;

    fn widest_attempt() -> AttemptRecord {
        let mut row = AttemptRecord::new(u64::MAX, u64::MAX, Operation::Evaluate);
        row.reason = Some(StopReason::NonFiniteGradient);
        row.cost = Cost {
            wall_ms: u64::MAX,
            allocation_ms: u64::MAX,
            work_macs: u128::MAX,
            spend_microusd: u64::MAX,
            ssd_write_bytes: u64::MAX,
            reserved_write_bytes: u64::MAX,
            write_debit_bytes: u64::MAX,
            input_read_bytes: u64::MAX,
            staged_bytes: u64::MAX,
        };
        row.frame_cost = Some(row.cost);
        row.work = Work {
            target_tokens: u128::MAX,
            padded_positions: u128::MAX,
            applied_blocks: u128::MAX,
            legal_attention_pairs: u128::MAX,
            executed_attention_slots: u128::MAX,
            projection_macs: u128::MAX,
            forward_macs: u128::MAX,
            backward_macs: u128::MAX,
            replay_macs: u128::MAX,
            changed_values: u128::MAX,
            optimizer_states: u128::MAX,
            optimizer_steps: u128::MAX,
            skipped_steps: u128::MAX,
            auxiliary_targets: u128::MAX,
            auxiliary_loss_bits: u64::MAX,
        };
        row.prefill_tokens = Some(usize::MAX);
        row.evaluation_tokens = Some(usize::MAX);
        row.native = Some(NativeReceipt::Replayed {
            origin: NativeOrigin::Initialized,
            input_bytes: usize::MAX,
            input_tokens: usize::MAX,
            prefill_tokens: usize::MAX,
            answer_tokens: usize::MAX,
        });
        row
    }

    #[test]
    fn scheduled_row_allowance_covers_widest_journal_fields() {
        let widest = serde_json::to_vec(&widest_attempt()).unwrap().len();
        let sample = SampleUse { index: usize::MAX, draw: u64::MAX, tokens: usize::MAX };
        // Simultaneously setting all optional outcomes is not a valid row. It overbounds the
        // recognized v3 encodings and includes one separator for the row and each sample.
        assert!(widest < ROW_ALLOWANCE, "widest row uses {widest} bytes");
        assert!(serde_json::to_vec(&sample).unwrap().len() < SAMPLE_ALLOWANCE);
    }

    #[test]
    fn scheduled_draft_allowance_covers_widest_escaped_receipt() {
        #[derive(serde::Serialize)]
        struct DraftEntries {
            draft_training: std::collections::BTreeMap<u64, DraftTrainingWork>,
        }
        let mut row = widest_attempt();
        row.selection_sha256 = Some("f".repeat(64));
        let stratum = "\0".repeat(MAX_STRATUM_BYTES);
        assert_eq!(serde_json::to_vec(&stratum).unwrap().len(), MAX_STRATUM_BYTES * 6 + 2);
        row.selected_work = Some(SelectedWork::new(stratum));
        let measured = DraftTrainingWork {
            state_width: usize::MAX,
            horizon: usize::MAX,
            target_replay_macs: u128::MAX,
            head_starts: usize::MAX,
            head_scores: usize::MAX,
            head_transitions: usize::MAX,
            head_forward_macs: u128::MAX,
            head_backward_bound: u128::MAX,
            prepared_update: true,
        };
        let side = DraftEntries { draft_training: [(u64::MAX, measured)].into() };
        let widest =
            serde_json::to_vec(&row).unwrap().len() + serde_json::to_vec(&side).unwrap().len();
        // Counting the field name and both map braces for every row also covers separators.
        let reserved = ROW_ALLOWANCE + SELECTED_RECEIPT_METADATA_UNITS * SAMPLE_ALLOWANCE;
        assert!(widest < reserved, "widest selected draft row uses {widest} bytes");
    }

    #[test]
    fn journal_bounds_the_next_sample_inventory_before_creating_an_intent() {
        let plan = fixture().plan().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state");
        let journal_path = dir.path().join("state.attempts.json");
        let mut locked = LockedJournal::open(
            &path,
            &plan,
            ArmId::FixedSharedMiddle,
            [2, 8],
            ExpectedFrame::Exact(None),
        )
        .unwrap();
        let limit = JOURNAL_LIMIT as usize / SAMPLE_ALLOWANCE;
        assert!(locked.begin(&path, Operation::Step, 100, limit).is_err());
        assert!(!journal_path.exists());
        // Keep a verified near-limit journal containing a resolved failed record, then
        // test that the next bounded inventory is refused without replacing that record.
        let mut row = locked.begin(&path, Operation::Step, 100, 0).unwrap();
        row.roll_back(StopReason::Cancelled);
        row.samples =
            vec![SampleUse { index: usize::MAX, draw: u64::MAX, tokens: usize::MAX }; 9_000];
        locked.journal.finish_settled(&path, row, None, super::Settlement::default).unwrap();
        let previous = std::fs::read(&journal_path).unwrap();
        assert!(locked.begin(&path, Operation::Step, 100, 3_000).is_err());
        assert_eq!(std::fs::read(&journal_path).unwrap(), previous);
    }
}
