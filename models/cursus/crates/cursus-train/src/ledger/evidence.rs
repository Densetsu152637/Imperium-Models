use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    arms::SelectedInputs,
    checkpoint::{ExpectedFrame, LockedJournal},
    device::VerifiedFit,
    manifest::{ArmId, is_digest, sha256},
    state::{AttemptRecord, NativeReceipt, Operation, StopReason},
};

use super::{
    Attempt, BatchRecord, Cell, Cost, Denominators, Outcome, ResourceRecord, Work, reconcile,
};

/// Complete durable history resolved against the committed frame under its publication lock.
pub struct AttemptLog {
    plan_sha256: String,
    arm: ArmId,
    records: Vec<AttemptRecord>,
    draft_training: std::collections::BTreeMap<u64, crate::arms::DraftTrainingWork>,
    frame_sha256: Option<String>,
    digest: String,
}

impl AttemptLog {
    /// Reads the trainer's bounded journal using fresh approval. A substituted frame or missing
    /// durable intent is rejected. This operation does not open a device.
    pub fn read(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        capacity: [usize; 2],
        path: &Path,
    ) -> Result<Self> {
        Self::read_for(plan, authority, arm, capacity, path, Purpose::Train)
    }

    /// Reads known, durable CPU native replay receipts under development evaluation authority.
    pub fn read_native(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        path: &Path,
    ) -> Result<NativeReport> {
        Self::read_for(
            plan,
            authority,
            arm,
            [1, plan.run().max_eval_positions],
            path,
            Purpose::Evaluate,
        )
        .map(|log| NativeReport { log })
    }

    fn read_for(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        capacity: [usize; 2],
        path: &Path,
        purpose: Purpose,
    ) -> Result<Self> {
        plan.authorize(authority, purpose)?;
        let locked = LockedJournal::open(path, plan, arm, capacity, ExpectedFrame::Any)?;
        plan.authorize(authority, purpose)?;
        let records = locked.journal.history().to_vec();
        let native = purpose == Purpose::Evaluate;
        if records.is_empty()
            || records.iter().any(|row| (row.operation == Operation::Native) != native)
        {
            return Err(Error::Journal("no matching durable operation evidence"));
        }
        let draft_training = locked.journal.draft_training().clone();
        let digest = if draft_training.is_empty() {
            sha256(&serde_json::to_vec(&(plan.digest(), arm, capacity, &records))?)
        } else {
            sha256(&serde_json::to_vec(&(plan.digest(), arm, capacity, &records, &draft_training))?)
        };
        let frame_sha256 = locked.frame.as_ref().map(|frame| frame.digest.clone());
        Ok(Self {
            plan_sha256: plan.digest().into(),
            arm,
            records,
            draft_training,
            frame_sha256,
            digest,
        })
    }

    /// A separately captured receipt pin used to reconcile the complete assigned cell.
    pub fn fingerprint(&self) -> &str {
        &self.digest
    }

    /// Physical operations in durable order, including evaluation and failed attempts.
    pub fn records(&self) -> &[AttemptRecord] {
        &self.records
    }
}

/// Durable evidence for one independently selected CPU arm and its resolved frame.
pub struct SelectedAttemptLog {
    selection_sha256: String,
    log: AttemptLog,
}

impl SelectedAttemptLog {
    /// Validates selected identities and current input grants before and after reading
    /// the bound journal. Opens no token object and allocates no model.
    pub fn read(
        plan: &Plan,
        selection: SelectedInputs<'_>,
        authority: &dyn AuthorityProvider,
        fit: &VerifiedFit,
        path: &Path,
    ) -> Result<Self> {
        fit.check_selected_inputs(plan, &selection)?;
        let plan = plan.with_selection(selection)?;
        let selected = plan.selected.as_ref().ok_or(Error::Invalid("no arm selected"))?;
        fit.check_selected_evidence(&plan, authority)?;
        let log = AttemptLog::read(
            &plan,
            authority,
            selected.binding.dense_arm,
            crate::trainer::cpu_capacity(&plan),
            path,
        )?;
        fit.check_selected_evidence(&plan, authority)?;
        Ok(Self { selection_sha256: selected.digest.clone(), log })
    }

    /// The selected manifest, source layout and work recipe bound to all rows.
    pub fn selection_sha256(&self) -> &str {
        &self.selection_sha256
    }

    /// Exact committed frame identity at the resolved read boundary, if a Step committed.
    pub fn frame_sha256(&self) -> Option<&str> {
        self.log.frame_sha256.as_deref()
    }

    /// Fingerprint of the complete settled evidence.
    pub fn fingerprint(&self) -> &str {
        self.log.fingerprint()
    }

    /// Physical operations in durable order, including publication and settlement failures.
    pub fn records(&self) -> &[AttemptRecord] {
        self.log.records()
    }
}

impl SelectedAttemptLog {
    /// Additional verified draft work for a settled attempt.
    pub fn draft_training(&self, sequence: u64) -> Option<&crate::arms::DraftTrainingWork> {
        self.log.draft_training.get(&sequence)
    }
}

/// Durable native replay evidence, including refused and unavailable invocations.
pub struct NativeReport {
    log: AttemptLog,
}

impl NativeReport {
    /// Fingerprint of the complete native history.
    pub fn fingerprint(&self) -> &str {
        self.log.fingerprint()
    }

    /// All metered native operations, in chronological order.
    pub fn records(&self) -> &[AttemptRecord] {
        self.log.records()
    }

    /// Settled native results, including unavailable controls.
    pub fn receipts(&self) -> impl Iterator<Item = &NativeReceipt> {
        self.records().iter().filter_map(|row| row.native.as_ref())
    }
}

/// A byte span independently traced back from one target position to the literal source.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CreditSpan {
    pub shard_sha256: String,
    pub target_position: usize,
    pub source_id: String,
    pub source_extent: usize,
    pub start: usize,
    pub end: usize,
    pub literal: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CreditDocument {
    version: u32,
    plan_sha256: String,
    tokenizer_sha256: String,
    spans: Vec<CreditSpan>,
}

/// Validated N-3b-style independent source-byte attribution. Producer and tokenizer identities
/// must be fixed before either measured or unmeasured work receives byte credit.
pub struct CreditMap {
    plan_sha256: String,
    spans: Vec<CreditSpan>,
}

impl CreditMap {
    /// Checks the exact independent approval and range ownership, then holds immutable credit spans.
    pub fn parse(plan: &Plan, bytes: &[u8], expected_sha256: &str) -> Result<Self> {
        if sha256(bytes) != expected_sha256 {
            return Err(Error::Admission("credit map pin differs"));
        }
        let doc: CreditDocument = serde_json::from_slice(bytes)?;
        if doc.version != 1
            || doc.plan_sha256 != plan.digest()
            || doc.tokenizer_sha256 != plan.input().tokenizer.sha256
        {
            return Err(Error::Admission("credit map input or tokenizer differs"));
        }
        let mut slots = BTreeSet::new();
        for span in &doc.spans {
            let shard = plan
                .input()
                .token_shards
                .iter()
                .find(|shard| shard.sha256 == span.shard_sha256)
                .ok_or(Error::Invalid("credit references an unknown shard"))?;
            let tokens = (shard.range.end - shard.range.start) / 4;
            let owns_source = plan.input().record_shards.iter().any(|record| {
                shard.records.contains(&record.sha256)
                    && record.source_ids.contains(&span.source_id)
            });
            if !slots.insert((&span.shard_sha256, span.target_position))
                || !owns_source
                || span.target_position == 0
                || span.target_position >= tokens
                || span.start > span.end
                || span.end > span.source_extent
                || (span.literal && span.start == span.end)
                || (!span.literal && span.start != span.end)
            {
                return Err(Error::Invalid("credit source, range or target differs"));
            }
        }
        Ok(Self { plan_sha256: doc.plan_sha256, spans: doc.spans })
    }

    fn count(&self, plan: &Plan, samples: &BTreeSet<usize>) -> Result<u64> {
        let mut by_source: BTreeMap<&str, Vec<Range<usize>>> = BTreeMap::new();
        for span in &self.spans {
            let included = samples
                .iter()
                .any(|&index| plan.input().token_shards[index].sha256 == span.shard_sha256);
            if span.literal && included {
                by_source.entry(&span.source_id).or_default().push(span.start..span.end);
            }
        }
        let mut total = 0u64;
        for ranges in by_source.values_mut() {
            ranges.sort_unstable_by_key(|range| (range.start, range.end));
            let mut end = 0;
            for range in ranges {
                let new = range.end.saturating_sub(range.start.max(end)) as u64;
                total =
                    total.checked_add(new).ok_or(Error::Invalid("source byte totals overflow"))?;
                end = end.max(range.end);
            }
        }
        Ok(total)
    }
}

/// Resource measurements held apart from the submitted attempts and bound to their full digest.
pub struct MeasurementEvidence {
    attempt_sha256: String,
    measurements: super::Measurements,
    extra_cost: Cost,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasurementDocument {
    version: u32,
    attempt_sha256: String,
    measurements: super::Measurements,
    work_macs: u128,
}

impl MeasurementEvidence {
    /// Reconciles physical records against the complete set of billed attempts.
    pub fn parse(log: &AttemptLog, receipt: &[u8], expected_sha256: &str) -> Result<Self> {
        if sha256(receipt) != expected_sha256 {
            return Err(Error::Admission("measurement receipt pin differs"));
        }
        let document: MeasurementDocument = serde_json::from_slice(receipt)?;
        let cost = log.records.iter().fold(Cost::default(), |sum, attempt| sum.total(attempt.cost));
        let measurements = document.measurements;
        if document.version != 1
            || document.attempt_sha256 != log.digest
            || measurements.billed_microusd < cost.spend_microusd
            || measurements.ssd_write_bytes < cost.ssd_write_bytes
            || measurements.elapsed_ms < cost.wall_ms
            || measurements.allocation_ms < cost.allocation_ms
            || measurements.input_bytes < cost.input_read_bytes
            || document.work_macs < cost.work_macs
        {
            return Err(Error::Admission("resource receipt omits charged attempt work"));
        }
        let extra_cost = Cost {
            wall_ms: measurements.elapsed_ms - cost.wall_ms,
            input_read_bytes: measurements.input_bytes - cost.input_read_bytes,
            work_macs: document.work_macs - cost.work_macs,
            allocation_ms: measurements.allocation_ms - cost.allocation_ms,
            spend_microusd: measurements.billed_microusd - cost.spend_microusd,
            ssd_write_bytes: measurements.ssd_write_bytes - cost.ssd_write_bytes,
            ..Cost::default()
        };
        Ok(Self { attempt_sha256: document.attempt_sha256, measurements, extra_cost })
    }
}

/// The independently assigned event that can complete a training trial.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Completion {
    /// Successfully settle the last scheduled optimizer step.
    OptimizerTarget,
    /// Complete this exact development decode after the optimizer target settles successfully.
    Development { shard: usize, answer_tokens: usize },
}

/// Independently assigned cell and exact run identity. The receipt pin is held outside the
/// presented evidence and includes failed as well as successful attempts.
pub struct Assignment {
    pub cell: Cell,
    pub run_sha256: String,
    pub attempt_sha256: Option<String>,
    /// Evidence event required to complete the assignment.
    pub completion: Completion,
}

/// One represented cell. Unrun/refused cells retain their explanatory outcome.
pub enum SubmittedCell<'a> {
    Attempted {
        plan: &'a Plan,
        log: &'a AttemptLog,
        credit: &'a CreditMap,
        telemetry: Option<&'a MeasurementEvidence>,
    },
    Unrun {
        reason: String,
    },
    Refused {
        reason: String,
    },
}

/// Reconciled assignments, including resource summaries derived from actual sampled ranges.
pub struct Reconciled {
    pub denominators: Denominators,
    pub outcomes: BTreeMap<Cell, Vec<Attempt>>,
    pub work: BTreeMap<Cell, Work>,
    pub resources: BTreeMap<Cell, ResourceRecord>,
}

/// Requires one independently assigned row per cell and a full, pinned journal for every run.
pub fn reconcile_logs(
    assigned: &[Assignment],
    submitted: &BTreeMap<Cell, SubmittedCell<'_>>,
) -> Result<Reconciled> {
    let mut entries = BTreeMap::new();
    let mut work = BTreeMap::new();
    let mut resources = BTreeMap::new();
    let mut used_logs = BTreeSet::new();
    let mut used_runs = BTreeSet::new();
    let keys: BTreeSet<_> = assigned.iter().map(|entry| &entry.cell).collect();
    if keys.len() != assigned.len() || !keys.into_iter().eq(submitted.keys()) {
        return Err(Error::Invalid("the assigned cell inventory differs"));
    }
    for assignment in assigned {
        let cell = &assignment.cell;
        if !is_digest(&assignment.run_sha256) {
            return Err(Error::Invalid("missing independent run pin"));
        }
        match &submitted[cell] {
            SubmittedCell::Attempted { plan, log, credit, telemetry } => {
                let trial = &plan.run().trial;
                if assignment.run_sha256 != plan.digest()
                    || cell.seed != plan.run().seeds.data
                    || (cell.task.as_str(), cell.source.as_str(), cell.length, cell.repeat)
                        != (trial.task.as_str(), trial.source.as_str(), trial.length, trial.repeat)
                    || !used_logs.insert(log.fingerprint())
                    || !used_runs.insert((plan.digest(), cell.arm))
                    || log.plan_sha256 != plan.digest()
                    || credit.plan_sha256 != plan.digest()
                    || cell.arm != log.arm
                    || assignment.attempt_sha256.as_deref() != Some(log.fingerprint())
                {
                    return Err(Error::Admission(
                        "run, arm, credit or complete attempt evidence differs",
                    ));
                }
                let mut report = derive(plan, cell, log, credit, assignment.completion)?;
                if let Some(evidence) = telemetry {
                    if evidence.attempt_sha256 != log.digest
                        || plan.run().stage == crate::manifest::Stage::Synthetic
                    {
                        return Err(Error::Admission(
                            "measurement receipt belongs to a different or unmeasured run",
                        ));
                    }
                    if let Some(last) = report.attempts.last_mut() {
                        last.cost = last.cost.total(evidence.extra_cost);
                    }
                    report.resource.measurements = Some(evidence.measurements.clone());
                    report.resource.validate()?;
                }
                entries.insert(cell.clone(), report.attempts);
                work.insert(cell.clone(), report.work);
                resources.insert(cell.clone(), report.resource);
            }
            SubmittedCell::Unrun { reason } | SubmittedCell::Refused { reason } => {
                if assignment.attempt_sha256.is_some() || reason.is_empty() {
                    return Err(Error::Invalid(
                        "omitted pinned attempt or missing exclusion reason",
                    ));
                }
                let outcome = if matches!(submitted[cell], SubmittedCell::Unrun { .. }) {
                    Outcome::Unrun
                } else {
                    Outcome::Refused
                };
                entries.insert(
                    cell.clone(),
                    vec![Attempt { outcome, reason: reason.clone(), cost: Cost::default() }],
                );
            }
        }
    }
    let cells: Vec<_> = assigned.iter().map(|entry| entry.cell.clone()).collect();
    Ok(Reconciled {
        denominators: reconcile(&cells, &entries)?,
        outcomes: entries,
        work,
        resources,
    })
}

struct Derived {
    attempts: Vec<Attempt>,
    work: Work,
    resource: ResourceRecord,
}

fn derive(
    plan: &Plan,
    cell: &Cell,
    log: &AttemptLog,
    credit: &CreditMap,
    completion: Completion,
) -> Result<Derived> {
    if let Completion::Development { shard, answer_tokens } = completion
        && (answer_tokens == 0
            || answer_tokens > plan.run().max_decode_tokens
            || plan
                .input()
                .token_shards
                .get(shard)
                .is_none_or(|range| range.partition != crate::manifest::Partition::Development))
    {
        return Err(Error::Admission("assigned development completion is outside the plan"));
    }
    let mut total_work = Work::default();
    let mut lengths = Vec::new();
    let mut batches = Vec::new();
    let mut samples = BTreeSet::new();
    let mut successful_steps = 0;
    let mut useful_targets = 0u128;
    let mut credited = false;
    let mut attempts = Vec::new();
    let mut last_failed = false;
    for attempt in log.records() {
        total_work.add(attempt.work);
        let successful_step = attempt.commits_step() && attempt.reason.is_none();
        if successful_step {
            successful_steps += 1;
            useful_targets = useful_targets.saturating_add(attempt.work.target_tokens);
        }
        for sample in &attempt.samples {
            let shard = plan
                .input()
                .token_shards
                .get(sample.index)
                .ok_or(Error::Invalid("attempt shard index differs"))?;
            if (shard.range.end - shard.range.start) / 4 != sample.tokens {
                return Err(Error::Invalid("attempt sampled length differs"));
            }
            lengths.push(sample.tokens);
            if successful_step {
                samples.insert(sample.index);
            }
        }
        batches.extend(batches_for(attempt));
        let qualified = successful_steps == plan.run().schedule.steps
            && match completion {
                Completion::OptimizerTarget => successful_step,
                Completion::Development { shard, answer_tokens } => {
                    attempt.operation == Operation::Evaluate
                        && attempt.evaluation_tokens == Some(answer_tokens)
                        && attempt.samples.first().is_some_and(|sample| sample.index == shard)
                }
            };
        let (outcome, reason) = if let Some(reason) = attempt.reason {
            (outcome(reason), format!("{:?}: {reason:?}", attempt.operation))
        } else if qualified && !credited {
            credited = true;
            (Outcome::Completed, String::new())
        } else if last_failed
            && matches!(attempt.operation, Operation::Start | Operation::Resume | Operation::Step)
        {
            (Outcome::Retried, format!("{:?} after a recorded failure", attempt.operation))
        } else {
            (Outcome::Progress, format!("completed {:?}", attempt.operation))
        };
        last_failed = attempt.reason.is_some();
        attempts.push(Attempt { outcome, reason, cost: attempt.cost });
    }
    if lengths.iter().any(|&length| length > cell.length) || attempts.is_empty() {
        return Err(Error::Invalid("attempt extent is outside its assignment"));
    }
    let mut prefill = batches.iter().filter_map(|batch| batch.prefill_tokens);
    let prefill_split = prefill.next().filter(|value| prefill.all(|split| split == *value));
    let resource = ResourceRecord {
        arm: cell.arm,
        initialized: true,
        lengths,
        batches,
        prefill_split,
        useful_targets: u64::try_from(useful_targets)
            .map_err(|_| Error::Invalid("target count overflow"))?,
        useful_source_bytes: credit.count(plan, &samples)?,
        measurements: None,
    };
    resource.validate()?;
    Ok(Derived { attempts, work: total_work, resource })
}

fn batches_for(attempt: &AttemptRecord) -> Vec<BatchRecord> {
    let mut batches: Vec<BatchRecord> = Vec::new();
    let mut draw = None;
    for sample in &attempt.samples {
        if draw != Some(sample.draw) {
            draw = Some(sample.draw);
            batches
                .push(BatchRecord { lengths: Vec::new(), prefill_tokens: attempt.prefill_tokens });
        }
        if let Some(batch) = batches.last_mut() {
            batch.lengths.push(sample.tokens);
        }
    }
    batches
}

fn outcome(reason: StopReason) -> Outcome {
    match reason {
        StopReason::Abandoned => Outcome::Abandoned,
        StopReason::Wall => Outcome::TimedOut,
        StopReason::Admission => Outcome::Refused,
        StopReason::Checkpoint => Outcome::RolledBack,
        StopReason::Cancelled
        | StopReason::Resource
        | StopReason::Work
        | StopReason::ScheduleComplete => Outcome::Stopped,
        StopReason::NonFiniteLoss
        | StopReason::NonFiniteGradient
        | StopReason::DeviceLost
        | StopReason::Input => Outcome::Failed,
    }
}
