use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::Plan,
    checkpoint::{Checkpoint, LockedJournal},
    ledger::MemoryLedger,
    manifest::{ArmId, Budget},
    operation::write_reservation,
    state::{AttemptRecord, Operation},
};

/// Independent limits beyond the manifest's successful optimizer steps. Every action, including
/// failed actions and restarts, must fit the same noncompacting history.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ScheduleLimits {
    pub resumes: u64,
    pub stages: u64,
    pub evaluations: u64,
    pub captures: u64,
    pub exports: u64,
    pub failed_steps: u64,
}

impl ScheduleLimits {
    pub(super) fn check(
        self,
        plan: &Plan,
        arm: ArmId,
        capacity: [usize; 2],
        ledger: &MemoryLedger,
        budget: Budget,
    ) -> Result<()> {
        Checkpoint::check_header_bound(plan, arm, capacity)?;
        let limits = self.operations(plan)?;
        let rows = limits.iter().map(|&(_, count)| count).try_fold(0, add)?;
        let samples_per_step = capacity[0]
            .min(plan.training_shards().count())
            .checked_mul(plan.run().accumulation)
            .ok_or(Error::Admission("unbounded step sample inventory"))?
            as u64;
        let samples = add(mul(self.steps(plan)?, samples_per_step)?, self.evaluations)?;
        LockedJournal::planned_bytes(rows, samples, samples_per_step.max(1))?;
        reserve_remaining(&limits, &[], ledger.save, 0, budget)
    }

    pub(crate) fn permit(
        self,
        locked: &LockedJournal,
        plan: &Plan,
        next: Operation,
        frame_write_bound: u64,
        budget: Budget,
    ) -> Result<()> {
        let history = locked.journal.history();
        let limits = self.operations(plan)?;
        if history.iter().any(|row| row.operation == Operation::Native) {
            return Err(Error::Admission("existing attempt history exceeds fit schedule"));
        }
        let failures = history
            .iter()
            .filter(|row| row.operation == Operation::Step && !row.commits_step())
            .count() as u64;
        if failures > self.failed_steps
            || (next == Operation::Step && failures != 0 && failures == self.failed_steps)
        {
            return Err(Error::Admission("failed optimizer attempt allowance exhausted"));
        }
        let limit = limits
            .iter()
            .find_map(|&(kind, limit)| (kind == next).then_some(limit))
            .ok_or(Error::Admission("operation is outside the approved fit schedule"))?;
        if count_ops(history, next) >= limit {
            return Err(Error::Admission("operation is outside the approved fit schedule"));
        }
        reserve_remaining(
            &limits,
            history,
            frame_write_bound,
            locked.journal.cost().write_debit_bytes,
            budget,
        )
    }

    fn steps(self, plan: &Plan) -> Result<u64> {
        add(plan.run().schedule.steps, self.failed_steps)
    }

    fn operations(self, plan: &Plan) -> Result<[(Operation, u64); 7]> {
        Ok([
            (Operation::Start, 1),
            (Operation::Resume, self.resumes),
            (Operation::Stage, self.stages),
            (Operation::Evaluate, self.evaluations),
            (Operation::Capture, self.captures),
            (Operation::Export, self.exports),
            (Operation::Step, self.steps(plan)?),
        ])
    }
}

fn reserve_remaining(
    limits: &[(Operation, u64)],
    history: &[AttemptRecord],
    frame: u64,
    prior_write_debit: u64,
    budget: Budget,
) -> Result<()> {
    let writes = limits.iter().try_fold(prior_write_debit, |spent, &(operation, limit)| {
        let remaining = limit
            .checked_sub(count_ops(history, operation))
            .ok_or(Error::Admission("existing attempt history exceeds fit schedule"))?;
        let payload =
            if matches!(operation, Operation::Step | Operation::Export) { frame } else { 0 };
        add(spent, mul(remaining, write_reservation(payload)?)?)
    })?;
    if writes > budget.ssd_write_bytes {
        return Err(Error::Admission(
            "settled and remaining schedule exceed cumulative storage writes",
        ));
    }
    Ok(())
}

fn count_ops(history: &[AttemptRecord], operation: Operation) -> u64 {
    history.iter().filter(|row| row.operation == operation).count() as u64
}

fn add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right).ok_or(Error::Admission("unbounded journal schedule"))
}

fn mul(left: u64, right: u64) -> Result<u64> {
    left.checked_mul(right).ok_or(Error::Admission("unbounded journal schedule"))
}
