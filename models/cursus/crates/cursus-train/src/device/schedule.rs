use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    accounting::JOURNAL_LIMIT,
    admission::Plan,
    checkpoint::LockedJournal,
    ledger::MemoryLedger,
    manifest::Budget,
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
        batch: usize,
        ledger: &MemoryLedger,
        budget: Budget,
    ) -> Result<()> {
        let steps = add(plan.run().schedule.steps, self.failed_steps)?;
        let aux = [1, self.resumes, self.stages, self.evaluations, self.captures, self.exports]
            .into_iter()
            .try_fold(0, add)?;
        let samples_per_step = batch
            .min(plan.training_shards().count())
            .checked_mul(plan.run().accumulation)
            .ok_or(Error::Admission("unbounded step sample inventory"))?;
        let samples = mul(steps, samples_per_step as u64)?;
        let entries = add(steps, aux)?;
        let samples = add(samples, self.evaluations)?;
        let transient_samples = samples_per_step
            .max(1)
            .try_into()
            .map_err(|_| Error::Admission("unbounded transient sample inventory"))?;
        LockedJournal::planned_bytes(entries, samples, transient_samples)?;
        let writes = add(
            mul(steps, ledger.step_write_reservation()?)?,
            add(mul(aux, 3 * JOURNAL_LIMIT + 32)?, mul(self.exports, ledger.save)?)?,
        )?;
        if writes > budget.ssd_write_bytes {
            return Err(Error::Admission("schedule exceeds cumulative storage writes"));
        }
        Ok(())
    }

    pub(crate) fn permit(self, locked: &LockedJournal, plan: &Plan, next: Operation) -> Result<()> {
        let history = locked.journal.history();
        let used =
            |operation| history.iter().filter(|row| row.operation == operation).count() as u64;
        let failed_steps = history.iter().filter(|row| failed_step(row)).count() as u64;
        if used(Operation::Start) > 1
            || used(Operation::Resume) > self.resumes
            || used(Operation::Stage) > self.stages
            || used(Operation::Evaluate) > self.evaluations
            || used(Operation::Capture) > self.captures
            || used(Operation::Export) > self.exports
            || used(Operation::Native) != 0
            || failed_steps > self.failed_steps
        {
            return Err(Error::Admission("existing attempt history exceeds fit schedule"));
        }
        let (count, limit) = match next {
            Operation::Start => (used(next), 1),
            Operation::Resume => (used(next), self.resumes),
            Operation::Stage => (used(next), self.stages),
            Operation::Evaluate => (used(next), self.evaluations),
            Operation::Capture => (used(next), self.captures),
            Operation::Export => (used(next), self.exports),
            Operation::Step => {
                if failed_steps != 0 && failed_steps >= self.failed_steps {
                    return Err(Error::Admission("failed optimizer attempt allowance exhausted"));
                }
                (used(next), add(plan.run().schedule.steps, self.failed_steps)?)
            }
            Operation::Native => (0, 0),
        };
        if count >= limit {
            return Err(Error::Admission("operation is outside the approved fit schedule"));
        }
        Ok(())
    }
}

fn failed_step(row: &AttemptRecord) -> bool {
    row.operation == Operation::Step && !row.commits_step()
}

fn add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right).ok_or(Error::Admission("unbounded journal schedule"))
}

fn mul(left: u64, right: u64) -> Result<u64> {
    left.checked_mul(right).ok_or(Error::Admission("unbounded journal schedule"))
}
