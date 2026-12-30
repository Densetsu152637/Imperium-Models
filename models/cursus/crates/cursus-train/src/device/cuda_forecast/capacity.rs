use crate::{
    Error, Result, accounting::JOURNAL_LIMIT, checkpoint::LockedJournal,
    ledger::evidence::SelectedAttemptLog, operation::write_reservation, state::Operation,
};

use super::{
    super::resources::Bytes, CheckedSelectedCase, CudaCapacityAxis, CudaCapacityScenario,
    CudaScheduleForecast, SelectedCudaForecastError, SelectedCudaPhases,
};

pub(super) struct Bounds {
    pub limit: Bytes,
    pub write_limit: u64,
    overhead: Bytes,
    floor: Bytes,
}

impl Bounds {
    pub(super) fn new(case: &CheckedSelectedCase, scenario: &CudaCapacityScenario) -> Result<Self> {
        let available =
            scenario.available.ok_or(Error::Admission("available capacity is unknown"))?;
        let backend = scenario.backend.ok_or(Error::Admission("CUDA backend bound is absent"))?;
        let pressure = scenario
            .pressure
            .as_ref()
            .ok_or(Error::Admission("simultaneous pressure is unknown"))?;
        let write_limit = scenario
            .cumulative_write_limit
            .ok_or(Error::Admission("cumulative write capacity is unknown"))?;
        for reserve in [case.reserve, scenario.reserve] {
            if reserve.device == 0 || reserve.host == 0 || reserve.storage == 0 {
                return Err(Error::Admission("independent resource reserve is absent"));
            }
        }
        if backend.requires_spill || backend.residual.device == 0 || backend.residual.host == 0 {
            return Err(Error::Admission("CUDA backend residency or workspace is unbounded"));
        }
        let overhead = backend
            .residual
            .checked_add(pressure.total()?)?
            .checked_add(case.reserve.maximum(scenario.reserve))?;
        Ok(Self {
            limit: case
                .ceiling
                .minimum(Bytes::budget(case.scope.budget))
                .minimum(scenario.ceiling)
                .minimum(available),
            write_limit: write_limit.min(case.scope.budget.ssd_write_bytes),
            overhead,
            floor: backend.floor,
        })
    }

    pub(super) fn required(&self, phases: &SelectedCudaPhases) -> Result<Bytes> {
        let peak = [phases.start, phases.backward, phases.update, phases.capture_or_publish]
            .into_iter()
            .chain(phases.evaluate)
            .chain(phases.restore)
            .chain(
                phases
                    .draft
                    .into_iter()
                    .flat_map(|draft| [draft.frozen_target, draft.replay, draft.head_backward]),
            )
            .fold(self.floor, Bytes::maximum);
        peak.checked_add(self.overhead)
    }

    pub(super) fn check(
        &self,
        required: Bytes,
    ) -> std::result::Result<Bytes, SelectedCudaForecastError> {
        let headroom = |axis, required: u64, limit: u64| {
            limit.checked_sub(required).ok_or(SelectedCudaForecastError::Limit {
                axis,
                required,
                limit,
                max_additional_steps: None,
            })
        };
        Ok(Bytes {
            device: headroom(CudaCapacityAxis::Device, required.device, self.limit.device)?,
            host: headroom(CudaCapacityAxis::Host, required.host, self.limit.host)?,
            storage: headroom(CudaCapacityAxis::Storage, required.storage, self.limit.storage)?,
        })
    }
}

const OPERATIONS: [Operation; 7] = [
    Operation::Start,
    Operation::Resume,
    Operation::Stage,
    Operation::Evaluate,
    Operation::Capture,
    Operation::Export,
    Operation::Step,
];

struct History {
    operations: [u64; 7],
    writes: u64,
    commits: u64,
    failures: u64,
}

impl History {
    fn read(case: &CheckedSelectedCase, log: Option<&SelectedAttemptLog>) -> Result<Self> {
        let mut history = Self { operations: [0; 7], writes: 0, commits: 0, failures: 0 };
        let Some(log) = log else { return Ok(history) };
        let rows = log.records();
        if case.scope.selection_sha256 != log.selection_sha256()
            || log.frame_sha256().is_none()
            || rows
                .first()
                .is_none_or(|row| row.operation != Operation::Start || row.reason.is_some())
        {
            return Err(Error::Journal("settled history differs from the selected case"));
        }
        for row in rows {
            let index = OPERATIONS
                .iter()
                .position(|operation| *operation == row.operation)
                .ok_or(Error::Journal("unsupported operation in selected history"))?;
            history.operations[index] = add(history.operations[index], 1)?;
            history.writes = add(history.writes, row.cost.write_debit_bytes)?;
            if row.operation == Operation::Step {
                if row.commits_step() {
                    history.commits = add(history.commits, 1)?;
                } else {
                    history.failures = add(history.failures, 1)?;
                }
            }
        }
        let steps_remain = history.commits < case.plan.run().schedule.steps;
        let evaluations_remain = history.operations[3] < case.schedule.evaluations;
        let stages =
            add(history.operations[2], u64::from(steps_remain) + u64::from(evaluations_remain))?;
        if history.commits == 0
            || history.operations[1] >= case.schedule.resumes
            || stages > case.schedule.stages
        {
            return Err(Error::Journal("no committed frame or remaining Resume and Stage slots"));
        }
        Ok(history)
    }
}

struct Reservation {
    limits: [u64; 7],
    history: History,
    frame_bytes: u64,
    units: u64,
    write_limit: u64,
}

pub(super) fn schedule(
    case: &CheckedSelectedCase,
    log: Option<&SelectedAttemptLog>,
    write_limit: u64,
    frame_bytes: u64,
) -> std::result::Result<CudaScheduleForecast, SelectedCudaForecastError> {
    let history = History::read(case, log)?;
    let schedule = case.schedule;
    let steps = case.plan.run().schedule.steps;
    let limits = [
        1,
        schedule.resumes,
        schedule.stages,
        schedule.evaluations,
        schedule.captures,
        schedule.exports,
        schedule.failed_steps,
    ];
    if history.failures > schedule.failed_steps || history.commits > steps {
        return Err(Error::Journal("settled optimizer history exceeds signed slots").into());
    }
    let reserve = Reservation {
        limits,
        history,
        frame_bytes,
        write_limit,
        units: case.plan.step_receipt_units(case.shape)? as u64,
    };
    let (journal, writes) = reserve.project(steps)?;
    let remaining = steps - reserve.history.commits;
    let exhausted =
        reserve.history.failures != 0 && reserve.history.failures == schedule.failed_steps;
    let maximum = if exhausted { 0 } else { reserve.maximum(remaining) };
    for (axis, required, limit) in [
        (CudaCapacityAxis::Journal, journal, JOURNAL_LIMIT),
        (CudaCapacityAxis::CumulativeWrites, writes, write_limit),
    ] {
        if required > limit {
            return Err(SelectedCudaForecastError::Limit {
                axis,
                required,
                limit,
                max_additional_steps: Some(maximum),
            });
        }
    }
    Ok(CudaScheduleForecast {
        successful_steps: steps,
        failed_steps: schedule.failed_steps,
        stages: schedule.stages,
        resumes: schedule.resumes,
        evaluations: schedule.evaluations,
        captures: schedule.captures,
        exports: schedule.exports,
        settled_rows: reserve.history.operations.into_iter().try_fold(0, add)?,
        settled_operations: std::array::from_fn(|i| (OPERATIONS[i], reserve.history.operations[i])),
        settled_steps: reserve.history.commits,
        settled_failed_steps: reserve.history.failures,
        settled_write_debit: reserve.history.writes,
        planned_journal_bytes: journal,
        journal_limit: JOURNAL_LIMIT,
        step_receipt_units: reserve.units,
        frame_bytes,
        cumulative_writes: writes,
        cumulative_write_limit: write_limit,
        max_additional_steps: maximum,
    })
}

impl Reservation {
    fn project(&self, steps: u64) -> Result<(u64, u64)> {
        let mut limits = self.limits;
        limits[6] = add(limits[6], steps)?;
        let rows = limits.into_iter().try_fold(0, add)?;
        let samples = add(mul(limits[6], self.units)?, limits[3])?;
        let journal = LockedJournal::planned_bytes_required(rows, samples, self.units.max(1))?;
        let writes =
            limits.into_iter().enumerate().try_fold(self.history.writes, |total, (i, limit)| {
                let remaining = limit
                    .checked_sub(self.history.operations[i])
                    .ok_or(Error::Journal("settled history exceeds signed operation slots"))?;
                let payload = if matches!(OPERATIONS[i], Operation::Step | Operation::Export) {
                    self.frame_bytes
                } else {
                    0
                };
                add(total, mul(remaining, write_reservation(payload)?)?)
            })?;
        Ok((journal, writes))
    }

    fn maximum(&self, remaining: u64) -> u64 {
        let (mut low, mut high) = (0, remaining);
        while low < high {
            let middle = high - (high - low) / 2;
            if self.project(self.history.commits + middle).is_ok_and(|(journal, writes)| {
                journal <= JOURNAL_LIMIT && writes <= self.write_limit
            }) {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        low
    }
}

fn add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right).ok_or(Error::Admission("unbounded journal schedule"))
}

fn mul(left: u64, right: u64) -> Result<u64> {
    left.checked_mul(right).ok_or(Error::Admission("unbounded journal schedule"))
}
