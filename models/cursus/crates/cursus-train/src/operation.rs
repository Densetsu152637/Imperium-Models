use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::time::Instant;

use cursus_guard::loss::{DeviceLost, catch_device_loss};

use crate::{
    Error, Result,
    accounting::{Cost, JOURNAL_LIMIT},
    checkpoint::LockedJournal,
    manifest::{Budget, Stage},
    state::{AttemptRecord, Observation, ObservationPhase, Observe, Operation, StopReason},
};

/// Carries one reserved operation from durable intent through terminal metering or recovery refusal.
pub(crate) struct Pending {
    journal: LockedJournal,
    pub record: AttemptRecord,
    prior: Cost,
    budget: Budget,
    started: Instant,
    stage: Stage,
    terminal: Terminal,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Terminal {
    Awaiting,
    Known,
    Unknown,
}

impl Pending {
    pub(crate) fn begin(
        mut journal: LockedJournal,
        path: &Path,
        budget: Budget,
        stage: Stage,
        operation: Operation,
        payload_write_bound: u64,
        max_samples: usize,
    ) -> Result<Self> {
        let native = operation == Operation::Native;
        if journal
            .journal
            .history()
            .iter()
            .any(|record| (record.operation == Operation::Native) != native)
        {
            return Err(Error::Admission("native replay requires its own run journal"));
        }
        let prior = journal.journal.cost();
        // Intent, prepared publication, possible late failure. The extra bytes cover the first
        // lock marker. Logical payload charges and reported physical writes are kept separately.
        let reservation = payload_write_bound
            .checked_add(3 * JOURNAL_LIMIT + 32)
            .ok_or(Error::Stop(StopReason::Resource))?;
        permit_write(prior, reservation, budget)?;
        let started = journal.opened;
        let preflight_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        if prior.wall_ms >= budget.wall_ms
            || (stage != Stage::Synthetic
                && prior.wall_ms.saturating_add(preflight_ms) >= budget.wall_ms)
        {
            return Err(Error::Stop(StopReason::Wall));
        }
        if prior.work_macs >= budget.work_macs {
            return Err(Error::Stop(StopReason::Work));
        }
        if prior.spend_microusd >= budget.spend_microusd {
            return Err(Error::Stop(StopReason::Resource));
        }
        let record = journal.begin(path, operation, reservation, max_samples)?;
        Ok(Self { journal, record, prior, budget, started, stage, terminal: Terminal::Awaiting })
    }

    pub(crate) fn forecast(&self, work: u128) -> Result<()> {
        if self.prior.work_macs.saturating_add(work) > self.budget.work_macs {
            return Err(Error::Stop(StopReason::Work));
        }
        Ok(())
    }

    pub(crate) fn projected(&self) -> Cost {
        self.prior.total(self.record.cost)
    }

    pub(crate) fn poll(&mut self, observe: &mut Observe<'_>) -> Result<()> {
        let value = read_observer(observe, ObservationPhase::Live)?;
        self.update(value)
    }

    pub(crate) fn measure_terminal(&mut self, observe: &mut Observe<'_>) -> Result<()> {
        self.terminal = Terminal::Unknown;
        let value = read_observer(observe, ObservationPhase::Terminal)?;
        self.terminal = Terminal::Known;
        self.update(value)
    }

    pub(crate) fn before_write(&self, remaining: u64) -> Result<()> {
        // Remaining bytes may not yet be included in an independent observer's report.
        let in_flight = self
            .record
            .cost
            .ssd_write_bytes
            .checked_add(remaining)
            .ok_or(Error::Stop(StopReason::Resource))?;
        permit_write(self.prior, in_flight.max(self.record.cost.reserved_write_bytes), self.budget)
    }

    pub(crate) fn prepare(&mut self, path: &Path, candidate: &str) -> Result<()> {
        self.before_write(2 * JOURNAL_LIMIT)?;
        self.journal.journal.prepare(path, self.record.clone(), candidate)
    }

    pub(crate) fn complete<T>(
        &mut self,
        path: &Path,
        observe: &mut Observe<'_>,
        mut result: Result<T>,
        published_frame: bool,
    ) -> Result<T> {
        if self.terminal == Terminal::Awaiting {
            let measured = self.measure_terminal(observe);
            if let Err(error) = measured
                && result.is_ok()
            {
                result = Err(error);
            }
        }
        if published_frame {
            // The durable prepared intent already contains the final receipt and both frame IDs.
            return result;
        }
        if let Err(error) = &result {
            self.record.roll_back(stop_reason(error));
        }
        if self.terminal == Terminal::Unknown {
            if self.before_write(JOURNAL_LIMIT).is_ok() {
                self.journal.journal.mark_unresolved(path, &self.record)?;
            }
            return result.and(Err(Error::Journal("terminal observation is unavailable")));
        }
        // On insufficient write headroom the original durable intent must remain unresolved.
        self.before_write(JOURNAL_LIMIT)?;
        self.journal.journal.finish(path, self.record.clone())?;
        result
    }

    fn update(&mut self, observation: Observation) -> Result<()> {
        let elapsed = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let actual = observation.cost;
        let cost = &mut self.record.cost;
        let wall = if self.stage == Stage::Synthetic {
            actual.wall_ms
        } else {
            elapsed.max(actual.wall_ms)
        };
        cost.wall_ms = cost.wall_ms.max(wall);
        cost.allocation_ms = cost.allocation_ms.max(actual.allocation_ms);
        cost.spend_microusd = cost.spend_microusd.max(actual.spend_microusd);
        cost.work_macs = cost.work_macs.max(actual.work_macs).max(self.record.work.macs());
        cost.ssd_write_bytes = cost.ssd_write_bytes.max(actual.ssd_write_bytes);
        let projected = self.projected();
        let budget = self.budget;
        let reason = if projected.wall_ms > budget.wall_ms
            || (self.stage != Stage::Synthetic
                && self.prior.wall_ms.saturating_add(elapsed) > budget.wall_ms)
        {
            Some(StopReason::Wall)
        } else if projected.work_macs > budget.work_macs {
            Some(StopReason::Work)
        } else if self.before_write(JOURNAL_LIMIT).is_err()
            || projected.spend_microusd > budget.spend_microusd
            || observation.device_bytes > budget.device_bytes
            || observation.host_bytes > budget.host_bytes
            || observation.ssd_bytes > budget.ssd_bytes
        {
            Some(StopReason::Resource)
        } else {
            observation.stop
        };
        reason.map_or(Ok(()), |reason| Err(Error::Stop(reason)))
    }
}

fn permit_write(prior: Cost, next: u64, budget: Budget) -> Result<()> {
    let prior = prior.reserved_write_bytes.max(prior.ssd_write_bytes);
    if prior.checked_add(next).is_none_or(|total| total > budget.ssd_write_bytes) {
        return Err(Error::Stop(StopReason::Resource));
    }
    Ok(())
}

fn read_observer(observe: &mut Observe<'_>, phase: ObservationPhase) -> Result<Observation> {
    catch_unwind(AssertUnwindSafe(|| observe(phase)))
        .map_err(|_| Error::Journal("telemetry observer panicked"))?
}

pub(crate) fn guarded<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(|| catch_device_loss(work)))
        .map_err(|_| Error::Journal("operation callback or model panicked"))?
        .unwrap_or(Err(Error::Stop(StopReason::DeviceLost)))
        .map_err(|error| match &error {
            Error::Model(cause) if DeviceLost::from_message(&cause.to_string()).is_some() => {
                Error::Stop(StopReason::DeviceLost)
            }
            _ => error,
        })
}

fn stop_reason(error: &Error) -> StopReason {
    match error {
        Error::Stop(reason) => *reason,
        Error::Admission(_) => StopReason::Admission,
        Error::Io(_) | Error::Journal(_) => StopReason::Checkpoint,
        _ => StopReason::Input,
    }
}
