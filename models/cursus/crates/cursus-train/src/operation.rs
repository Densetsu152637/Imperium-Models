use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cursus_guard::loss::{DeviceLost, catch_device_loss};

use crate::{
    Error, Result,
    accounting::{Cost, JOURNAL_LIMIT},
    checkpoint::{LockedJournal, Settlement},
    device::{CpuHostMeter, FitSession},
    manifest::{Budget, Stage},
    state::{AttemptRecord, Observation, ObservationPhase, Observe, Operation, StopReason},
};

/// Carries one reserved operation from durable intent through terminal metering or recovery refusal.
pub(crate) struct Pending {
    journal: LockedJournal,
    pub record: AttemptRecord,
    pub draft_work: Option<crate::arms::DraftTrainingWork>,
    prior: Cost,
    budget: Budget,
    started: Instant,
    measure_wall: bool,
    durable_settlement: bool,
    terminal: Terminal,
    host_meter: Option<Arc<CpuHostMeter>>,
    issuer_invocation: Option<String>,
    #[cfg(test)]
    pub test_clock: Option<std::rc::Rc<std::cell::Cell<u64>>>,
    #[cfg(test)]
    pub test_settlement_wall_ms: Option<u64>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Terminal {
    Awaiting,
    Known,
    Unknown,
}

pub(crate) fn write_reservation(payload: u64) -> Result<u64> {
    payload.checked_add(3 * JOURNAL_LIMIT + 32).ok_or(Error::Stop(StopReason::Resource))
}

pub(crate) fn check_intent(
    journal: &LockedJournal,
    budget: Budget,
    stage: Stage,
    payload_write_bound: u64,
) -> Result<(Cost, u64)> {
    let prior = journal.journal.cost();
    // Intent, prepared publication, possible late failure. The extra bytes cover the first
    // lock marker. Logical payload charges and reported physical writes are kept separately.
    let reservation = write_reservation(payload_write_bound)?;
    permit_write(prior, reservation, budget)?;
    let started = journal.opened;
    let measure_wall = stage != Stage::Synthetic || journal.journal.cpu_only();
    let preflight_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if prior.wall_ms >= budget.wall_ms
        || (measure_wall && prior.wall_ms.saturating_add(preflight_ms) >= budget.wall_ms)
    {
        return Err(Error::Stop(StopReason::Wall));
    }
    if prior.work_macs >= budget.work_macs {
        return Err(Error::Stop(StopReason::Work));
    }
    if prior.spend_microusd >= budget.spend_microusd {
        return Err(Error::Stop(StopReason::Resource));
    }
    Ok((prior, reservation))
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
        let (prior, reservation) = check_intent(&journal, budget, stage, payload_write_bound)?;
        let started = journal.opened;
        let measure_wall = stage != Stage::Synthetic || journal.journal.cpu_only();
        let record = journal.begin(path, operation, reservation, max_samples)?;
        Ok(Self {
            journal,
            record,
            draft_work: None,
            prior,
            budget,
            started,
            measure_wall,
            durable_settlement: false,
            terminal: Terminal::Awaiting,
            host_meter: None,
            issuer_invocation: None,
            #[cfg(test)]
            test_clock: None,
            #[cfg(test)]
            test_settlement_wall_ms: None,
        })
    }

    pub(crate) fn with_fit(mut self, session: Option<&FitSession>) -> Self {
        self.host_meter = session.and_then(FitSession::cpu_host_meter);
        self.issuer_invocation = session.and_then(FitSession::cpu_invocation).map(str::to_owned);
        self
    }

    pub(crate) fn precharge_work(&mut self, additional: u128) -> Result<()> {
        #[cfg(test)]
        let additional = if crate::cpu_fit_control::active(crate::cpu_fit_control::Fault::WorkFloor)
        {
            0
        } else {
            additional
        };
        let total = self
            .record
            .cost
            .work_macs
            .max(self.record.work.macs())
            .checked_add(additional)
            .ok_or(Error::Stop(StopReason::Work))?;
        self.forecast(total)?;
        self.record.cost.work_macs = total;
        Ok(())
    }

    pub(crate) fn forecast(&self, work: u128) -> Result<()> {
        if self.prior.work_macs.checked_add(work).is_none_or(|total| total > self.budget.work_macs)
        {
            return Err(Error::Stop(StopReason::Work));
        }
        Ok(())
    }

    pub(crate) fn projected(&self) -> Cost {
        self.prior.total(self.record.cost)
    }

    pub(crate) fn poll(&mut self, observe: &mut Observe<'_>) -> Result<()> {
        let value = read_observer(observe, ObservationPhase::Live)?;
        #[cfg(test)]
        {
            self.update_controlled(value, ObservationPhase::Live)
        }
        #[cfg(not(test))]
        {
            self.update(value)
        }
    }

    pub(crate) fn measure_terminal(&mut self, observe: &mut Observe<'_>) -> Result<()> {
        self.terminal = Terminal::Unknown;
        #[cfg(test)]
        if crate::cpu_fit_control::active(crate::cpu_fit_control::Fault::TerminalKnown) {
            self.terminal = Terminal::Known;
        }
        let value = read_observer(observe, ObservationPhase::Terminal)?;
        self.terminal = Terminal::Known;
        #[cfg(test)]
        {
            self.update_controlled(value, ObservationPhase::Terminal)
        }
        #[cfg(not(test))]
        {
            self.update(value)
        }
    }

    #[cfg(test)]
    fn update_controlled(
        &mut self,
        observation: Observation,
        phase: ObservationPhase,
    ) -> Result<()> {
        use crate::cpu_fit_control::{Fault, selected};

        let host = match (selected(), phase) {
            (Some(Fault::ForgetLiveRam), ObservationPhase::Live)
            | (Some(Fault::ForgetTerminalRam), ObservationPhase::Terminal) => true,
            (Some(Fault::ForgetLiveStorage), ObservationPhase::Live)
            | (Some(Fault::ForgetTerminalStorage), ObservationPhase::Terminal) => false,
            _ => return self.update(observation),
        };
        let Some(meter) = self.host_meter.clone() else { return self.update(observation) };
        let peak = meter.control_peak(host)?;
        self.update(observation)?;
        meter.restore_control_peak(host, peak)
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

    /// Persist the conservative accounting for the remaining storage writes.
    pub(crate) fn debit_tail(&mut self, remaining: u64) -> Result<()> {
        self.before_write(remaining)?;
        self.record.cost.write_debit_bytes =
            self.record.cost.write_debit_bytes.max(self.record.cost.ssd_write_bytes + remaining);
        Ok(())
    }

    /// Execute the last authority callback before checking the local monotonic deadline.
    /// The publication has no operator callback between this check and its commit point.
    pub(crate) fn publish<T>(
        &mut self,
        authorize: impl FnOnce() -> Result<()>,
        publish: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        authorize()?;
        self.wall_boundary()?;
        publish()
    }

    fn elapsed_ms(&self) -> u64 {
        #[cfg(test)]
        if let Some(clock) = &self.test_clock {
            return clock.get();
        }
        elapsed_ms(self.started, self.measure_wall)
    }

    fn wall_boundary(&mut self) -> Result<()> {
        self.record.cost.wall_ms = self.record.cost.wall_ms.max(self.elapsed_ms());
        if self.projected().wall_ms > self.budget.wall_ms {
            return Err(Error::Stop(StopReason::Wall));
        }
        Ok(())
    }

    pub(crate) fn prepare(&mut self, path: &Path, candidate: &str) -> Result<()> {
        self.before_write(2 * JOURNAL_LIMIT)?;
        self.journal.journal.record_draft(self.record.sequence, self.draft_work)?;
        self.journal.journal.prepare(path, self.record.clone(), candidate)
    }

    pub(crate) fn complete<T>(
        &mut self,
        path: &Path,
        observe: &mut Observe<'_>,
        mut result: Result<T>,
        published_frame: Option<&str>,
    ) -> Result<T> {
        if self.terminal == Terminal::Awaiting {
            let measured = self.measure_terminal(observe);
            if let Err(error) = measured
                && (result.is_ok() || matches!(&error, Error::Stop(StopReason::DeviceLost)))
            {
                result = Err(error);
            }
        }
        let device_lost = matches!(&result, Err(Error::Stop(StopReason::DeviceLost)));
        let settled = self.settle(path, result, published_frame);
        if device_lost {
            return Err(Error::Stop(StopReason::DeviceLost));
        }
        settled
    }

    pub(crate) fn complete_fit<T>(
        &mut self,
        path: &Path,
        observe: &mut Observe<'_>,
        result: Result<T>,
        published_frame: Option<&str>,
        session: Option<&FitSession>,
    ) -> Result<T> {
        let completed = self.complete(path, observe, result, published_frame);
        if self.durable_settlement
            && let Some(session) = session
        {
            let ack = guarded(|| {
                session.settle(&self.journal, self.record.operation, self.record.sequence)
            })
            .inspect_err(|error| session.failed(error));
            #[cfg(test)]
            if ack.is_err()
                && self.record.operation == Operation::Step
                && crate::cpu_fit_control::active(crate::cpu_fit_control::Fault::MissingAck)
            {
                return completed;
            }
            ack?;
        }
        completed
    }

    pub(crate) fn withhold_settlement(&mut self) {
        self.terminal = Terminal::Unknown;
    }

    fn settle<T>(
        &mut self,
        path: &Path,
        mut result: Result<T>,
        published_frame: Option<&str>,
    ) -> Result<T> {
        // Account through the side-effect publication, or through the last callback if
        // there is no side effect. A crash before the settled row leaves the intent open.
        let wall = self.wall_boundary();
        if published_frame.is_none() {
            if let Err(error) = wall
                && result.is_ok()
            {
                result = Err(error);
            }
            if let Err(error) = &result {
                self.record.roll_back(stop_reason(error));
            }
        }
        if self.terminal == Terminal::Unknown {
            if self.debit_tail(JOURNAL_LIMIT).is_ok() {
                self.journal.journal.record_draft(self.record.sequence, self.draft_work)?;
                self.journal.journal.mark_unresolved(path, &self.record)?;
            }
            return result.and(Err(Error::Journal("terminal observation is unavailable")));
        }
        // On insufficient write headroom the original durable intent must remain unresolved.
        self.debit_tail(JOURNAL_LIMIT)?;
        let started = self.started;
        let measure_wall = self.measure_wall;
        let prior_wall = self.prior.wall_ms;
        let observed_wall = self.record.cost.wall_ms;
        let limit = self.budget.wall_ms;
        #[cfg(test)]
        let test_clock = self.test_clock.clone();
        #[cfg(test)]
        let test_settlement_wall_ms = self.test_settlement_wall_ms;
        self.journal.journal.record_draft(self.record.sequence, self.draft_work)?;
        if let Some(invocation) = &self.issuer_invocation {
            self.journal.journal.bind_cpu_settlement(invocation, &self.record);
        }
        let settle = self.journal.journal.finish_settled(
            path,
            self.record.clone(),
            published_frame,
            || {
                let elapsed = elapsed_ms(started, measure_wall);
                #[cfg(test)]
                let elapsed = test_settlement_wall_ms
                    .unwrap_or_else(|| test_clock.as_ref().map_or(elapsed, |clock| clock.get()));
                let wall_ms = elapsed.max(observed_wall);
                Settlement { wall_ms, late: prior_wall.saturating_add(wall_ms) > limit }
            },
        )?;
        self.durable_settlement = true;
        settle.apply(&mut self.record);
        result.and_then(|value| {
            self.record.reason.map_or(Ok(value), |reason| Err(Error::Stop(reason)))
        })
    }

    fn update(&mut self, observation: Observation) -> Result<()> {
        let elapsed = self.elapsed_ms();
        let actual = observation.cost;
        let cost = &mut self.record.cost;
        let wall = elapsed.max(actual.wall_ms);
        cost.wall_ms = cost.wall_ms.max(wall);
        cost.allocation_ms = cost.allocation_ms.max(actual.allocation_ms);
        cost.spend_microusd = cost.spend_microusd.max(actual.spend_microusd);
        cost.work_macs = cost.work_macs.max(actual.work_macs).max(self.record.work.macs());
        cost.ssd_write_bytes = cost.ssd_write_bytes.max(actual.ssd_write_bytes);
        let projected = self.projected();
        let budget = self.budget;
        let reason = if observation.stop == Some(StopReason::DeviceLost) {
            Some(StopReason::DeviceLost)
        } else if projected.wall_ms > budget.wall_ms
            || (self.measure_wall && self.prior.wall_ms.saturating_add(elapsed) > budget.wall_ms)
        {
            Some(StopReason::Wall)
        } else if self.forecast(self.record.cost.work_macs).is_err() {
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
        let metered = self
            .host_meter
            .as_ref()
            .map_or(Ok(()), |meter| meter.observe(observation.host_bytes, observation.ssd_bytes));
        reason.map_or(metered, |reason| Err(Error::Stop(reason)))
    }
}

fn elapsed_ms(started: Instant, measure_wall: bool) -> u64 {
    if !measure_wall { 0 } else { u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX) }
}

fn permit_write(prior: Cost, next: u64, budget: Budget) -> Result<()> {
    let prior = prior.write_debit_bytes.max(prior.reserved_write_bytes).max(prior.ssd_write_bytes);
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
