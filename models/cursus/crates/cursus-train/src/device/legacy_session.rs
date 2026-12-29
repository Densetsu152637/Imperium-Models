use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU8, Ordering},
};

use serde::Serialize;

use crate::{
    Error, Result,
    accounting::Cost,
    admission::{AuthorityProvider, Plan, Purpose},
    checkpoint::LockedJournal,
    manifest::Budget,
    state::{Operation, StopReason},
};

use super::{
    ProbeObservation, ProbePhase,
    policy::{Binding, Boundary, Policy, check_current, current},
    resources::Bytes,
    trials::PhaseReceipt,
};

#[derive(Serialize)]
pub(super) struct RestoreRequest<'a> {
    binding: &'a Binding,
    frame_sha256: &'a str,
    selection_sha256: &'a str,
    settled: Cost,
    step: u64,
}

pub(crate) struct LegacySession {
    pub(super) policy: Arc<Policy>,
    pub(super) binding: Binding,
    pub(super) peak: Bytes,
    pub(super) budget: Budget,
    pub(super) frame_write_bound: u64,
    pub(super) expires_unix: u64,
    pub(super) last_unix: Mutex<u64>,
    pub(super) failure_level: AtomicU8,
}

impl LegacySession {
    pub(crate) fn check(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
    ) -> Result<()> {
        self.check_boundary(plan, authority, purpose, Boundary::Use)
    }

    pub(crate) fn check_boundary(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        boundary: Boundary,
    ) -> Result<()> {
        if self.failure_level.load(Ordering::Acquire) != 0 {
            return Err(Error::Stop(StopReason::Cancelled));
        }
        let mut last =
            self.last_unix.lock().map_err(|_| Error::Admission("fit clock unavailable"))?;
        let policy = &self.policy;
        let observation = policy.survey(&self.binding, boundary)?;
        let now = current(plan, authority, purpose)?;
        check_current(&self.binding, &now, *last, self.expires_unix)?;
        policy.check_live(&observation, boundary, now.unix, self.peak, self.budget)?;
        *last = now.unix;
        Ok(())
    }

    pub(crate) fn authorize_restore(
        &self,
        locked: &LockedJournal,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
    ) -> Result<()> {
        if let Some(selected) = &plan.selected {
            let frame = locked
                .frame
                .as_ref()
                .ok_or(Error::Admission("no committed selected frame is available to resume"))?;
            self.policy.monitor.restore(&RestoreRequest {
                binding: &self.binding,
                frame_sha256: &frame.digest,
                selection_sha256: &selected.digest,
                settled: locked.journal.cost(),
                step: frame.state.step,
            })?;
            self.check(plan, authority, Purpose::Train)?;
        }
        Ok(())
    }

    pub(crate) fn permit(
        &self,
        locked: &LockedJournal,
        plan: &Plan,
        next: Operation,
    ) -> Result<()> {
        self.policy.schedule.permit(locked, plan, next, self.frame_write_bound, self.budget)
    }

    pub(crate) fn failed(&self, error: &Error) {
        self.mark_failure(matches!(error, Error::Stop(StopReason::DeviceLost)));
    }

    fn mark_failure(&self, poison: bool) {
        // Loss may arrive at terminal settlement after the first stop notification.
        let level = if poison { 2 } else { 1 };
        if self.failure_level.fetch_max(level, Ordering::AcqRel) < level {
            self.policy.monitor.failed(&self.binding, poison);
        }
    }

    pub(super) fn probe(&self, phase: ProbePhase, wall_remaining_ms: u64) -> Result<PhaseReceipt> {
        let last = self.last_unix.lock().map_err(|_| Error::Admission("fit clock unavailable"))?;
        let expires = self.expires_unix.min(self.binding.window.ends_unix);
        let lease_remaining = expires.saturating_sub(*last).saturating_mul(1_000);
        let remaining_ms = wall_remaining_ms.min(lease_remaining);
        if remaining_ms == 0 {
            return Err(Error::Stop(StopReason::Wall));
        }
        drop(last);
        self.policy.monitor.probe(&self.binding, phase, remaining_ms, expires).inspect_err(
            |error| {
                if !matches!(error, Error::Stop(StopReason::Wall)) {
                    self.mark_failure(true);
                }
            },
        )
    }

    pub(super) fn wall_budget_ms(&self) -> u64 {
        self.budget.wall_ms
    }

    #[cfg(test)]
    pub(crate) fn allocate(&self) -> Result<()> {
        self.policy.monitor.allocate()
    }

    pub(super) fn complete_probe(&self, warmup_ms: u64, measured_ms: u64) -> Result<()> {
        if warmup_ms.checked_add(measured_ms).is_none_or(|total| total > self.budget.wall_ms) {
            return Err(Error::Stop(StopReason::Wall));
        }
        self.policy.monitor.complete_probe(&self.binding)
    }

    pub(super) fn verify_probe(&self, measured: ProbeObservation) -> Result<()> {
        let observed = Bytes {
            device: measured.device_peak,
            host: measured.host_peak,
            storage: measured.storage_peak,
        };
        if measured.elapsed_ms > self.budget.wall_ms {
            return Err(Error::Stop(StopReason::Wall));
        }
        if measured.spilled || measured.elapsed_ms == 0 || !observed.within(self.peak) {
            return Err(Error::Stop(StopReason::Resource));
        }
        Ok(())
    }

    pub(super) fn expires_unix(&self) -> u64 {
        self.expires_unix
    }
}
