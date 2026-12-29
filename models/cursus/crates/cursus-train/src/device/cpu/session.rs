use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use serde::Serialize;

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    checkpoint::{LockedJournal, SettledHistory},
    manifest::Budget,
    operation::check_intent,
    state::{Operation, StopReason},
};

use super::{Action, Binding, Boundary, CpuPolicy, HostMeter, wall_time};

pub(crate) struct CpuSession {
    policy: Arc<CpuPolicy>,
    binding: Binding,
    budget: Budget,
    frame_write_bound: u64,
    started: Instant,
    expires_unix: u64,
    last_unix: Mutex<u64>,
    failed: AtomicBool,
    host_meter: Arc<HostMeter>,
}

#[derive(Serialize)]
struct Transition<'a> {
    binding: &'a Binding,
    operation: Operation,
    sequence: u64,
    history: SettledHistory<'a>,
}

impl CpuSession {
    pub(super) fn new(
        policy: Arc<CpuPolicy>,
        binding: Binding,
        budget: Budget,
        frame_write_bound: u64,
        started: Instant,
        expires_unix: u64,
    ) -> Self {
        Self {
            policy,
            binding,
            budget,
            frame_write_bound,
            started,
            expires_unix,
            last_unix: Mutex::new(0),
            failed: AtomicBool::new(false),
            host_meter: Arc::default(),
        }
    }

    pub(in crate::device) fn check_boundary(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        boundary: Boundary,
    ) -> Result<()> {
        if purpose != Purpose::Train {
            return Err(Error::Admission("dense CPU FIT clearance is for training only"));
        }
        if self.failed.load(Ordering::Acquire) {
            return Err(Error::Stop(StopReason::Cancelled));
        }
        let mut last =
            self.last_unix.lock().map_err(|_| Error::Admission("CPU FIT clock unavailable"))?;
        self.check_deadline(*last)?;
        let headroom = self.policy.survey(&self.binding, boundary, self.budget, plan, authority)?;
        self.host_meter.survey(headroom)?;
        *last = self.check_deadline(*last)?;
        Ok(())
    }

    fn check_deadline(&self, last_unix: u64) -> Result<u64> {
        let now = wall_time()?;
        if now < last_unix || now >= self.expires_unix {
            return Err(Error::Admission("dense CPU FIT permit expired or clock regressed"));
        }
        if self.started.elapsed().as_millis()
            >= u128::from(self.policy.configuration.limits.session_ms)
        {
            return Err(Error::Stop(StopReason::Wall));
        }
        Ok(now)
    }

    pub(in crate::device) fn approve_operation(
        &self,
        locked: &LockedJournal,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        operation: Operation,
    ) -> Result<()> {
        self.policy.configuration.limits.schedule.permit(
            locked,
            plan,
            operation,
            self.frame_write_bound,
            self.budget,
        )?;
        let history = locked.journal.settled_history()?;
        let payload = if operation == Operation::Step { self.frame_write_bound } else { 0 };
        check_intent(locked, self.budget(), plan.run().stage, payload)?;
        let action = if operation == Operation::Resume {
            if !self.binding.resume || history.frame_sha256.is_none() {
                return Err(Error::Admission("no committed CPU FIT frame is available to resume"));
            }
            // An issuer considers this a non-authorizing query until the prior binding,
            // exact durable history, and single debit have been reconciled.
            self.policy.receiver.acknowledge(Action::Reconcile, (&self.binding, &history))?;
            Action::Restore
        } else {
            Action::Begin
        };
        self.policy.receiver.acknowledge(
            action,
            Transition { binding: &self.binding, operation, sequence: history.rows + 1, history },
        )?;
        self.check_boundary(plan, authority, Purpose::Train, Boundary::Use)
    }

    pub(in crate::device) fn settle(
        &self,
        locked: &LockedJournal,
        operation: Operation,
        sequence: u64,
    ) -> Result<()> {
        // Accounting must reach the issuer even after withdrawal. Only the same open transition
        // can be settled, and an ambiguous acknowledgement never authorizes further work.
        let history = locked.journal.settled_history()?;
        self.policy.receiver.acknowledge(
            Action::Settle,
            Transition { binding: &self.binding, operation, sequence, history },
        )?;
        self.host_meter.clear_peak()
    }

    pub(in crate::device) fn host_meter(&self) -> Arc<HostMeter> {
        Arc::clone(&self.host_meter)
    }

    pub(in crate::device) fn budget(&self) -> Budget {
        let ceiling = self.policy.configuration.limits.ceiling;
        Budget {
            device_bytes: 0,
            host_bytes: self.budget.host_bytes.min(ceiling.host),
            ssd_bytes: self.budget.ssd_bytes.min(ceiling.storage),
            ..self.budget
        }
    }

    pub(in crate::device) fn invocation(&self) -> &str {
        &self.binding.invocation
    }

    pub(in crate::device) fn lineage(&self) -> &str {
        &self.binding.lineage
    }

    pub(in crate::device) fn expires_unix(&self) -> u64 {
        self.expires_unix
    }

    pub(in crate::device) fn failed(&self) {
        if !self.failed.swap(true, Ordering::AcqRel) {
            self.policy.failed(&self.binding);
        }
    }
}
