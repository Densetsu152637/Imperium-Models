use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    checkpoint::LockedJournal,
    manifest::Budget,
    state::Operation,
};

use super::{
    ProbeObservation, ProbePhase,
    cpu::{CpuSession, HostMeter},
    legacy_session::LegacySession,
    policy::Boundary,
    trials::PhaseReceipt,
};

pub(crate) enum Session {
    Legacy(LegacySession),
    CpuOnly(CpuSession),
}

impl Session {
    pub(crate) fn check(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
    ) -> Result<()> {
        self.check_boundary(plan, authority, purpose, Boundary::Use)
    }

    pub(crate) fn check_update(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        step: u64,
    ) -> Result<()> {
        self.check_boundary(plan, authority, Purpose::Train, Boundary::Update { step })
    }

    pub(crate) fn check_boundary(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        boundary: Boundary,
    ) -> Result<()> {
        match self {
            Self::Legacy(session) => session.check_boundary(plan, authority, purpose, boundary),
            Self::CpuOnly(session) => session.check_boundary(plan, authority, purpose, boundary),
        }
    }

    pub(crate) fn approve_operation(
        &self,
        locked: &LockedJournal,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        operation: Operation,
    ) -> Result<()> {
        match self {
            Self::Legacy(session) => {
                session.permit(locked, plan, operation)?;
                if operation == Operation::Resume {
                    session.authorize_restore(locked, plan, authority)?;
                }
                Ok(())
            }
            Self::CpuOnly(session) => session.approve_operation(locked, plan, authority, operation),
        }
    }

    pub(crate) fn settle(
        &self,
        locked: &LockedJournal,
        operation: Operation,
        sequence: u64,
    ) -> Result<()> {
        match self {
            Self::Legacy(_) => Ok(()),
            Self::CpuOnly(session) => session.settle(locked, operation, sequence),
        }
    }

    pub(crate) fn cpu_host_meter(&self) -> Option<std::sync::Arc<HostMeter>> {
        match self {
            Self::Legacy(_) => None,
            Self::CpuOnly(session) => Some(session.host_meter()),
        }
    }

    pub(crate) fn cpu_invocation(&self) -> Option<&str> {
        match self {
            Self::Legacy(_) => None,
            Self::CpuOnly(session) => Some(session.invocation()),
        }
    }

    pub(crate) fn cpu_budget(&self) -> Option<Budget> {
        match self {
            Self::Legacy(_) => None,
            Self::CpuOnly(session) => Some(session.budget()),
        }
    }

    pub(crate) fn cpu_lineage(&self) -> Option<&str> {
        match self {
            Self::Legacy(_) => None,
            Self::CpuOnly(session) => Some(session.lineage()),
        }
    }

    pub(crate) fn failed(&self, error: &Error) {
        match self {
            Self::Legacy(session) => session.failed(error),
            Self::CpuOnly(session) => session.failed(),
        }
    }

    pub(super) fn expires_unix(&self) -> u64 {
        match self {
            Self::Legacy(session) => session.expires_unix(),
            Self::CpuOnly(session) => session.expires_unix(),
        }
    }

    #[cfg(test)]
    pub(crate) fn allocate(&self) -> Result<()> {
        match self {
            Self::Legacy(session) => session.allocate(),
            Self::CpuOnly(_) => {
                CPU_ALLOCATIONS.with(|count| count.set(count.get() + 1));
                Ok(())
            }
        }
    }

    fn probe_session(&self) -> Result<&LegacySession> {
        match self {
            Self::Legacy(session) => Ok(session),
            Self::CpuOnly(_) => Err(Error::Admission("dense CPU FIT cannot authorize a probe")),
        }
    }

    pub(super) fn probe(&self, phase: ProbePhase, remaining_ms: u64) -> Result<PhaseReceipt> {
        self.probe_session()?.probe(phase, remaining_ms)
    }

    pub(super) fn wall_budget_ms(&self) -> Result<u64> {
        Ok(self.probe_session()?.wall_budget_ms())
    }

    pub(super) fn complete_probe(&self, warmup_ms: u64, measured_ms: u64) -> Result<()> {
        self.probe_session()?.complete_probe(warmup_ms, measured_ms)
    }

    pub(super) fn verify_probe(&self, observation: ProbeObservation) -> Result<()> {
        self.probe_session()?.verify_probe(observation)
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static CPU_ALLOCATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
