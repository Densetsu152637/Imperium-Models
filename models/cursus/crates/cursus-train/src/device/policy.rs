use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::{Authority, AuthorityProvider, Plan, Purpose},
    checkpoint::LockedJournal,
    ledger::MemoryLedger,
    manifest::{ArmId, Budget, Stage, is_digest},
    state::{Operation, StopReason},
};

use super::{
    Backend, FitInvocation, FitRequest, FitRoute, ProbeObservation, ProbePhase,
    reference::{Driver, Reference, ReferenceSet, canonical},
    resources::{Bytes, Pressure, Workload},
    savings::{Method, Saving, check_savings},
    schedule::ScheduleLimits,
    trials::TrialStep,
};

/// Opaque fit authority. Carries independent reference, issuance and monitoring together.
/// No production issuer is installed.
#[derive(Clone)]
pub struct VerifiedFit(Arc<Policy>);

pub(super) struct Policy {
    pub references: Vec<u8>,
    pub driver: Driver,
    pub workload: Workload,
    pub reserve: Bytes,
    pub ceiling: Bytes,
    pub window: Window,
    pub schedule: ScheduleLimits,
    pub savings: Vec<Saving>,
    pub enabled: Vec<Method>,
    pub monitor: Arc<dyn Monitor>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Window {
    pub lease_sha256: String,
    pub device_sha256: String,
    pub starts_unix: u64,
    pub ends_unix: u64,
    pub generation: u64,
}

#[derive(Clone, Debug)]
pub(super) struct Live {
    pub window: Window,
    pub observed_unix: u64,
    pub clocks: Option<[i32; 2]>,
    pub available: Option<Bytes>,
    pub pressure: Option<Pressure>,
    pub exclusive: bool,
    pub monitored: bool,
    pub cancelled: bool,
    pub device_lost: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(super) struct Binding {
    pub invocation: String,
    pub configuration: String,
    pub reference: String,
    pub grants: String,
    pub memory_policy: String,
    pub window: Window,
    pub route: FitRoute,
    pub trial_step: Option<TrialStep>,
}

pub(super) struct Permit {
    pub binding: Binding,
    pub expires_unix: u64,
}

pub(super) trait Monitor: Send + Sync {
    fn survey(&self) -> Result<Live>;
    fn consume(&self, binding: &Binding) -> Result<Permit>;
    fn journal(&self, result: Audit) -> Result<()>;
    fn failed(&self, binding: &Binding, poison: bool);
    fn probe(&self, binding: &Binding, phase: ProbePhase) -> Result<ProbeObservation>;
    fn complete_probe(&self, binding: &Binding) -> Result<()>;
    #[cfg(test)]
    fn allocate(&self) -> Result<()>;
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Audit {
    pub invocation: String,
    pub route: FitRoute,
    pub allowed: bool,
    pub reason: Option<&'static str>,
}

impl VerifiedFit {
    #[cfg(test)]
    pub(super) fn fixture(policy: Policy) -> Self {
        Self(Arc::new(policy))
    }

    pub(super) fn ledger(
        &self,
        plan: &Plan,
        arm: ArmId,
        request: &FitRequest<'_>,
    ) -> Result<MemoryLedger> {
        let model = &plan.run().arm(arm).model;
        if let Workload::Deployment { geometry, experts } = &self.0.workload {
            if geometry.logical_depth != (model.middle_passes + 2) as u64
                || geometry.kv_heads != model.kv_heads as u64
                || geometry.head_width != model.head_dim as u64
                || !matches!(geometry.element_bytes, 2 | 4)
            {
                return Err(Error::Admission("deployment cache geometry differs from model"));
            }
            let weights = geometry
                .shared_weights
                .checked_add(experts.active_bytes(request.batch)?)
                .ok_or(Error::Admission("deployment expert residency overflow"))?;
            let workspace = geometry
                .workspace
                .checked_add(geometry.internal_state)
                .ok_or(Error::Admission("deployment internal residency overflow"))?;
            return MemoryLedger::deployment(
                weights,
                geometry.cache_bytes(request.batch)?,
                workspace,
            );
        }
        MemoryLedger::calculate(plan.run().arm(arm), request.batch, request.tokens)
    }

    pub(super) fn admit(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        invocation: &FitInvocation<'_>,
        route: FitRoute,
    ) -> Result<Session> {
        let fingerprint = invocation.fingerprint()?;
        let result = self.check_invocation(plan, authority, invocation, route, fingerprint.clone());
        self.0.monitor.journal(Audit {
            invocation: fingerprint,
            route,
            allowed: result.is_ok(),
            reason: result.as_ref().err().map(audit_reason),
        })?;
        result
    }

    fn check_invocation(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        invocation: &FitInvocation<'_>,
        route: FitRoute,
        fingerprint: String,
    ) -> Result<Session> {
        let policy = &self.0;
        policy.verify_route(route, invocation)?;
        let actual =
            Reference::actual(plan, invocation, route, policy.driver.clone(), &policy.workload)?;
        let reference =
            ReferenceSet::verify(&policy.references, &plan.run().preregistration_sha256, &actual)?;
        check_savings(&policy.savings, &policy.enabled, &actual.control_sha256)?;
        let now = current(plan, authority, invocation.request.purpose)?;
        let mut peak = policy.workload.peak(invocation.memory, invocation.request.batch)?;
        if invocation.request.device_index != 0 {
            return Err(Error::Admission("device index is outside the verified window"));
        }
        if route == FitRoute::Train {
            policy.schedule.check(
                plan,
                invocation.request.batch,
                invocation.memory,
                invocation.budget,
            )?;
            let outputs = policy
                .schedule
                .exports
                .checked_mul(invocation.memory.save)
                .ok_or(Error::Admission("unbounded retained export files"))?;
            peak = peak.checked_add(Bytes { storage: outputs, ..Bytes::default() })?;
        }
        let binding = Binding {
            invocation: fingerprint,
            configuration: configuration(&actual, &policy.workload, &policy.window)?,
            reference,
            grants: now.grants,
            memory_policy: canonical(&(
                &policy.workload,
                policy.reserve,
                policy.ceiling,
                policy.schedule,
                &policy.enabled,
                &policy.savings,
            ))?,
            window: policy.window.clone(),
            route,
            trial_step: invocation.trial_step.clone(),
        };
        policy.check_live(now.unix, peak, invocation.budget)?;
        let permit = policy.monitor.consume(&binding)?;
        if permit.binding != binding
            || permit.expires_unix <= now.unix
            || permit.expires_unix > binding.window.ends_unix
        {
            return Err(Error::Admission("fit permit is stale or refers to another invocation"));
        }
        let session = Session {
            fit: self.clone(),
            binding,
            peak,
            budget: invocation.budget,
            expires_unix: permit.expires_unix,
            last_unix: Mutex::new(now.unix),
        };
        session.check(plan, authority, invocation.request.purpose)?;
        Ok(session)
    }
}

fn configuration(actual: &Reference, work: &Workload, window: &Window) -> Result<String> {
    // Keep failed configurations comparable across nonces, repeated case names, and replacement
    // windows. A new grant, case or clock alone must never retry the same failed device shape.
    canonical(&(
        &actual.arm_sha256,
        actual.backend,
        &window.device_sha256,
        actual.batch,
        actual.tokens,
        work,
    ))
}

pub(crate) struct Session {
    fit: VerifiedFit,
    binding: Binding,
    peak: Bytes,
    budget: Budget,
    expires_unix: u64,
    last_unix: Mutex<u64>,
}

impl Session {
    pub(crate) fn check(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
    ) -> Result<()> {
        let now = current(plan, authority, purpose)?;
        let mut last =
            self.last_unix.lock().map_err(|_| Error::Admission("fit clock unavailable"))?;
        if now.unix < *last || now.unix >= self.expires_unix || now.grants != self.binding.grants {
            return Err(Error::Admission("fit window, clock or grants changed"));
        }
        self.fit.0.check_live(now.unix, self.peak, self.budget)?;
        *last = now.unix;
        Ok(())
    }

    pub(crate) fn permit(
        &self,
        locked: &LockedJournal,
        plan: &Plan,
        next: Operation,
    ) -> Result<()> {
        self.fit.0.schedule.permit(locked, plan, next)
    }

    pub(crate) fn failed(&self, error: &Error) {
        self.fit
            .0
            .monitor
            .failed(&self.binding, matches!(error, Error::Stop(StopReason::DeviceLost)));
    }

    pub(super) fn probe(&self, phase: ProbePhase) -> Result<ProbeObservation> {
        self.fit.0.monitor.probe(&self.binding, phase)
    }

    #[cfg(test)]
    pub(crate) fn allocate(&self) -> Result<()> {
        self.fit.0.monitor.allocate()
    }

    pub(super) fn complete_probe(&self) -> Result<()> {
        self.fit.0.monitor.complete_probe(&self.binding)
    }

    pub(super) fn verify_probe(&self, measured: ProbeObservation) -> Result<()> {
        let observed = Bytes {
            device: measured.device_peak,
            host: measured.host_peak,
            storage: measured.storage_peak,
        };
        if measured.spilled || measured.elapsed_ms == 0 || !observed.within(self.peak) {
            return Err(Error::Stop(StopReason::Resource));
        }
        Ok(())
    }

    pub(super) fn expires_unix(&self) -> u64 {
        self.expires_unix
    }
}

impl Policy {
    fn verify_route(&self, route: FitRoute, invocation: &FitInvocation<'_>) -> Result<()> {
        if !matches!(
            (&self.workload, route),
            (Workload::Dense, FitRoute::Train | FitRoute::DenseProbe | FitRoute::NativeEvaluate)
                | (Workload::Sparse(_), FitRoute::SparseProbe)
                | (Workload::Deployment { .. }, FitRoute::DeploymentProbe)
        ) {
            return Err(Error::Admission("clearance does not cover this workload"));
        }
        if let Workload::Deployment { geometry, .. } = &self.workload
            && (geometry.prompt_tokens.checked_add(geometry.answer_tokens)
                != Some(invocation.request.tokens)
                || invocation.backend != Backend::Cuda)
        {
            return Err(Error::Admission("deployment prompt and answer shape differ"));
        }
        Ok(())
    }

    fn check_live(&self, now: u64, peak: Bytes, budget: Budget) -> Result<()> {
        let observation = self.monitor.survey()?;
        if observation.device_lost {
            return Err(Error::Stop(StopReason::DeviceLost));
        }
        if observation.cancelled {
            return Err(Error::Stop(StopReason::Cancelled));
        }
        if !observation.monitored
            || !observation.exclusive
            || observation.window != self.window
            || !is_digest(&self.window.lease_sha256)
            || !is_digest(&self.window.device_sha256)
            || now >= self.window.ends_unix
            || observation.observed_unix < self.window.starts_unix
            || observation.observed_unix > now
            || now - observation.observed_unix > 2
            || observation.clocks != Some([0, 0])
        {
            return Err(Error::Admission(
                "live exclusive window, clock or monitoring is unverified",
            ));
        }
        let ceiling = if matches!(self.workload, Workload::Deployment { .. }) {
            self.ceiling
        } else {
            self.ceiling.minimum(Bytes::budget(budget))
        };
        self.workload.check(
            peak,
            self.reserve,
            ceiling,
            observation.available.ok_or(Error::Admission("live reserve telemetry is absent"))?,
            observation
                .pressure
                .as_ref()
                .ok_or(Error::Admission("simultaneous pressure is unknown"))?,
        )
    }
}

struct Current {
    unix: u64,
    grants: String,
}

struct Snapshot<'a>(Authority<'a>);

impl AuthorityProvider for Snapshot<'_> {
    fn current(&self) -> Result<Authority<'_>> {
        Ok(self.0)
    }
}

fn current(plan: &Plan, provider: &dyn AuthorityProvider, purpose: Purpose) -> Result<Current> {
    let snapshot = provider.current()?;
    let unix = plan.authorized_time(&Snapshot(snapshot), purpose)?;
    if plan.run().stage != Stage::Synthetic {
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| Error::Admission("invalid local fit clock"))?
            .as_secs();
        if snapshot.now_unix.abs_diff(wall) > 2 {
            return Err(Error::Admission("independent authorization clock differs"));
        }
    }
    let mut grants: Vec<_> = snapshot.grants.iter().map(|grant| grant.expected_sha256).collect();
    grants.sort_unstable();
    Ok(Current { unix, grants: canonical(&grants)? })
}

fn audit_reason(error: &Error) -> &'static str {
    match error {
        Error::Admission(reason) => reason,
        Error::Stop(StopReason::DeviceLost) => "device lost",
        Error::Stop(StopReason::Cancelled) => "cancelled",
        _ => "fit verification failed",
    }
}
