use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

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

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Live {
    pub window: Window,
    pub observed_unix: u64,
    pub driver: Driver,
    pub clocks: Option<[i32; 2]>,
    pub available: Option<Bytes>,
    pub observed: Option<Bytes>,
    pub pressure: Option<Pressure>,
    pub required_spill: bool,
    pub exclusive: bool,
    pub monitored: bool,
    pub cancelled: bool,
    pub device_lost: bool,
    pub withdrawn: bool,
    pub update_allowed: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Binding {
    pub invocation: String,
    pub configuration: String,
    pub reference: String,
    pub grants: String,
    pub memory_policy: String,
    pub scoped_work: String,
    pub checked_input: String,
    pub manifest_sha256: String,
    pub executable_sha256: String,
    pub storage_sha256: Option<String>,
    pub window: Window,
    pub route: FitRoute,
    pub backend: Backend,
    pub wall_budget_ms: u64,
    pub trial_step: Option<TrialStep>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Permit {
    pub binding: Binding,
    pub expires_unix: u64,
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Boundary {
    Preflight,
    Use,
    Update { step: u64 },
}

pub(super) trait Monitor: Send + Sync {
    fn survey(&self, binding: &Binding, boundary: Boundary) -> Result<Live>;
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
    pub(super) fn from_policy(policy: Policy) -> Self {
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

    pub(super) fn refuse(&self, challenge: &str, route: FitRoute, error: &Error) {
        let _reported = self.0.monitor.journal(Audit {
            invocation: crate::manifest::sha256(challenge.as_bytes()),
            route,
            allowed: false,
            reason: Some(audit_reason(error)),
        });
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
        let journal = self.0.monitor.journal(Audit {
            invocation: fingerprint,
            route,
            allowed: result.is_ok(),
            reason: result.as_ref().err().map(audit_reason),
        });
        match (result, journal) {
            (Ok(session), Err(error)) => {
                session.failed(&error);
                Err(error)
            }
            (result, _) => result,
        }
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
            checked_input: now.checked_input,
            manifest_sha256: plan.digest().into(),
            executable_sha256: actual.driver.executable_sha256.clone(),
            storage_sha256: invocation.storage_sha256.clone(),
            scoped_work: canonical(&(
                &actual,
                invocation.request,
                invocation.budget,
                invocation.memory,
                peak,
            ))?,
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
            backend: invocation.backend,
            wall_budget_ms: invocation.budget.wall_ms,
            trial_step: invocation.trial_step.clone(),
        };
        policy.check_live(&binding, Boundary::Preflight, now.unix, peak, invocation.budget)?;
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
            stopped: AtomicBool::new(false),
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
    stopped: AtomicBool,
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

    fn check_boundary(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        boundary: Boundary,
    ) -> Result<()> {
        if self.stopped.load(Ordering::Acquire) {
            return Err(Error::Stop(StopReason::Cancelled));
        }
        let now = current(plan, authority, purpose)?;
        let mut last =
            self.last_unix.lock().map_err(|_| Error::Admission("fit clock unavailable"))?;
        if now.unix < *last || now.unix >= self.expires_unix || now.grants != self.binding.grants {
            return Err(Error::Admission("fit window, clock or grants changed"));
        }
        self.fit.0.check_live(&self.binding, boundary, now.unix, self.peak, self.budget)?;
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
        self.mark_failure(matches!(error, Error::Stop(StopReason::DeviceLost)));
    }

    fn mark_failure(&self, poison: bool) {
        if !self.stopped.swap(true, Ordering::AcqRel) {
            self.fit.0.monitor.failed(&self.binding, poison);
        }
    }

    pub(super) fn probe(&self, phase: ProbePhase) -> Result<ProbeObservation> {
        self.fit.0.monitor.probe(&self.binding, phase).inspect_err(|_| self.mark_failure(true))
    }

    #[cfg(test)]
    pub(crate) fn allocate(&self) -> Result<()> {
        self.fit.0.monitor.allocate()
    }

    pub(super) fn complete_probe(&self, warmup_ms: u64, measured_ms: u64) -> Result<()> {
        if warmup_ms.checked_add(measured_ms).is_none_or(|total| total > self.budget.wall_ms) {
            return Err(Error::Stop(StopReason::Wall));
        }
        self.fit.0.monitor.complete_probe(&self.binding)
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

    fn check_live(
        &self,
        binding: &Binding,
        boundary: Boundary,
        now: u64,
        peak: Bytes,
        budget: Budget,
    ) -> Result<()> {
        let observation = self.monitor.survey(binding, boundary)?;
        if observation.device_lost {
            return Err(Error::Stop(StopReason::DeviceLost));
        }
        if observation.cancelled {
            return Err(Error::Stop(StopReason::Cancelled));
        }
        if observation.withdrawn {
            return Err(Error::Admission("independent fit approval was withdrawn"));
        }
        if observation.required_spill {
            return Err(Error::Stop(StopReason::Resource));
        }
        let observed =
            observation.observed.ok_or(Error::Admission("live peak telemetry is absent"))?;
        if !observed.within(peak) {
            return Err(Error::Stop(StopReason::Resource));
        }
        if matches!(boundary, Boundary::Update { .. }) && !observation.update_allowed {
            return Err(Error::Admission("this optimizer update lacks independent permission"));
        }
        if !observation.monitored
            || !observation.exclusive
            || observation.driver != self.driver
            || observation.window != self.window
            || !is_digest(&self.window.lease_sha256)
            || !is_digest(&self.window.device_sha256)
            || self.window.generation == 0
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
    checked_input: String,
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
    Ok(Current {
        unix,
        grants: canonical(&grants)?,
        checked_input: snapshot.pins.checked_input_sha256.clone(),
    })
}

fn audit_reason(error: &Error) -> &'static str {
    match error {
        Error::Admission(reason) => reason,
        Error::Stop(StopReason::DeviceLost) => "device lost",
        Error::Stop(StopReason::Cancelled) => "cancelled",
        _ => "fit verification failed",
    }
}
