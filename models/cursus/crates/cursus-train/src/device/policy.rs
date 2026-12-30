use std::sync::{Arc, Mutex, atomic::AtomicU8};

use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::{Authority, AuthorityProvider, Plan, Purpose},
    arms::{
        SelectedInputs,
        selected::{SelectionBinding, WORK_REVISION},
    },
    ledger::MemoryLedger,
    manifest::{ArmId, Budget, Stage, is_digest, sha256},
    state::StopReason,
};

use super::{
    Backend, FitInvocation, FitRequest, FitRoute, ProbePhase,
    cpu::CpuPolicy,
    legacy_session::{LegacySession, RestoreRequest},
    reference::{Driver, Reference, ReferenceSet, canonical},
    resources::{Bytes, Pressure, Workload},
    savings::{Method, Saving, check_savings},
    schedule::ScheduleLimits,
    session::Session,
    trials::{PhaseReceipt, TrialStep},
};

/// Opaque fit authority. Carries independent reference, issuance and monitoring together.
/// No production issuer is installed.
#[derive(Clone)]
pub struct VerifiedFit(Profile);

#[derive(Clone)]
enum Profile {
    Legacy(Arc<Policy>),
    CpuOnly(Arc<CpuPolicy>),
}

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
    pub selected: Option<SelectedApproval>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SelectedApproval {
    pub selection: SelectionBinding,
    pub grants_sha256: String,
    pub references_sha256: String,
}

impl SelectedApproval {
    pub(super) fn check_configuration(&self, selector: &str, references: &[u8]) -> Result<()> {
        if self.selection.version != 1
            || self.selection.selector != selector
            || !is_digest(&self.grants_sha256)
            || self.references_sha256 != sha256(references)
        {
            return Err(Error::Admission("selected FIT configuration pin differs"));
        }
        Ok(())
    }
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
    pub series_scope_sha256: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Permit {
    pub binding: Binding,
    pub expires_unix: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Boundary {
    Preflight,
    Use,
    Allocation,
    Sample,
    Publication,
    Update { step: u64 },
}

pub(super) trait Monitor: Send + Sync {
    fn survey(&self, binding: &Binding, boundary: Boundary) -> Result<Live>;
    fn consume(&self, binding: &Binding) -> Result<Permit>;
    fn restore(&self, _: &RestoreRequest<'_>) -> Result<()> {
        Err(Error::Admission("selected FIT restore authority is unavailable"))
    }
    fn journal(&self, result: Audit) -> Result<()>;
    fn failed(&self, binding: &Binding, poison: bool);
    fn probe(
        &self,
        binding: &Binding,
        phase: ProbePhase,
        remaining_ms: u64,
        expires_unix: u64,
    ) -> Result<PhaseReceipt>;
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

#[cfg(test)]
impl VerifiedFit {
    /// Exercise the receiver's own report deduplication, independently of the session latch.
    pub(super) fn submit_fixture_failure(&self, binding: &Binding, poison: bool) {
        if let Profile::Legacy(policy) = &self.0 {
            policy.monitor.failed(binding, poison);
        }
    }
}

impl VerifiedFit {
    pub(super) fn from_policy(policy: Policy) -> Self {
        Self(Profile::Legacy(Arc::new(policy)))
    }

    pub(super) fn cpu_only(policy: CpuPolicy) -> Self {
        Self(Profile::CpuOnly(Arc::new(policy)))
    }

    pub(super) fn legacy_policy(&self) -> Result<&Arc<Policy>> {
        match &self.0 {
            Profile::Legacy(policy) => Ok(policy),
            Profile::CpuOnly(_) => Err(Error::Admission("legacy FIT authority is absent")),
        }
    }

    pub(crate) fn check_selected_inputs(
        &self,
        plan: &Plan,
        inputs: &SelectedInputs<'_>,
    ) -> Result<()> {
        let Some(approval) = &self.legacy_policy()?.selected else {
            return Err(Error::Admission("independent selected FIT authority is absent"));
        };
        let pin = &approval.selection;
        if inputs.metadata_bytes()? >= plan.run().budget(pin.dense_arm).host_bytes
            || pin.version != 1
            || pin.selector != inputs.selector
            || pin.work_revision != WORK_REVISION
            || pin.run_sha256 != plan.digest()
            || pin.input_sha256 != plan.run().input_sha256
            || pin.evidence_sha256 != plan.run().evidence_sha256
            || pin.receipt_sha256 != plan.run().receipt_sha256
            || pin.checked_input_sha256 != plan.checked_input_sha256()
            || pin.preregistration_sha256 != sha256(inputs.preregistration)
            || pin.positions_sha256 != sha256(inputs.positions)
            || pin.arm_manifest_sha256 != sha256(inputs.arm_manifest)
            || pin.arm_spec_sha256 != sha256(inputs.arm_spec)
        {
            return Err(Error::Admission(
                "selected metadata differs from independent FIT approval",
            ));
        }
        Ok(())
    }

    pub(crate) fn check_selected_evidence(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
    ) -> Result<()> {
        let Some(approval) = &self.legacy_policy()?.selected else {
            return Err(Error::Admission("independent selected FIT authority is absent"));
        };
        if plan.selected.as_ref().is_none_or(|selected| selected.binding != approval.selection)
            || current(plan, authority, Purpose::Train)?.grants != approval.grants_sha256
        {
            return Err(Error::Admission("selected evidence identity or grant set differs"));
        }
        Ok(())
    }

    pub(super) fn ledger(
        &self,
        plan: &Plan,
        arm: ArmId,
        request: &FitRequest<'_>,
    ) -> Result<MemoryLedger> {
        let model = &plan.run().arm(arm).model;
        if let Profile::Legacy(policy) = &self.0
            && let Workload::Deployment { geometry, experts } = &policy.workload
        {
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
                geometry.conservative_cache(request.batch)?,
                workspace,
            );
        }
        MemoryLedger::calculate(plan.run().arm(arm), request.batch, request.tokens)
    }

    pub(super) fn refuse(&self, challenge: &str, route: FitRoute, error: &Error) {
        let Profile::Legacy(policy) = &self.0 else { return };
        let _reported = policy.monitor.journal(Audit {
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
        if let Profile::CpuOnly(policy) = &self.0 {
            return policy.admit(plan, authority, invocation).map(Session::CpuOnly);
        }
        let policy = self.legacy_policy()?;
        let fingerprint = invocation.fingerprint()?;
        let result = self.check_invocation(plan, authority, invocation, route, fingerprint.clone());
        let journal = policy.monitor.journal(Audit {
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
        let policy = self.legacy_policy()?;
        policy.verify_route(route, invocation)?;
        let actual =
            Reference::actual(plan, invocation, route, policy.driver.clone(), &policy.workload)?;
        let pin = policy.reference_pin(plan, invocation)?;
        let reference = ReferenceSet::verify(&policy.references, pin, &actual)?;
        let (observed_floor, overhead) =
            check_savings(&policy.savings, &policy.enabled, &actual.control_sha256, &reference)?;
        let now = current(plan, authority, invocation.request.purpose)?;
        if policy.selected.as_ref().is_some_and(|approval| approval.grants_sha256 != now.grants) {
            return Err(Error::Admission("selected grant set differs from independent approval"));
        }
        let mut peak = policy
            .workload
            .peak(invocation.memory, invocation.request.batch)?
            .maximum(observed_floor)
            .checked_add(overhead)?;
        if invocation.request.device_index != 0 {
            return Err(Error::Admission("device index is outside the verified window"));
        }
        if route == FitRoute::Train {
            policy.schedule.check(
                plan,
                invocation.arm,
                [invocation.request.batch, invocation.request.tokens],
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
        let earliest_unix = now.unix;
        let binding = policy.binding(invocation, &actual, reference, now, peak, fingerprint)?;
        let observation = policy.survey(&binding, Boundary::Preflight)?;
        let preflight = current(plan, authority, invocation.request.purpose)?;
        check_current(&binding, &preflight, earliest_unix, binding.window.ends_unix)?;
        policy.check_live(
            &observation,
            Boundary::Preflight,
            preflight.unix,
            peak,
            invocation.budget,
        )?;
        let permit = policy
            .monitor
            .consume(&binding)
            .inspect_err(|error| policy.monitor.failed(&binding, device_lost(error)))?;
        if permit.binding != binding
            || permit.expires_unix <= preflight.unix
            || permit.expires_unix > binding.window.ends_unix
        {
            policy.monitor.failed(&binding, false);
            return Err(Error::Admission("fit permit is stale or refers to another invocation"));
        }
        let session = LegacySession {
            policy: Arc::clone(policy),
            binding,
            peak,
            budget: invocation.budget,
            frame_write_bound: invocation.memory.save,
            expires_unix: permit.expires_unix,
            last_unix: Mutex::new(preflight.unix),
            failure_level: AtomicU8::new(0),
        };
        session
            .check(plan, authority, invocation.request.purpose)
            .inspect_err(|error| session.failed(error))?;
        Ok(Session::Legacy(session))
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

impl Policy {
    fn reference_pin<'a>(
        &'a self,
        plan: &'a Plan,
        invocation: &FitInvocation<'_>,
    ) -> Result<&'a str> {
        match (&self.selected, &plan.selected) {
            (None, None) => Ok(&plan.run().preregistration_sha256),
            (Some(approval), Some(selected))
                if approval.selection == selected.binding
                    && invocation.arm == selected.binding.dense_arm
                    && invocation.backend == Backend::Cpu
                    && invocation.route == FitRoute::Train =>
            {
                Ok(&approval.references_sha256)
            }
            _ => Err(Error::Admission("selected FIT route or artifact identity differs")),
        }
    }

    fn binding(
        &self,
        invocation: &FitInvocation<'_>,
        actual: &Reference,
        reference: String,
        now: Current,
        peak: Bytes,
        fingerprint: String,
    ) -> Result<Binding> {
        Ok(Binding {
            invocation: fingerprint,
            configuration: configuration(actual, &self.workload, &self.window)?,
            reference,
            grants: now.grants,
            checked_input: now.checked_input,
            manifest_sha256: invocation.manifest_sha256.into(),
            executable_sha256: actual.driver.executable_sha256.clone(),
            storage_sha256: invocation.storage_sha256.clone(),
            scoped_work: canonical(&(
                actual,
                invocation.request,
                invocation.budget,
                invocation.memory,
                peak,
            ))?,
            memory_policy: canonical(&(
                &self.workload,
                self.reserve,
                self.ceiling,
                self.schedule,
                &self.enabled,
                &self.savings,
            ))?,
            window: self.window.clone(),
            route: invocation.route,
            backend: invocation.backend,
            wall_budget_ms: invocation.budget.wall_ms,
            trial_step: invocation.trial_step.clone(),
            series_scope_sha256: invocation
                .trial_step
                .as_ref()
                .map(|step| {
                    canonical(&(
                        &step.series_sha256,
                        invocation.manifest_sha256,
                        invocation.arm,
                        invocation.backend,
                        &self.window.device_sha256,
                    ))
                })
                .transpose()?,
        })
    }

    fn verify_route(&self, route: FitRoute, invocation: &FitInvocation<'_>) -> Result<()> {
        if !matches!(
            (&self.workload, route),
            (Workload::Dense, FitRoute::Train | FitRoute::DenseProbe | FitRoute::NativeEvaluate)
                | (Workload::Sparse(_), FitRoute::SparseProbe)
                | (Workload::Deployment { .. }, FitRoute::DeploymentProbe)
        ) {
            return Err(Error::Admission("clearance does not cover this workload"));
        }
        if matches!(self.workload, Workload::Sparse(_)) && invocation.backend == Backend::Cpu {
            return Err(Error::Admission("CPU sparse probe residency is unsupported"));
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

    pub(super) fn survey(&self, binding: &Binding, boundary: Boundary) -> Result<Live> {
        let observation = self.monitor.survey(binding, boundary)?;
        if observation.device_lost {
            self.monitor.failed(binding, true);
            return Err(Error::Stop(StopReason::DeviceLost));
        }
        Ok(observation)
    }

    pub(super) fn check_live(
        &self,
        observation: &Live,
        boundary: Boundary,
        now: u64,
        peak: Bytes,
        budget: Budget,
    ) -> Result<()> {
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

pub(super) fn check_current(
    binding: &Binding,
    time: &Current,
    last: u64,
    expires: u64,
) -> Result<()> {
    if time.unix < last
        || time.unix >= expires
        || time.grants != binding.grants
        || time.checked_input != binding.checked_input
    {
        return Err(Error::Admission("fit window, clock or grants changed"));
    }
    Ok(())
}

fn device_lost(error: &Error) -> bool {
    matches!(error, Error::Stop(StopReason::DeviceLost))
}

pub(super) struct Current {
    pub(super) unix: u64,
    pub(super) grants: String,
    pub(super) checked_input: String,
}

pub(super) struct Snapshot<'a>(pub(super) Authority<'a>);

impl AuthorityProvider for Snapshot<'_> {
    fn current(&self) -> Result<Authority<'_>> {
        Ok(self.0)
    }
}

pub(super) fn current(
    plan: &Plan,
    provider: &dyn AuthorityProvider,
    purpose: Purpose,
) -> Result<Current> {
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
