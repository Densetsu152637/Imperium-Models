use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    ledger::MemoryLedger,
    manifest::{ArmId, Budget, sha256},
};

mod cpu;
mod cuda_forecast;
mod legacy_session;
mod policy;
mod receiver;
mod reference;
mod resources;
mod savings;
mod schedule;
mod session;
mod trials;

#[cfg(test)]
mod tests;

pub use cuda_forecast::{
    CheckedSelectedCase, CudaBackendBounds, CudaCapacityAxis, CudaCapacityBytes,
    CudaCapacityPressure, CudaCapacityScenario, CudaDraftForecast, CudaScheduleForecast,
    SelectedCudaForecast, SelectedCudaForecastError, SelectedCudaPhases, SelectedCudaScope,
    forecast_selected_cuda,
};
pub use policy::VerifiedFit;
pub use receiver::{FitReply, FitTransport};
pub use resources::DEPLOYMENT_DEVICE_BYTES;
pub use trials::{ProbeObservation, ProbePhase, ProbeShape, ProbeVerdict, TrialPlan};

/// Backend named by the independent fit approval.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Cpu,
    Cuda,
}

/// This fit permission is separate from the input partition grant.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FitRoute {
    Train,
    DenseProbe,
    SparseProbe,
    DeploymentProbe,
    NativeEvaluate,
}

/// Shape and caller correlation for one run or restart.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct FitRequest<'a> {
    pub invocation: &'a str,
    pub device_index: usize,
    pub batch: usize,
    pub tokens: usize,
    pub resume: bool,
    pub purpose: Purpose,
    pub extra_host_bytes: u64,
}

/// A process-generated invocation identity plus the immutable work and peak envelope.
#[derive(Serialize)]
pub struct FitInvocation<'a> {
    pub manifest_sha256: &'a str,
    pub arm: ArmId,
    pub backend: Backend,
    pub budget: Budget,
    pub request: &'a FitRequest<'a>,
    pub memory: &'a MemoryLedger,
    route: FitRoute,
    trial_step: Option<trials::TrialStep>,
    storage_sha256: Option<String>,
    nonce: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    selection_sha256: Option<&'a str>,
}

impl FitInvocation<'_> {
    /// Fingerprint of this invocation. A later attempt has a different nonce.
    pub fn fingerprint(&self) -> Result<String> {
        Ok(sha256(&serde_json::to_vec(self)?))
    }
}

/// An affirmative authorization bound to a single, fresh invocation fingerprint.
pub struct FitApproval {
    pub fingerprint: String,
    pub expires_unix: u64,
    pub device_limit: u64,
}

/// Presents independent fit verification. Legacy callbacks are usable by synthetic unit tests.
pub trait FitCheck {
    /// Legacy baseline fixture hook, unavailable for production authorization.
    fn admit(&self, invocation: &FitInvocation<'_>) -> Result<FitApproval>;

    /// Opaque verifier obtained independently of the proposed run.
    fn verified_fit(&self) -> Option<&VerifiedFit> {
        None
    }
}

impl FitCheck for VerifiedFit {
    fn admit(&self, _: &FitInvocation<'_>) -> Result<FitApproval> {
        Err(Error::Admission("the legacy fit callback cannot issue signed approval"))
    }

    fn verified_fit(&self) -> Option<&VerifiedFit> {
        Some(self)
    }
}

pub(crate) struct AdmittedFit {
    pub memory: MemoryLedger,
    pub storage: Option<std::path::PathBuf>,
    expires: u64,
    pub session: Option<FitSession>,
    #[cfg(feature = "cuda")]
    pub device_limit: u64,
}

impl AdmittedFit {
    pub(crate) fn check(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
    ) -> Result<()> {
        check_session(plan, authority, purpose, self.expires, self.session.as_ref())
    }

    pub(crate) fn check_at(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        boundary: FitBoundary,
    ) -> Result<()> {
        if let Some(session) = &self.session {
            session.check_boundary(plan, authority, purpose, boundary)
        } else {
            self.check(plan, authority, purpose)
        }
    }

    pub(crate) fn failed(&self, error: &Error) {
        if let Some(session) = &self.session {
            session.failed(error);
        }
    }

    pub(crate) fn expiry(&self) -> u64 {
        self.expires
    }
}

pub(crate) fn check_session(
    plan: &Plan,
    authority: &dyn AuthorityProvider,
    purpose: Purpose,
    expires: u64,
    session: Option<&FitSession>,
) -> Result<()> {
    if let Some(session) = session {
        return session.check(plan, authority, purpose);
    }
    if expires <= plan.authorized_time(authority, purpose)? {
        return Err(Error::Admission("fit window expired"));
    }
    Ok(())
}

pub(crate) use cpu::HostMeter as CpuHostMeter;
pub(crate) use policy::Boundary as FitBoundary;
pub(crate) use session::Session as FitSession;

pub(crate) struct DeviceAdmission<'a> {
    pub plan: &'a Plan,
    pub authority: &'a dyn AuthorityProvider,
    pub arm: ArmId,
    pub backend: Backend,
    pub request: &'a FitRequest<'a>,
    pub fit: Option<&'a dyn FitCheck>,
    pub route: FitRoute,
    pub trial_step: Option<trials::TrialStep>,
    pub checkpoint: Option<&'a Path>,
}

pub(crate) fn authorize_device(
    admission: DeviceAdmission<'_>,
    write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
) -> Result<AdmittedFit> {
    let DeviceAdmission { plan, authority, arm, request, fit, route, .. } = admission;
    // Preserve input-grant refusal and its diagnostics before invoking any verifier or writer.
    plan.authorize(authority, request.purpose)?;
    let verified = fit.and_then(|candidate| candidate.verified_fit());
    if verified.is_none() && (plan.selected.is_some() || !legacy_fixture(plan, route)) {
        return Err(Error::Admission("independent live fit authority is unavailable"));
    }
    let nonce = receiver::fresh_challenge()?;
    let memory = build_ledger(&admission, verified).inspect_err(|error| {
        if let Some(verifier) = verified {
            verifier.refuse(&nonce, route, error);
        }
    })?;
    let budget = plan.run().budget(arm);
    if verified.is_none() {
        write_ledger(&memory)?;
        return finish_admission(admission, &memory, budget, verified, nonce);
    }
    let admitted = finish_admission(admission, &memory, budget, verified, nonce)?;
    let settled =
        write_ledger(&memory).and_then(|()| admitted.check(plan, authority, request.purpose));
    if let Err(error) = settled {
        if let Some(session) = &admitted.session {
            session.failed(&error);
        }
        return Err(error);
    }
    Ok(admitted)
}

fn finish_admission(
    admission: DeviceAdmission<'_>,
    memory: &MemoryLedger,
    budget: Budget,
    verified: Option<&VerifiedFit>,
    nonce: String,
) -> Result<AdmittedFit> {
    let DeviceAdmission {
        plan,
        authority,
        arm,
        backend,
        request,
        fit,
        route,
        ref trial_step,
        checkpoint,
    } = admission;
    if request.invocation.trim().is_empty()
        || (route != FitRoute::DeploymentProbe && !memory.fits(budget))
    {
        let error = Error::Admission("unbounded device request or insufficient budget");
        if let Some(verifier) = verified {
            verifier.refuse(&nonce, route, &error);
        }
        return Err(error);
    }
    let storage =
        checkpoint.map(crate::trainer::storage_path).transpose().inspect_err(|error| {
            if let Some(verifier) = verified {
                verifier.refuse(&nonce, route, error);
            }
        })?;
    let invocation = FitInvocation {
        manifest_sha256: plan.digest(),
        arm,
        backend,
        budget,
        request,
        memory,
        route,
        trial_step: trial_step.clone(),
        storage_sha256: storage.as_ref().map(|path| sha256(path.as_os_str().as_encoded_bytes())),
        nonce,
        selection_sha256: plan.selected.as_ref().map(|selected| selected.digest.as_str()),
    };
    let (expires, session) = if let Some(verified) = verified {
        let session = verified.admit(plan, authority, &invocation, route)?;
        (session.expires_unix(), Some(session))
    } else {
        (legacy_admit(&admission, fit, &invocation)?, None)
    };
    Ok(AdmittedFit {
        memory: memory.clone(),
        storage,
        expires,
        session,
        #[cfg(feature = "cuda")]
        device_limit: budget.device_bytes,
    })
}

fn build_ledger(
    admission: &DeviceAdmission<'_>,
    verified: Option<&VerifiedFit>,
) -> Result<MemoryLedger> {
    let DeviceAdmission { plan, arm, request, backend, route, .. } = admission;
    if *route == FitRoute::Train
        && (request.tokens < plan.run().max_eval_positions
            || plan.training_shards().any(|index| {
                let range = plan.input().token_shards[index].range;
                (range.end - range.start) / 4 > request.tokens
            }))
    {
        return Err(Error::Admission("request is smaller than its reviewed workload"));
    }
    let mut memory = match verified {
        Some(verified) => verified.ledger(plan, *arm, request)?,
        None => MemoryLedger::calculate(plan.run().arm(*arm), request.batch, request.tokens)?,
    };
    memory = memory.with_input(
        plan.input_residency()?
            .checked_add(request.extra_host_bytes)
            .ok_or(Error::Invalid("operation residency overflow"))?,
    )?;
    if *backend == Backend::Cpu {
        memory = memory.on_host()?;
    }
    if let Some(selected) = &plan.selected {
        if *backend != Backend::Cpu || *route != FitRoute::Train {
            return Err(Error::Admission("selected execution requires the reviewed CPU route"));
        }
        memory = selected.cpu_ledger(plan, memory, [request.batch, request.tokens])?;
    }
    if verified.is_some() {
        memory = memory.with_fit_transients()?;
    }
    Ok(memory)
}

fn legacy_fixture(plan: &Plan, route: FitRoute) -> bool {
    cfg!(test)
        && plan.run().stage == crate::manifest::Stage::Synthetic
        && matches!(route, FitRoute::Train | FitRoute::NativeEvaluate)
}

#[cfg(test)]
fn legacy_admit(
    admission: &DeviceAdmission<'_>,
    fit: Option<&dyn FitCheck>,
    invocation: &FitInvocation<'_>,
) -> Result<u64> {
    let DeviceAdmission { plan, authority, request, .. } = admission;
    let memory = invocation.memory;
    if request.purpose == Purpose::Train
        && memory.step_write_reservation()? > invocation.budget.ssd_write_bytes
    {
        return Err(Error::Admission("unbounded device request or insufficient budget"));
    }
    plan.authorize(*authority, request.purpose)?;
    let approval = fit.ok_or(Error::Admission("device fit check is absent"))?.admit(invocation)?;
    if approval.fingerprint != invocation.fingerprint()?
        || approval.device_limit < memory.device_peak
        || approval.device_limit > invocation.budget.device_bytes
    {
        return Err(Error::Admission("device fit approval is mismatched or insufficient"));
    }
    check_session(plan, *authority, request.purpose, approval.expires_unix, None)?;
    Ok(approval.expires_unix)
}

#[cfg(not(test))]
fn legacy_admit(
    _: &DeviceAdmission<'_>,
    _: Option<&dyn FitCheck>,
    _: &FitInvocation<'_>,
) -> Result<u64> {
    Err(Error::Admission("independent live fit authority is unavailable"))
}

#[cfg(test)]
pub(crate) fn prepare_device<T>(
    plan: &Plan,
    authority: &dyn AuthorityProvider,
    arm: ArmId,
    request: &FitRequest<'_>,
    fit: Option<&dyn FitCheck>,
    write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    allocate: impl FnOnce() -> Result<T>,
) -> Result<T> {
    authorize_device(
        DeviceAdmission {
            plan,
            authority,
            arm,
            backend: Backend::Cuda,
            request,
            fit,
            route: FitRoute::Train,
            trial_step: None,
            checkpoint: None,
        },
        write_ledger,
    )?;
    allocate()
}
