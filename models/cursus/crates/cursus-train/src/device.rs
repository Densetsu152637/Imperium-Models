use serde::Serialize;

#[cfg(any(test, feature = "cuda"))]
use crate::{
    Error,
    admission::{AuthorityProvider, Plan, Purpose},
    manifest::is_digest,
};

use crate::{
    Result,
    ledger::MemoryLedger,
    manifest::{ArmId, Budget, sha256},
};

/// The fit checker validates a fresh invocation, workload and the independently authorized window.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct FitRequest<'a> {
    pub invocation: &'a str,
    pub device_index: usize,
    pub batch: usize,
    pub tokens: usize,
    pub resume: bool,
}

#[derive(Serialize)]
pub struct FitInvocation<'a> {
    pub manifest_sha256: &'a str,
    pub arm: ArmId,
    pub budget: Budget,
    pub request: &'a FitRequest<'a>,
    pub memory: &'a MemoryLedger,
}

impl FitInvocation<'_> {
    pub fn fingerprint(&self) -> Result<String> {
        Ok(sha256(&serde_json::to_vec(self)?))
    }
}

/// The independent fit checker must bind approval to this exact invocation.
pub struct FitApproval {
    pub fingerprint: String,
    pub expires_unix: u64,
    pub device_limit: u64,
}

pub trait FitCheck {
    fn admit(&self, invocation: &FitInvocation<'_>) -> Result<FitApproval>;
}

/// Writes the full ledger before invoking the single affirmative admission hook. No
/// device probe or allocation runs when authority, budget, peaks or fit approval is absent.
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
    authorize_device(plan, authority, arm, request, fit, write_ledger)?;
    allocate()
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn authorize_device(
    plan: &Plan,
    authority: &dyn AuthorityProvider,
    arm: ArmId,
    request: &FitRequest<'_>,
    fit: Option<&dyn FitCheck>,
    write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
) -> Result<(MemoryLedger, FitApproval)> {
    plan.authorize(authority, Purpose::Train)?;
    let memory = MemoryLedger::calculate(plan.run().arm(arm), request.batch, request.tokens)?
        .with_input(plan.input_residency()?)?;
    write_ledger(&memory)?;
    let budget = plan.run().budget(arm);
    if request.invocation.trim().is_empty() || !memory.fits(budget) {
        return Err(Error::Admission("unbounded device request or insufficient budget"));
    }
    let invocation =
        FitInvocation { manifest_sha256: plan.digest(), arm, budget, request, memory: &memory };
    let approval = fit.ok_or(Error::Admission("device fit check is absent"))?.admit(&invocation)?;
    if !is_digest(&approval.fingerprint)
        || approval.fingerprint != invocation.fingerprint()?
        || approval.expires_unix <= authority.current()?.time(plan.run().stage)?
        || approval.device_limit < memory.device_peak
        || approval.device_limit > budget.device_bytes
    {
        return Err(Error::Admission("device fit approval is stale, mismatched or insufficient"));
    }
    Ok((memory, approval))
}
