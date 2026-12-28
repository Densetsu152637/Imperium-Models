use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    ledger::MemoryLedger,
    manifest::{ArmId, Budget, is_digest, sha256},
};

/// Backend named by the independent fit approval.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Cpu,
    Cuda,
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
    nonce: String,
}

impl FitInvocation<'_> {
    /// Reproducible fingerprint of this one invocation. A later attempt has a different nonce.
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

/// N-FIT-CHECK supplies the production policy, live facts and exclusive window.
pub trait FitCheck {
    /// Consume the independent approval for exactly this fingerprint.
    fn admit(&self, invocation: &FitInvocation<'_>) -> Result<FitApproval>;
}

/// This type is private and consumed once by the real backend constructor.
pub(crate) struct AdmittedFit {
    pub memory: MemoryLedger,
    pub expires: u64,
    #[cfg(feature = "cuda")]
    pub device_limit: u64,
}

pub(crate) fn recheck(
    plan: &Plan,
    authority: &dyn AuthorityProvider,
    purpose: Purpose,
    expires: u64,
) -> Result<()> {
    if expires <= plan.authorized_time(authority, purpose)? {
        return Err(Error::Admission("fit window expired"));
    }
    Ok(())
}

pub(crate) fn authorize_device(
    plan: &Plan,
    authority: &dyn AuthorityProvider,
    arm: ArmId,
    backend: Backend,
    request: &FitRequest<'_>,
    fit: Option<&dyn FitCheck>,
    write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
) -> Result<AdmittedFit> {
    plan.authorize(authority, request.purpose)?;
    let mut memory = MemoryLedger::calculate(plan.run().arm(arm), request.batch, request.tokens)?
        .with_input(
        plan.input_residency()?
            .checked_add(request.extra_host_bytes)
            .ok_or(Error::Invalid("operation residency overflow"))?,
    )?;
    if backend == Backend::Cpu {
        memory = memory.on_host()?;
    }
    write_ledger(&memory)?;
    let budget = plan.run().budget(arm);
    if request.invocation.trim().is_empty()
        || !memory.fits(budget)
        || (request.purpose == Purpose::Train
            && memory.step_write_reservation()? > budget.ssd_write_bytes)
        || (request.purpose == Purpose::Train
            && plan.training_shards().any(|index| {
                let range = plan.input().token_shards[index].range;
                (range.end - range.start) / 4 > request.tokens
            }))
    {
        return Err(Error::Admission("unbounded device request or insufficient budget"));
    }
    plan.authorize(authority, request.purpose)?;
    let invocation = FitInvocation {
        manifest_sha256: plan.digest(),
        arm,
        backend,
        budget,
        request,
        memory: &memory,
        nonce: fresh_nonce()?,
    };
    let approval = fit.ok_or(Error::Admission("device fit check is absent"))?.admit(&invocation)?;
    if !is_digest(&approval.fingerprint)
        || approval.fingerprint != invocation.fingerprint()?
        || approval.device_limit < memory.device_peak
        || approval.device_limit > budget.device_bytes
    {
        return Err(Error::Admission("device fit approval is mismatched or insufficient"));
    }
    recheck(plan, authority, request.purpose, approval.expires_unix)?;
    Ok(AdmittedFit {
        memory,
        expires: approval.expires_unix,
        #[cfg(feature = "cuda")]
        device_limit: approval.device_limit,
    })
}

fn fresh_nonce() -> Result<String> {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| Error::Admission("invalid invocation clock"))?;
    let mut current = COUNT.load(Ordering::Relaxed);
    let sequence = loop {
        let next =
            current.checked_add(1).ok_or(Error::Admission("invocation identity exhausted"))?;
        match COUNT.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(previous) => break previous,
            Err(observed) => current = observed,
        }
    };
    Ok(format!("{}-{}-{sequence}", std::process::id(), time.as_nanos()))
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
    authorize_device(plan, authority, arm, Backend::Cuda, request, fit, write_ledger)?;
    allocate()
}
