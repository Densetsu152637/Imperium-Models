use std::time::Duration;

use burn::tensor::Device;
#[cfg(not(test))]
use burn::tensor::FloatDType;
use cursus_guard::{
    loss::DeviceLost,
    training::{Guard, GuardConfig, GuardError},
};

use super::{Launch, RunIo, StopReason, Trainer, accelerator::probe_start};
use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    device::{Backend, DeviceAdmission, FitCheck, FitRequest, FitRoute, authorize_device},
    ledger::MemoryLedger,
    manifest::ArmId,
};

impl Trainer {
    /// Starts a CUDA session only through the same one-use independent fit hook, plus the physical
    /// start probe and training watchdog. A resumed session requires a fresh invocation.
    pub fn start_cuda(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        request: &FitRequest<'_>,
        fit: &dyn FitCheck,
        io: RunIo<'_>,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        if request.purpose != Purpose::Train
            || request.device_index != 0
            || request.tokens < plan.run().max_eval_positions
        {
            return Err(Error::Admission(
                "device, evaluation or resume request differs from its reviewed path",
            ));
        }
        let fit = authorize_device(
            DeviceAdmission {
                plan,
                authority,
                arm,
                backend: Backend::Cuda,
                request,
                fit: Some(fit),
                route: FitRoute::Train,
                trial_step: None,
                checkpoint: Some(io.checkpoint),
            },
            write_ledger,
        )?;
        let capacity = [request.batch, request.tokens];
        let cap = (|| {
            fit.check(plan, authority, Purpose::Train)?;
            let start = probe_start(Some(fit.device_limit))?;
            if start.warnings.iter().any(|warning| DeviceLost::from_message(warning).is_some()) {
                return Err(Error::Stop(StopReason::DeviceLost));
            }
            let cap = start
                .cap
                .filter(|cap| *cap >= fit.memory.device_peak && start.warnings.is_empty())
                .ok_or(Error::Admission("device clocks or remaining memory are not verified"))?;
            fit.check(plan, authority, Purpose::Train)?;
            Ok(cap)
        })()
        .inspect_err(|error| fit.failed(error))?;
        let launch = Launch { plan, authority, arm, capacity, resume: request.resume, fit };
        let mut trainer = Self::open(launch, io, make_device)?;
        let wall_ms = plan.run().budget(arm).wall_ms;
        trainer.guard = Some(make_guard(GuardConfig {
            check_every: 1,
            step_budget_ms: Some(wall_ms as f64),
            warmup_ms: 0.0,
            total_timeout: Some(Duration::from_millis(wall_ms)),
            vram_cap: Some(cap),
            timing: true,
        })?);
        Ok(trainer)
    }
}

#[cfg(not(test))]
fn make_device() -> Result<Device> {
    let mut device = Device::cuda(0).autodiff();
    device
        .configure(FloatDType::F32)
        .map_err(|_| Error::Admission("device does not support f32"))?;
    Ok(device)
}

#[cfg(test)]
fn make_device() -> Result<Device> {
    super::accelerator::before_driver(super::accelerator::Call::Runtime)?;
    Err(Error::Admission("native CUDA allocation is unavailable in trainer tests"))
}

#[cfg(not(test))]
fn make_guard(config: GuardConfig) -> Result<Guard> {
    Ok(Guard::new(config))
}

#[cfg(test)]
fn make_guard(_: GuardConfig) -> Result<Guard> {
    super::accelerator::before_driver(super::accelerator::Call::Guard)?;
    Err(Error::Admission("native CUDA watchdog is unavailable in trainer tests"))
}

#[cfg(test)]
pub(crate) fn runtime_control() -> Result<()> {
    make_device().map(std::mem::forget)
}

#[cfg(test)]
pub(crate) fn guard_control() -> Result<()> {
    make_guard(GuardConfig {
        check_every: 1,
        step_budget_ms: None,
        warmup_ms: 0.0,
        total_timeout: None,
        vram_cap: None,
        timing: false,
    })
    .map(std::mem::forget)
}

pub(super) fn check_guard<T>(result: std::result::Result<T, GuardError>) -> Result<T> {
    result.map_err(|error| match error {
        GuardError::Lost(_) => Error::Stop(StopReason::DeviceLost),
        GuardError::Stopped(_) => Error::Stop(StopReason::Resource),
    })
}
