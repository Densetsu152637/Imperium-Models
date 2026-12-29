use std::time::Duration;

use burn::tensor::{Device, FloatDType};
use cursus_guard::{
    loss::DeviceLost,
    start::{GpuArgs, Load, Start, check_start, system_reader},
    training::{Guard, GuardConfig, GuardError},
};

use super::{Launch, RunIo, StopReason, Trainer};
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
        let launch = Launch {
            plan,
            authority,
            arm,
            capacity,
            resume: request.resume,
            fit,
            #[cfg(test)]
            accelerated: true,
        };
        let mut trainer = Self::open(launch, io, || {
            #[cfg(test)]
            super::accelerator::before_driver()?;
            let mut device = Device::cuda(0).autodiff();
            device
                .configure(FloatDType::F32)
                .map_err(|_| Error::Admission("device does not support f32"))?;
            Ok(device)
        })?;
        let wall_ms = plan.run().budget(arm).wall_ms;
        #[cfg(test)]
        super::accelerator::before_driver()?;
        trainer.guard = Some(Guard::new(GuardConfig {
            check_every: 1,
            step_budget_ms: Some(wall_ms as f64),
            warmup_ms: 0.0,
            total_timeout: Some(Duration::from_millis(wall_ms)),
            vram_cap: Some(cap),
            timing: true,
        }));
        Ok(trainer)
    }
}

pub(super) fn probe_start(limit: Option<u64>) -> Result<Start> {
    #[cfg(test)]
    super::accelerator::before_driver()?;
    let stock =
        GpuArgs { max_core_offset: Some(0), max_memory_offset: Some(0), ..GpuArgs::default() };
    check_start(system_reader().as_ref(), &stock, Load::Full, limit)
        .map_err(|error| start_refusal(&error))
}

fn start_refusal(message: &str) -> Error {
    if DeviceLost::from_message(message).is_some() {
        Error::Stop(StopReason::DeviceLost)
    } else {
        Error::Admission("device start guard refused")
    }
}

pub(super) fn check_guard<T>(result: std::result::Result<T, GuardError>) -> Result<T> {
    result.map_err(|error| match error {
        GuardError::Lost(_) => Error::Stop(StopReason::DeviceLost),
        GuardError::Stopped(_) => Error::Stop(StopReason::Resource),
    })
}
