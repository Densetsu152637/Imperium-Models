use std::path::Path;
use std::time::Duration;

use burn::tensor::{Device, FloatDType};
use cursus_guard::{
    start::{GpuArgs, Load, check_start, system_reader},
    training::{Guard, GuardConfig, GuardError},
};

use super::{StopReason, Trainer};
use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    device::{Backend, FitCheck, FitRequest, authorize_device, recheck},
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
        path: Option<&Path>,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        if request.purpose != Purpose::Train
            || request.resume != path.is_some()
            || request.device_index != 0
            || request.tokens < plan.run().max_eval_positions
        {
            return Err(Error::Admission(
                "device, evaluation or resume request differs from its reviewed path",
            ));
        }
        let fit = authorize_device(
            plan,
            authority,
            arm,
            Backend::Cuda,
            request,
            Some(fit),
            write_ledger,
        )?;
        let capacity = [request.batch, request.tokens];
        let checkpoint = Self::load_resume(plan, authority, arm, capacity, path, fit.expires)?;
        recheck(plan, authority, Purpose::Train, fit.expires)?;
        let stock =
            GpuArgs { max_core_offset: Some(0), max_memory_offset: Some(0), ..GpuArgs::default() };
        let start =
            check_start(system_reader().as_ref(), &stock, Load::Full, Some(fit.device_limit))
                .map_err(|_| Error::Admission("device start guard refused"))?;
        let cap = start
            .cap
            .filter(|cap| *cap >= fit.memory.device_peak && start.warnings.is_empty())
            .ok_or(Error::Admission("device clocks or remaining memory are not verified"))?;
        recheck(plan, authority, Purpose::Train, fit.expires)?;
        let created = cursus_guard::loss::catch_device_loss(|| {
            let mut device = Device::cuda(0).autodiff();
            device
                .configure(FloatDType::F32)
                .map_err(|_| Error::Admission("device does not support f32"))?;
            recheck(plan, authority, Purpose::Train, fit.expires)?;
            Self::make(plan, authority, arm, capacity, fit, device, checkpoint)
        })
        .map_err(|_| Error::Stop(StopReason::DeviceLost))?;
        let mut trainer = created?;
        let wall_ms = plan.run().budget(arm).wall_ms;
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

pub(super) fn check_guard<T>(result: std::result::Result<T, GuardError>) -> Result<T> {
    result.map_err(|error| match error {
        GuardError::Lost(_) => Error::Stop(StopReason::DeviceLost),
        GuardError::Stopped(_) => Error::Stop(StopReason::Resource),
    })
}
