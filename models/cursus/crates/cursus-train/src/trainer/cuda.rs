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
    admission::{AuthorityProvider, Plan},
    checkpoint::{Checkpoint, unfinished_cost},
    device::{FitCheck, FitRequest, authorize_device},
    ledger::MemoryLedger,
    manifest::ArmId,
};

impl Trainer {
    /// Starts CUDA only with fresh independent fit approval, a written ledger and verified
    /// stock-clock and memory telemetry. Resume reuses this same boundary.
    pub fn start_cuda(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        request: &FitRequest<'_>,
        fit: Option<&dyn FitCheck>,
        checkpoint: Option<&Path>,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        if request.resume != checkpoint.is_some() || request.device_index != 0 {
            return Err(Error::Admission(
                "device or resume request differs from its reviewed path",
            ));
        }
        let (memory, approval) =
            authorize_device(plan, authority, arm, request, fit, write_ledger)?;
        let path = checkpoint;
        let checkpoint =
            path.map(|path| Checkpoint::read_bound(path, Some((plan, arm)))).transpose()?;
        let pending_cost = match (path, &checkpoint) {
            (Some(path), Some(checkpoint)) => {
                unfinished_cost(path, plan, arm, checkpoint.header.state.step.saturating_add(1))?
            }
            _ => Default::default(),
        };
        let args =
            GpuArgs { max_core_offset: Some(0), max_memory_offset: Some(0), ..GpuArgs::default() };
        let start =
            check_start(system_reader().as_ref(), &args, Load::Full, Some(approval.device_limit))
                .map_err(|_| Error::Admission("device start guard refused"))?;
        let cap = start
            .cap
            .filter(|cap| *cap >= memory.device_peak && start.warnings.is_empty())
            .ok_or(Error::Admission("device clocks or remaining memory are not verified"))?;
        let mut device = Device::cuda(0).autodiff();
        device
            .configure(FloatDType::F32)
            .map_err(|_| Error::Admission("device does not support f32"))?;
        let mut trainer =
            Self::make(plan, arm, [request.batch, request.tokens], memory, device, checkpoint)?;
        trainer.uncommitted_cost = pending_cost;
        trainer.fit_expires_unix = Some(approval.expires_unix);
        trainer.guard = Some(Guard::new(GuardConfig {
            check_every: 1,
            step_budget_ms: Some(plan.run().budget(arm).wall_ms as f64),
            warmup_ms: 0.0,
            total_timeout: Some(Duration::from_millis(plan.run().budget(arm).wall_ms)),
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
