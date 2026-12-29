//! Checkpoint-backed software validation of mixed placement. Compiled only in server tests.

mod reservation;
mod session;
mod tests;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use burn::tensor::Device;
use cursus_model::looped::LoopError;
use cursus_model::looped::offload::{
    OffloadError, OffloadFootprint, OffloadLm, OffloadOptions, OffloadStats, VocabularyPlacement,
};

use super::lifecycle_control::active as lifecycle_fault;
use crate::app::{LoadError, Plan, load_vocab};
use crate::model_config::ModelConfig;

use super::worker::{WorkError, WorkerOwner, make_run};
use super::{
    DeviceChoice, DeviceGuard, Engine, EngineError, GenRequest, GenStats, ModelInfo, Stopped,
    Vocab, aborted,
};
use reservation::{Limits, QUEUE_LIMIT, Reservation};
use session::Runtime;

/// The harness binds an entire private engine to one trust scope before it serves requests.
#[derive(Clone, Copy)]
enum CacheScope {
    Untrusted,
    Trusted { reuse: bool },
}

impl CacheScope {
    fn can_reuse(self) -> bool {
        matches!(self, Self::Trusted { reuse: true })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    attempt: u64,
    lineage: u64,
    position: usize,
    token: u32,
    phase: Phase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Disposition {
    Dropped,
    Quarantined,
}

/// Server-owned operation and retirement observations. Library completion is opaque here.
trait Observe: Send + Sync {
    fn placed(&self, _footprint: OffloadFootprint) {}

    fn submitted(&self, _step: Step, _cancel: &AtomicBool) -> Result<(), OffloadError> {
        Ok(())
    }

    fn completed(&self, _step: Step, _row: Option<&[f32]>, _stats: OffloadStats) {}

    fn sampled(&self, _attempt: u64, _position: usize, _row: &[f32]) {}

    fn queued_payload(&self, _len: usize, _capacity: usize) {}

    fn runtime_dropped(&self) {}

    fn published(&self, _attempt: u64) {}

    fn retired(&self, _disposition: Disposition) {}
}

struct Lifetime {
    observe: Arc<dyn Observe>,
    disposition: Disposition,
}

impl Drop for Lifetime {
    fn drop(&mut self) {
        if self.disposition != Disposition::Quarantined || !lifecycle_fault("omit-retirement") {
            self.observe.retired(self.disposition);
        }
    }
}

struct Owner {
    // Drop the actual model and its host worker before acknowledging a healthy retirement.
    runtime: Runtime,
    info: ModelInfo,
    vocab: Arc<Vocab>,
    lifetime: Lifetime,
}

fn load_flex(
    plan: Plan,
    placement: VocabularyPlacement,
    limits: Limits,
    scope: CacheScope,
    guard: DeviceGuard,
    observe: Arc<dyn Observe>,
) -> Result<(Engine, Reservation), LoadError> {
    if plan.device != DeviceChoice::Cpu {
        return Err(EngineError::Unsupported("validation requires a Flex primary".into()).into());
    }
    let scope = if matches!(scope, CacheScope::Untrusted) && lifecycle_fault("untrusted-reuse") {
        CacheScope::Trusted { reuse: true }
    } else {
        scope
    };
    let (mut reservation, mut options) =
        Reservation::admit(&plan, placement, limits, scope.can_reuse())?;
    let checkpoint = plan.weights.as_deref().expect("admission checked the checkpoint");
    // The private fixture owns this file for the whole run. The public model loader
    // takes a path and independently verifies the header and the loaded footprint.
    let metadata = std::fs::File::open(checkpoint)
        .and_then(|file| file.metadata())
        .map_err(|error| LoadError::Setup(format!("cannot inspect the checkpoint: {error}")))?;
    if !metadata.is_file() {
        return Err(LoadError::Setup("the checkpoint must be a file".into()));
    }
    reservation.charge_checkpoint(&mut options, metadata.len(), limits)?;
    let vocab = Arc::new(load_vocab(&plan)?);
    let engine = Engine::spawn_worker(1, vocab, Some(QUEUE_LIMIT), move |vocab| {
        Owner::place(plan, Loading { options, reservation, scope }, vocab, guard, observe)
    })?;
    Ok((engine, reservation))
}

struct Loading {
    options: OffloadOptions,
    reservation: Reservation,
    scope: CacheScope,
}

impl Owner {
    fn place(
        plan: Plan,
        load: Loading,
        vocab: Arc<Vocab>,
        guard: DeviceGuard,
        observe: Arc<dyn Observe>,
    ) -> Result<Self, EngineError> {
        let ModelConfig::Looped { config, .. } = &plan.config else {
            unreachable!("admission checked the architecture");
        };
        let path = plan.weights.as_deref().expect("admission checked the checkpoint");
        let device = super::make_device(DeviceChoice::Cpu, plan.dtype)?;
        let model =
            OffloadLm::load_checkpoint(path, config, load.options, &Device::flex(), &device)
                .map_err(setup_error)?;
        let footprint = model.footprint();
        observe.placed(footprint);
        load.reservation.check_footprint(footprint)?;
        let info = ModelInfo {
            arch: "looped",
            params: config.weights()?.unique,
            ctx: plan.ctx,
            cache_bytes: load.reservation.kv,
            dtype: "f32".into(),
            device: "cpu".into(),
            vocab_size: config.vocab,
            unit: 1,
        };
        let runtime = Runtime::new(model, device, guard, plan.ctx, load.scope, observe.clone());
        let mut owner = Self {
            runtime,
            info,
            vocab,
            lifetime: Lifetime { observe, disposition: Disposition::Dropped },
        };
        // A server guard can report loss without changing the library's private health latch.
        let checked = cursus_guard::loss::catch_device_loss(|| owner.runtime.check_pool())
            .unwrap_or_else(|lost| Err(lost.into()));
        match checked {
            Ok(()) => Ok(owner),
            Err(error) => {
                if matches!(error, EngineError::DeviceLost(_)) {
                    owner.quarantine();
                }
                Err(error)
            }
        }
    }
}

impl WorkerOwner for Owner {
    const SKIP_CANCELLED_AT_DEQUEUE: bool = true;

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn generate(
        &mut self,
        request: GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenStats, WorkError> {
        if cancel.load(Ordering::Acquire) {
            if lifecycle_fault("cancelled-queued-guard") {
                self.runtime.sync()?;
            }
            return Ok(aborted(request.prompt.len()));
        }
        self.lifetime.observe.queued_payload(request.prompt.len(), request.prompt.capacity());
        self.runtime.check_pool()?;
        let (prompt, mut run) = make_run(request, self.vocab.ids, cancel, on_token);
        let observer = self.lifetime.observe.as_ref();
        match self.runtime.chat(&prompt, &mut run, observer) {
            Ok(stats) => {
                let published_early = stats.cached_tokens > 0 && lifecycle_fault("publish-early");
                if published_early {
                    self.runtime.publish(observer);
                }
                if !cancel.load(Ordering::Acquire) {
                    // Between model completion and cache publication, preserve terminal
                    // ownership if the server's own guard discovers loss.
                    self.runtime.sync()?;
                }
                if cancel.load(Ordering::Acquire) {
                    self.runtime.discard().map_err(runtime_error)?;
                    return Ok(GenStats {
                        completion_tokens: run.emitted,
                        ..aborted(prompt.len())
                    });
                }
                if !published_early {
                    self.runtime.publish(observer);
                }
                Ok(stats)
            }
            Err(OffloadError::Cancelled) => {
                self.runtime.discard().map_err(runtime_error)?;
                Ok(GenStats { completion_tokens: run.emitted, ..aborted(prompt.len()) })
            }
            Err(error) => {
                let error = runtime_error(error);
                if matches!(error, WorkError::Retry(_)) {
                    self.runtime.discard().map_err(runtime_error)?;
                }
                Err(error)
            }
        }
    }

    fn quarantine(self) {
        let Self { runtime, mut lifetime, .. } = self;
        // This also retains any internal CPU worker still owned by the library. The library
        // exposes no host-only teardown following loss observed by an external guard.
        if lifecycle_fault("drop-after-loss") {
            drop(runtime);
        } else {
            std::mem::forget(runtime);
        }
        lifetime.disposition = Disposition::Quarantined;
    }
}

fn setup_error(error: OffloadError) -> EngineError {
    match runtime_error(error) {
        WorkError::Retry(error) => error,
        WorkError::Stop(stopped) => stopped.error(),
    }
}

fn runtime_error(error: OffloadError) -> WorkError {
    match error {
        OffloadError::DeviceLost(reason) => {
            WorkError::Stop(Stopped::Lost(cursus_guard::loss::DeviceLost::from_sync(reason)))
        }
        OffloadError::PrimaryPanicked(message) => WorkError::Stop(Stopped::Panicked(message)),
        OffloadError::WorkerStopped if lifecycle_fault("worker-retry") => {
            WorkError::Retry(Stopped::ProjectionWorkerUnavailable.error())
        }
        OffloadError::WorkerStopped => WorkError::Stop(Stopped::ProjectionWorkerUnavailable),
        OffloadError::Model(error) => EngineError::from(error).into(),
        other => EngineError::Device(other.to_string()).into(),
    }
}
