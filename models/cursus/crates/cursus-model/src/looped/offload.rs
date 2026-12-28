//! Fixed-schedule inference with a primary trunk and an optional CPU vocabulary suffix.

mod health;
mod layout;
mod placement;
mod primary;
mod scoring;
mod staging;
mod worker;

#[cfg(test)]
mod tests;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use burn::tensor::{Device, Tensor};

use super::{LoopConfig, LoopError, LoopState, Schedule, StateSnapshot};
use health::{PrimaryHealth, PrimaryOwned};
use layout::Layout;
use primary::Primary;
use worker::{CpuWorker, Job, Ticket};

pub use layout::{OffloadFootprint, OffloadOptions, SplitExecution, VocabularyPlacement};

/// Failure from checkpoint placement or a fixed-schedule inference operation.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum OffloadError {
    /// Invalid checkpoint, schedule, token or request state.
    #[error(transparent)]
    Model(#[from] LoopError),
    /// An unsupported layout, device, precision or payload budget.
    #[error("invalid offload configuration: {0}")]
    Configuration(&'static str),
    /// Cancellation observed before committing the current token.
    #[error("inference cancelled")]
    Cancelled,
    /// The CPU worker could not be started.
    #[error("could not start CPU projection worker: {0}")]
    WorkerStart(String),
    /// The CPU worker stopped accepting work or delivering responses.
    #[error("CPU projection worker stopped")]
    WorkerStopped,
    /// The CPU reply failed request, shape, range or value validation.
    #[error("invalid CPU projection reply: {0}")]
    Reply(&'static str),
    /// A primary transfer failed with the primary device still available.
    #[error("primary transfer failed: {0}")]
    Transfer(String),
    /// The primary device or its execution context is terminal. The consumer must retire it.
    #[error("primary device lost: {0}")]
    DeviceLost(String),
    /// A primary operation panicked without reporting device loss. The model is terminal.
    #[error("primary inference worker panicked: {0}")]
    PrimaryPanicked(String),
}

/// Cumulative calls at the projection, transfer and commit boundaries.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct OffloadStats {
    /// Completed uploads of CPU-owned input embeddings.
    pub embedding_uploads: u64,
    /// Completed readbacks of normalized rows used by the CPU worker.
    pub hidden_downloads: u64,
    /// Primary vocabulary products produced.
    pub primary_projections: u64,
    /// CPU vocabulary products produced and received by the owner.
    pub cpu_projections: u64,
    /// Completed readbacks of primary logit rows.
    pub logit_downloads: u64,
    /// Ordered split rows successfully assembled.
    pub joins: u64,
    /// Successfully committed input positions.
    pub committed_tokens: u64,
}

/// Request-local primary state owned by a specific model and fixed schedule.
pub struct OffloadState {
    inner: PrimaryOwned<LoopState>,
}

impl OffloadState {
    /// Next absolute token position.
    pub fn position(&self) -> usize {
        self.inner.position()
    }

    /// Label of the request associated with this state.
    pub fn request(&self) -> u64 {
        self.inner.request()
    }
}

/// Complete immutable request snapshot sharing committed primary KV storage.
pub struct OffloadSnapshot {
    inner: PrimaryOwned<StateSnapshot>,
}

/// Inference-only model. Load, use and drop it on a single primary device owner thread.
/// The optional worker owns only CPU values and has one job outstanding at a time.
pub struct OffloadLm {
    primary: PrimaryOwned<Primary>,
    worker: Option<CpuWorker>,
    worker_stopped: bool,
    layout: Layout,
    health: PrimaryHealth,
    schedule: Schedule,
    footprint: OffloadFootprint,
    stats: OffloadStats,
    next_serial: u64,
    #[cfg(test)]
    hooks: tests::Hooks,
}

impl OffloadLm {
    /// Loads a stable, saved v1 checkpoint validated against the caller's exact configuration.
    /// The caller supplies Flex staging and an already configured Flex or CUDA primary device.
    pub fn load_checkpoint(
        path: &Path,
        config: &LoopConfig,
        options: OffloadOptions,
        flex_staging: &Device,
        primary: &Device,
    ) -> Result<Self, OffloadError> {
        Self::load(
            path,
            config,
            options,
            flex_staging,
            primary,
            #[cfg(test)]
            tests::Hooks::default(),
        )
    }

    fn load(
        path: &Path,
        config: &LoopConfig,
        options: OffloadOptions,
        flex_staging: &Device,
        primary: &Device,
        #[cfg(test)] hooks: tests::Hooks,
    ) -> Result<Self, OffloadError> {
        let health = PrimaryHealth::default();
        let placed = placement::load(
            path,
            config,
            options,
            flex_staging,
            primary,
            &health,
            #[cfg(test)]
            &hooks,
        )?;
        let worker = if placed.layout.execution.is_some() {
            Some(CpuWorker::start(
                placed.suffix,
                placed.layout,
                #[cfg(test)]
                hooks.clone(),
            )?)
        } else {
            None
        };
        Ok(Self {
            primary: placed.primary,
            worker,
            worker_stopped: false,
            layout: placed.layout,
            health,
            schedule: options.schedule,
            footprint: placed.footprint,
            stats: OffloadStats::default(),
            next_serial: 0,
            #[cfg(test)]
            hooks,
        })
    }

    /// Exact checkpoint configuration.
    pub fn config(&self) -> &LoopConfig {
        &self.primary.config
    }

    /// Checked model payload and explicit buffers, excluding backend workspace and KV.
    pub fn footprint(&self) -> OffloadFootprint {
        self.footprint
    }

    /// Actual operation counters for this instance.
    pub fn stats(&self) -> OffloadStats {
        self.stats
    }

    /// Start an empty bounded request on the primary device.
    pub fn new_state(
        &self,
        request: u64,
        max_positions: usize,
    ) -> Result<OffloadState, OffloadError> {
        self.check_live()?;
        let state = self.primary.new_state(request, max_positions)?;
        Ok(OffloadState { inner: PrimaryOwned::new(state, &self.health) })
    }

    /// Share the currently committed rows in a restorable snapshot.
    pub fn snapshot(&self, state: &OffloadState) -> Result<OffloadSnapshot, OffloadError> {
        self.check_state(state)?;
        Ok(OffloadSnapshot { inner: PrimaryOwned::new(state.inner.snapshot(), &self.health) })
    }

    /// Restore a snapshot from this model and request lineage.
    pub fn restore(
        &self,
        state: &mut OffloadState,
        snapshot: &OffloadSnapshot,
    ) -> Result<(), OffloadError> {
        self.check_state(state)?;
        Ok(state.inner.restore(&snapshot.inner)?)
    }

    /// Start a fresh request in the same state slot and invalidate its previous snapshots.
    pub fn reset(&self, state: &mut OffloadState, request: u64) -> Result<(), OffloadError> {
        self.check_state(state)?;
        state.inner.reset(request);
        Ok(())
    }

    fn check_live(&self) -> Result<(), OffloadError> {
        self.health.check()?;
        if self.worker_stopped {
            return Err(OffloadError::WorkerStopped);
        }
        Ok(())
    }

    fn check_state(&self, state: &OffloadState) -> Result<(), OffloadError> {
        self.check_live()?;
        self.primary.check_state(&state.inner)
    }

    fn ticket(&mut self, state: &OffloadState) -> Result<Ticket, OffloadError> {
        let serial = self.next_serial;
        self.next_serial = serial.checked_add(1).ok_or(LoopError::Bounds)?;
        Ok(Ticket {
            serial,
            request: state.request(),
            position: state.position(),
            schedule: self.schedule,
        })
    }

    fn embedding(
        &mut self,
        token: usize,
        ticket: Ticket,
        cancel: &AtomicBool,
    ) -> Result<Tensor<3>, OffloadError> {
        if token < self.layout.first_cpu_id {
            return self.health.run(|| Ok(self.primary.embed(token)));
        }
        let worker = self.worker.as_mut().ok_or(OffloadError::WorkerStopped)?;
        worker.begin(ticket, Job::Lookup(token))?;
        let row = worker.finish(&mut self.stats)?;
        check_cancel(cancel)?;
        let input = self.health.run(|| Ok(self.primary.upload_embedding(row, self.layout)))?;
        let input = PrimaryOwned::new(input, &self.health);
        self.health.sync(&self.primary.device)?;
        self.primary.check_row_tensor(&input, self.layout.width, self.layout.dtype.into())?;
        self.stats.embedding_uploads = self.stats.embedding_uploads.saturating_add(1);
        Ok(input.into_inner())
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), OffloadError> {
    if cancel.load(Ordering::Acquire) {
        return Err(OffloadError::Cancelled);
    }
    Ok(())
}
