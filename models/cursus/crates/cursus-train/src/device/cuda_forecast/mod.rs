//! Conditional selected F32 CUDA resource forecasts. This module has no execution path.

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan},
    arms::SelectedInputs,
    ledger::evidence::SelectedAttemptLog,
    manifest::{ArmId, Budget, WeightMask},
    state::Operation,
};

use super::{VerifiedFit, resources::Bytes, schedule::ScheduleLimits};

mod capacity;
mod payload;
mod sampling;
mod scope;

pub use super::resources::{Bytes as CudaCapacityBytes, Pressure as CudaCapacityPressure};

/// Exact selected run and CPU reference cases from independently verified configuration.
/// The check takes a grant snapshot. Using this value later cannot renew that snapshot.
pub struct CheckedSelectedCase {
    plan: Plan,
    arm: ArmId,
    shape: [usize; 2],
    schedule: ScheduleLimits,
    ceiling: Bytes,
    reserve: Bytes,
    scope: SelectedCudaScope,
}

impl CheckedSelectedCase {
    /// Checks an already received FIT configuration and the exact presented selected inputs.
    /// Reads current input authority, but does not call the FIT transport or open a device or file.
    pub fn prepare(
        plan: &Plan,
        selection: SelectedInputs<'_>,
        authority: &dyn AuthorityProvider,
        fit: &VerifiedFit,
    ) -> Result<Self> {
        scope::prepare(plan, selection, authority, fit)
    }
}

/// Exact workload, approved limits and reference identities for which the forecast was computed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SelectedCudaScope {
    pub run_sha256: String,
    pub selection_sha256: String,
    pub grants_sha256: String,
    pub start_reference_sha256: String,
    pub resume_reference_sha256: Option<String>,
    pub arm: ArmId,
    pub mask: WeightMask,
    /// Padded lanes and positions, including the signed evaluation extent.
    pub shape: [usize; 2],
    pub accumulation: usize,
    pub budget: Budget,
}

/// Scenario inputs in bytes. An absent observation has no usable bound.
#[derive(Clone, Debug)]
pub struct CudaCapacityScenario {
    pub ceiling: CudaCapacityBytes,
    pub available: Option<CudaCapacityBytes>,
    pub reserve: CudaCapacityBytes,
    pub pressure: Option<CudaCapacityPressure>,
    pub backend: Option<CudaBackendBounds>,
    pub cumulative_write_limit: Option<u64>,
}

/// Additional concurrent allocation not in the shape inventory, including allocator,
/// driver, kernels, pinned pools and transfers still in flight after a failed attempt.
#[derive(Clone, Copy, Debug)]
pub struct CudaBackendBounds {
    pub residual: CudaCapacityBytes,
    pub floor: CudaCapacityBytes,
    pub requires_spill: bool,
}

/// Independent resources checked by a forecast.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CudaCapacityAxis {
    Device,
    Host,
    Storage,
    CumulativeWrites,
    Journal,
}

/// Invalid evidence and insufficient byte limits have distinct outcomes.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SelectedCudaForecastError {
    #[error(transparent)]
    Invalid(#[from] Error),
    #[error("{axis:?} needs {required} bytes, {limit} available")]
    Limit {
        axis: CudaCapacityAxis,
        required: u64,
        limit: u64,
        /// Step capacity for journal/write refusals. Subject to the other resource axes.
        max_additional_steps: Option<u64>,
    },
}

/// Phase-local shape payload before independent pressure, residual backend coverage and reserve.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SelectedCudaPhases {
    pub start: CudaCapacityBytes,
    pub backward: CudaCapacityBytes,
    pub update: CudaCapacityBytes,
    pub draft: Option<CudaDraftForecast>,
    pub evaluate: Option<CudaCapacityBytes>,
    pub capture_or_publish: CudaCapacityBytes,
    pub restore: Option<CudaCapacityBytes>,
}

/// Separate document replay and head rollout peaks. Work is a per-step upper bound from
/// the pinned training positions, including the full accumulation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaDraftForecast {
    pub frozen_target: CudaCapacityBytes,
    pub replay: CudaCapacityBytes,
    pub head_backward: CudaCapacityBytes,
    pub target_replay_macs: u128,
    pub head_forward_macs: u128,
    pub head_scores: u64,
}

/// Schedule reserved for the whole history, including one worst-case transient prepared row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaScheduleForecast {
    pub successful_steps: u64,
    pub failed_steps: u64,
    pub stages: u64,
    pub resumes: u64,
    pub evaluations: u64,
    pub captures: u64,
    pub exports: u64,
    pub settled_rows: u64,
    pub settled_operations: [(Operation, u64); 7],
    pub settled_steps: u64,
    pub settled_failed_steps: u64,
    pub settled_write_debit: u64,
    pub planned_journal_bytes: u64,
    pub journal_limit: u64,
    pub step_receipt_units: u64,
    pub frame_bytes: u64,
    pub cumulative_writes: u64,
    pub cumulative_write_limit: u64,
    /// Upper bound on remaining successful slots with all remaining failure and operation
    /// reservations held. An exhausted failure allowance can end execution earlier.
    pub max_additional_steps: u64,
}

/// Conditional, byte-only FIT report. Its results do not constitute execution authority.
#[derive(Debug)]
pub struct SelectedCudaForecast {
    pub revision: u32,
    pub scope: SelectedCudaScope,
    pub scenario: CudaCapacityScenario,
    pub settled_history_sha256: Option<String>,
    pub settled_frame_sha256: Option<String>,
    pub phases: SelectedCudaPhases,
    pub required: CudaCapacityBytes,
    pub limit: CudaCapacityBytes,
    pub headroom: CudaCapacityBytes,
    pub schedule: CudaScheduleForecast,
}

/// Forecast a fresh run with `None`, or the remaining reservation for a fresh Resume using
/// a separately read settled selected CPU history. The latter is sizing evidence only.
/// This function performs no authority, transport, clock, model, or checkpoint operations.
pub fn forecast_selected_cuda(
    case: &CheckedSelectedCase,
    scenario: &CudaCapacityScenario,
    history: Option<&SelectedAttemptLog>,
) -> std::result::Result<SelectedCudaForecast, SelectedCudaForecastError> {
    let bounds = capacity::Bounds::new(case, scenario)?;
    let frame = payload::frame_bytes(case)?;
    let schedule = capacity::schedule(case, history, bounds.write_limit, frame)?;
    sampling::check(case, history)?;
    let phases = payload::forecast(case, frame)?;
    let required = bounds.required(&phases)?;
    let headroom = bounds.check(required)?;
    Ok(SelectedCudaForecast {
        revision: 1,
        scope: case.scope.clone(),
        scenario: scenario.clone(),
        settled_history_sha256: history.map(|log| log.fingerprint().to_owned()),
        settled_frame_sha256: history.and_then(SelectedAttemptLog::frame_sha256).map(str::to_owned),
        phases,
        required,
        limit: bounds.limit,
        headroom,
        schedule,
    })
}
