//! Token-ordered delayed feedback and a single correction on an untied dense decoder.
//!
//! Both arms tap the tail residual before normalization. The lead is their common stem.
//! Feedback enters after the stem through a lower-rank, bias-free map with a clipped
//! expansion. The delayed arm uses the prior committed token's compact projection.
//! The correction arm uses this token's provisional tail residual and replays the suffix
//! once against the same committed prefix. Only the final pass reaches the vocabulary head.
//!
//! Ordered prefill and training use the same graph. Burn tracks tensors across tokens,
//! layers and the two correction passes according to the caller's device and input
//! parameters. Starting a new request drops the previous request's cache and summary.
//! Inference borrows the backbone and applies fixed feedback weights.

mod execute;
#[cfg(test)]
mod fixture;
#[cfg(test)]
mod gradient;
#[cfg(test)]
mod oracle;
mod state;
mod training;
mod work;

use std::sync::Arc;

use burn::tensor::Tensor;

use super::{CachedToken, LoopError, LoopLm, MiddleWeights, TokenTrace};

#[cfg(test)]
use super::LoopConfig;

pub use state::{FeedbackSnapshot, FeedbackState};
pub use work::TokenWork;

/// Bias-free compression and expansion matrices, in input-major order.
#[derive(Debug)]
pub struct FeedbackWeights {
    /// Compresses the tail residual, with shape (width, bottleneck).
    pub down: Tensor<2>,
    /// Expands back to the lead residual, with shape (bottleneck, width).
    pub up: Tensor<2>,
}

impl FeedbackWeights {
    fn bottleneck(&self) -> usize {
        self.down.dims()[1]
    }

    fn validate(&self, model: &LoopLm) -> Result<(), FeedbackError> {
        let width = model.config().width;
        let bottleneck = self.bottleneck();
        let reference = model.embedding_weight();
        if bottleneck == 0
            || bottleneck >= width
            || self.down.dims() != [width, bottleneck]
            || self.up.dims() != [bottleneck, width]
            || [&self.down, &self.up].into_iter().any(|weights| {
                weights.device() != reference.device()
                    || weights.dtype() != reference.dtype()
                    || !is_finite(weights)
            })
        {
            return Err(FeedbackError::Weights);
        }
        Ok(())
    }

    fn compress(&self, tail: &Tensor<3>) -> Result<Tensor<3>, FeedbackError> {
        checked_projection(tail.clone().matmul(self.down.clone().unsqueeze_dim(0)))
    }

    fn expand(&self, summary: Tensor<3>) -> Result<Tensor<3>, FeedbackError> {
        let projected = checked_projection(summary.matmul(self.up.clone().unsqueeze_dim(0)))?;
        Ok(projected.clamp(-1.0, 1.0))
    }
}

fn is_finite<const D: usize>(tensor: &Tensor<D>) -> bool {
    tensor.clone().is_finite().all().into_data().iter::<bool>().all(|finite| finite)
}

fn checked_projection(output: Tensor<3>) -> Result<Tensor<3>, FeedbackError> {
    if !is_finite(&output) {
        return Err(FeedbackError::NonFiniteProjection);
    }
    Ok(output)
}

/// Selects one execution schedule for the lifetime of the reference and its states.
#[derive(Debug)]
pub enum FeedbackMode {
    /// Ordinary untied streaming at full depth, with no sidecar or extra applications.
    Disabled,
    /// Use a compact summary of the preceding committed token. Reset starts with zero carry.
    Delayed(FeedbackWeights),
    /// Recompute once using a correction from this token's provisional tail residual.
    SingleCorrection(FeedbackWeights),
}

impl FeedbackMode {
    fn delayed_bottleneck(&self) -> Option<usize> {
        match self {
            Self::Delayed(weights) => Some(weights.bottleneck()),
            Self::Disabled | Self::SingleCorrection(_) => None,
        }
    }
}

/// Invalid feedback configuration, causal source, or transaction.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FeedbackError {
    /// Underlying dense decoder validation.
    #[error(transparent)]
    Loop(#[from] LoopError),
    /// The reference arms use one distinct block per logical depth.
    #[error("feedback requires an untied dense decoder")]
    UntiedRequired,
    /// Projection geometry, device, dtype or matrix entries are invalid.
    #[error("feedback requires finite, compatible down and up matrices")]
    Weights,
    /// A compression or pre-clip expansion produced a nonfinite value.
    #[error("feedback projection produced a nonfinite value")]
    NonFiniteProjection,
    /// State or snapshot belongs to a different reference.
    #[error("feedback state belongs to a different reference")]
    ForeignState,
    /// A summary is missing or did not come from the immediately preceding committed token.
    #[error("invalid delayed summary at next position {0}")]
    Summary(usize),
    /// The staged output no longer extends the branch revision that issued it.
    #[error("feedback stage does not extend the current branch revision")]
    StaleStage,
    /// A cache row does not belong to the recorded final application in its slot.
    #[error("feedback cache row has invalid final provenance at position {0}")]
    RowOrigin(usize),
}

/// Retained matched-work feedback treatments.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FeedbackControl {
    Inject,
    ZeroInjection,
    NormMatchedShallow,
    ComputeAndDiscard,
}

/// Immutable borrow of the backbone with one independent feedback policy.
#[derive(Debug)]
pub struct Feedback<'model> {
    model: &'model LoopLm,
    mode: FeedbackMode,
    control: Option<FeedbackControl>,
    owner: Arc<()>,
}

impl<'model> Feedback<'model> {
    /// Binds a feedback policy and frozen map to an untied backbone.
    ///
    /// Active policies perform one Boolean readback per matrix to validate finite weights.
    pub fn new(model: &'model LoopLm, mode: FeedbackMode) -> Result<Self, FeedbackError> {
        if model.config().middle_weights != MiddleWeights::Untied {
            return Err(FeedbackError::UntiedRequired);
        }
        match &mode {
            FeedbackMode::Disabled => {}
            FeedbackMode::Delayed(weights) | FeedbackMode::SingleCorrection(weights) => {
                weights.validate(model)?;
            }
        }
        Ok(Self { model, mode, control: None, owner: Arc::new(()) })
    }

    /// Binds matched controls to the active feedback schedule. All compute the primary injection.
    pub fn with_control(mut self, control: FeedbackControl) -> Result<Self, FeedbackError> {
        if matches!(self.mode, FeedbackMode::Disabled) {
            return Err(FeedbackError::Weights);
        }
        self.control = Some(control);
        self.owner = Arc::new(());
        Ok(self)
    }

    /// Starts a segment with scoped cache and sidecar reads.
    pub fn new_segment_state(
        &self,
        request: u64,
        segment: usize,
        max_positions: usize,
    ) -> Result<FeedbackState, FeedbackError> {
        Ok(FeedbackState::new(
            Arc::clone(&self.owner),
            self.model.new_segment_state(request, segment, max_positions)?,
            self.mode.delayed_bottleneck(),
        ))
    }

    /// Starts an independent request with an absolute position bound.
    pub fn new_state(
        &self,
        request: u64,
        max_positions: usize,
    ) -> Result<FeedbackState, FeedbackError> {
        Ok(FeedbackState::new(
            Arc::clone(&self.owner),
            self.model.new_segment_state(request, 0, max_positions)?,
            self.mode.delayed_bottleneck(),
        ))
    }

    /// Evaluates a token without changing the branch or exposing logits.
    ///
    /// Dropping the returned stage cancels the work. A fork, reset, restore or later
    /// commit cannot use a stage prepared against the previous branch revision.
    pub fn stage(&self, state: &FeedbackState, token: usize) -> Result<StagedToken, FeedbackError> {
        self.check_state(state)?;
        state.prefix.check_room(1)?;
        self.model.config().check_token(token)?;
        self.evaluate(state, token)
    }

    /// Publishes the final token and optional delayed summary together, then yields its logits.
    pub fn commit(
        &self,
        state: &mut FeedbackState,
        staged: StagedToken,
    ) -> Result<FeedbackOutput, FeedbackError> {
        self.check_state(state)?;
        if !Arc::ptr_eq(&state.revision, &staged.expected) {
            return Err(FeedbackError::StaleStage);
        }
        state.commit(staged.cached, staged.summary);
        Ok(staged.output)
    }

    /// Stages and commits one token.
    pub fn step(
        &self,
        state: &mut FeedbackState,
        token: usize,
    ) -> Result<FeedbackOutput, FeedbackError> {
        let staged = self.stage(state, token)?;
        self.commit(state, staged)
    }

    /// Processes a chunk in token order. Validation errors leave the original state intact.
    pub fn prefill(
        &self,
        state: &mut FeedbackState,
        tokens: &[usize],
    ) -> Result<Vec<FeedbackOutput>, FeedbackError> {
        self.check_state(state)?;
        state.prefix.check_room(tokens.len())?;
        for &token in tokens {
            self.model.config().check_token(token)?;
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut branch = state.fork();
        let output =
            tokens.iter().map(|&token| self.step(&mut branch, token)).collect::<Result<_, _>>()?;
        *state = branch;
        Ok(output)
    }

    fn check_state(&self, state: &FeedbackState) -> Result<(), FeedbackError> {
        if !Arc::ptr_eq(&self.owner, &state.owner) {
            return Err(FeedbackError::ForeignState);
        }
        Ok(state.prefix.check_model(self.model)?)
    }
}

/// A staged token whose logits and cache are accessible upon commit.
pub struct StagedToken {
    expected: Arc<()>,
    cached: CachedToken,
    summary: Option<state::DelayedSummary>,
    output: FeedbackOutput,
}

/// Final output and actual executed tensor extents for a committed token.
#[derive(Debug)]
pub struct FeedbackOutput {
    /// The ordinary trace for the final rows, ending with the sole vocabulary readout.
    pub trace: TokenTrace,
    /// Work and payload counters for all executed applications.
    pub work: TokenWork,
}
