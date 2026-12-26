//! Feedback-free depth mixing on the dense reference decoder.
//!
//! At block `j`, the query and residual use its ordinary input. When enabled and
//! `j > 0`, the key and value use a blend of that input and the ordinary input
//! captured before block `j - 1` at the same position. Earlier positions contribute
//! only their projected rows at the corresponding block. Each arm owns its caches.

pub mod comparison;
mod mixer;
mod sequence;
mod stream;

use std::ops::RangeInclusive;
use std::sync::Arc;

use burn::tensor::Tensor;

use super::block::DenseBlock;
use super::{Depth, LoopError, LoopLm};

pub use mixer::{MixWork, TrainingSourceRetention};
pub use sequence::MixSequence;
pub use stream::{MixSnapshot, MixState, MixToken};

/// Selection for the K/V input of each fixed-depth block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MixMode {
    /// Use the ordinary attention projection.
    Disabled,
    /// Select only the current block input, reusing the ordinary projection.
    Identity,
    /// Select the current and previous block inputs with equal weight.
    PreviousAndCurrent,
    /// Blend adjacent inputs with a deterministic per-position sigmoid gate.
    Gated,
}

/// Actual block-input selection for a logical application, shared by every position.
#[derive(Clone, Debug)]
pub struct InputUse {
    /// Number of available inputs, including the current one.
    pub available: usize,
    /// Selected block-input indices, in lead-to-tail order starting at zero.
    pub selected: RangeInclusive<usize>,
    /// Current-input weight `[batch, positions, 1]` for an active sigmoid gate.
    pub current_weight: Option<Tensor<3>>,
}

/// Fixed-depth, opt-in view of a dense decoder with an isolated cache identity.
#[derive(Debug)]
pub struct DepthMix<'a> {
    model: &'a LoopLm,
    mode: MixMode,
    owner: Arc<()>,
}

impl<'a> DepthMix<'a> {
    /// Binds an arm to frozen model weights. Use the same model for paired comparisons.
    pub fn new(model: &'a LoopLm, mode: MixMode) -> Self {
        Self { model, mode, owner: Arc::new(()) }
    }

    fn blocks(&self) -> impl Iterator<Item = (Depth, &DenseBlock)> {
        let passes = self.model.config().middle_passes;
        let middle = (1..=passes).map(move |pass| (Depth::Middle(pass), self.model.middle(pass)));
        std::iter::once((Depth::Lead, &self.model.lead))
            .chain(middle)
            .chain(std::iter::once((Depth::Tail { readout: passes }, &self.model.tail)))
    }

    fn check_tokens(&self, tokens: &[usize]) -> Result<(), LoopError> {
        tokens.iter().try_for_each(|&token| self.model.config().check_token(token))
    }
}
