//! Opt-in adaptive stopping for the dense shared-middle decoder.
//!
//! A token can commit at its probe depth or extend that exact fork before committing.
//! A later middle query at pass `j` uses each earlier token's row from
//! `min(j, executed)`. Lead and tail queries use earlier lead and tail rows, respectively.
//! Work and memory figures describe the reference operations and tensor payloads.

mod arm;
mod evidence;
mod policy;
mod state;
mod training;
mod work;

pub use arm::{HaltTrace, HaltingArm, HaltingMode, Route};
pub use evidence::{HaltingPair, collect_pairs};
pub use policy::{
    AdaptivePolicy, AffineScore, Decision, DecisionRule, DepthBounds, FrozenScorer, GainEstimator,
    PredictedGains,
};
pub use state::{HaltingSnapshot, HaltingState};
pub use training::ExitWork;
pub use work::TokenWork;

use crate::looped::LoopError;

/// Configuration, input or cache error from the adaptive reference.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HaltingError {
    /// Depths are unsupported by the model or exceed the admitted continuation.
    #[error("unsupported depth bounds for the halting arm")]
    DepthBounds,
    /// The frozen scorer shape, coefficients, price or state weight are invalid.
    #[error("invalid frozen halting policy")]
    InvalidPolicy,
    /// A batch must supply one input slice per request state.
    #[error("halting batch input and state lane counts differ")]
    LaneCount,
    /// The underlying dense decoder rejected the operation.
    #[error(transparent)]
    Loop(#[from] LoopError),
}
