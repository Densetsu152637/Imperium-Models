//! Native million-token requests: what counts as input, what the state costs, and the CPU
//! reference behavior a state layout must reproduce (node N-CONTEXT).
//!
//! Nothing here runs a model at a million tokens. The counts and bytes are accounting; the
//! session fixtures run tiny random models on the CPU. See `docs/long-context.md`.

mod contract;
mod ledger;
mod session;

pub use contract::{
    Coverage, InputManifest, NATIVE_ROPE_BASE, NATIVE_TOKENIZER_SHA256, NativeContract, Origin,
    PositionRule, Span, TokenizerPin,
};
pub use ledger::{
    Admission, Card, DepthState, Item, Line, Offload, OffloadKind, RequestShape, StateLayout,
    Summary,
};
pub use session::NativeSession;

use crate::looped::{Depth, LoopError};

/// Least number of native input positions one request must take.
pub const NATIVE_MIN_INPUT_TOKENS: u64 = 1_000_000;
/// Nominal capacity of the one deployment card. A measurement can only lower it.
pub const NOMINAL_DEVICE_BYTES: u64 = 16_000_000_000;

/// A refused contract, input, layout or session operation.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ContextError {
    /// Zero allowance, short capacity, another tokenizer or positional rule.
    #[error("invalid native context contract: {0}")]
    Contract(&'static str),
    /// Two positions within the capacity would not be told apart.
    #[error("position rule covers {covered} positions, {required} required")]
    PositionAlias { covered: u64, required: u64 },
    /// Input positions are missing before `got`.
    #[error("input skipped from position {expected} to {got}")]
    Skipped { expected: u64, got: u64 },
    /// Input reuses a position that is already taken.
    #[error("input position {got} aliases; the next free position is {expected}")]
    Aliased { expected: u64, got: u64 },
    /// A span was counted with another tokenizer.
    #[error("input was counted under a different tokenizer")]
    ForeignTokenizer,
    /// The covered source differs from its declared length.
    #[error("source has {declared} tokens but {covered} are covered")]
    Truncated { declared: u64, covered: u64 },
    /// Too few native source positions.
    #[error("{native} native input tokens are below the minimum of {NATIVE_MIN_INPUT_TOKENS}")]
    BelowMinimum { native: u64 },
    /// More positions than the declared capacity.
    #[error("{got} positions exceed the limit of {limit}")]
    OverLimit { limit: u64, got: u64 },
    /// No depth represents every earlier position.
    #[error("no depth keeps any state for the positions its window evicts")]
    Uncovered,
    /// Request or answer state was placed off the card.
    #[error("native state must stay on the card")]
    OffDeviceState,
    /// The layout does not fit.
    #[error("{required} bytes required at depth {largest:?} and others, {capacity} available")]
    NoFit { required: u64, capacity: u64, largest: Option<Depth> },
    /// The dense decoder refused the operation.
    #[error(transparent)]
    Loop(#[from] LoopError),
}
