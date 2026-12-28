//! Bounded serial next-token verification for the Cursus research decoders.
//!
//! A slot owns the authoritative decoder state. Draft IDs are proposals against that state;
//! only the serial target can produce a token or a replacement state. Branch handles carry
//! no tensors and can be retained without pinning cache rows.
//!
//! ```
//! use cursus_model::verification::{Batch, Control, Error, Request, Slot, Target, Verify};
//!
//! fn check_draft(
//!     target: Target<'_>,
//!     request: Request,
//!     control: Control,
//!     prompt: &[usize],
//!     draft: &[usize],
//! ) -> Result<Vec<Batch>, Error> {
//!     let mut slot = Slot::new(target, request, Some(control), prompt)?;
//!     let branch = slot.begin(&slot.revision())?;
//!     slot.verify(&branch, draft, Verify { budget: 5, bonus: true })?;
//!     slot.commit(&branch)
//! }
//! ```

mod decoder;
mod scores;
mod slot;
mod walk;

pub use decoder::{DecoderState, Target};
pub use scores::{LOG_MASS_TOLERANCE, ScoreKind, Scores};
pub use slot::{Branch, Prefix, Revision, Slot};
pub use walk::{
    Batch, Control, End, MAX_DRAFT, RandomStream, Request, Sampling, StepWork, Verify, VerifyWork,
};

/// A refused target operation. No error publishes state or tokens.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A control or prompt required to initialize the slot was omitted.
    #[error("verification requires a control and a nonempty prompt")]
    MissingControl,
    /// Request, proposal or control dimensions exceed their limits.
    #[error("verification request, draft or control is out of bounds")]
    Bounds,
    /// A consumed proposal is outside the model vocabulary.
    #[error("proposal token {0} is outside the target vocabulary")]
    Token(usize),
    /// A score row is empty, malformed, or contains nonfinite values.
    #[error("invalid target score row")]
    ScoreRow,
    /// The current control rules mask every token.
    #[error("target has no legal token")]
    NoLegalToken,
    /// Claimed normalized log probabilities exceed the allowed log-mass error.
    #[error("target log probabilities have nonzero log mass: {0}")]
    LogMass(f64),
    /// The caller supplied a number outside the unit interval of an inverse-CDF draw.
    #[error("target draw must be in [0, 1)")]
    Draw,
    /// The revision or branch is foreign, cancelled, or retired.
    #[error("stale or foreign verification handle")]
    Stale,
    /// The slot already holds the requested branch.
    #[error("verification branch capacity is occupied")]
    Occupied,
    /// The branch is in the wrong phase for this operation.
    #[error("verification branch is in the wrong phase")]
    Phase,
    /// The target arm and its state must agree.
    #[error("wrong verification target state")]
    WrongTarget,
    /// Fixed-depth or mixed-depth decoder error.
    #[error(transparent)]
    Loop(#[from] crate::looped::LoopError),
    /// Adaptive-depth decoder error.
    #[error(transparent)]
    Halting(#[from] crate::halting::HaltingError),
    /// Feedback decoder error.
    #[error(transparent)]
    Feedback(#[from] crate::looped::feedback::FeedbackError),
}

#[cfg(test)]
mod tests;
