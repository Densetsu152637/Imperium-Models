//! Optional recurrent draft proposals for the causal Cursus decoder.
//!
//! The head reads only the committed hidden row and advances with its own proposed
//! IDs. The verification slot remains the sole authority for publication. Sampled
//! requests follow the original serial target stream. The auxiliary training loss
//! is independently opt-in.

mod decode;
mod head;
pub mod measurement;
mod parity;
mod training;

pub use decode::{DecodePath, DecodeWork, Drafting, Inference, Published, decode};
pub use head::{DraftConfig, DraftHead, DraftWeights, WEIGHTS_VERSION};
pub use training::{Auxiliary, TrainingBatch, TrainingLoss, training_loss};

/// Invalid input or a refused draft or target operation.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Invalid head dimensions or horizon.
    #[error("invalid draft dimensions or horizon")]
    Config,
    /// Hidden row, tensor device, dtype or vocabulary is incompatible with the head.
    #[error("draft head and input shape, device or dtype differ")]
    Shape,
    /// Training metadata does not match the decoder rows.
    #[error("training metadata does not match the draft input")]
    TrainingBatch,
    /// An eligible training label is outside the head vocabulary.
    #[error("draft training label {0} is outside the vocabulary")]
    TrainingToken(usize),
    /// The auxiliary weight must be positive and finite.
    #[error("invalid draft auxiliary loss weight")]
    LossWeight,
    /// Checkpoint version or shape differs.
    #[error("draft checkpoint configuration or version differs")]
    WeightDescriptor,
    /// The head tensor payload could not be saved or restored.
    #[error("invalid draft checkpoint tensors: {0}")]
    Weights(String),
    /// The authoritative verification slot refused the operation.
    #[error(transparent)]
    Verification(#[from] crate::verification::Error),
}

#[cfg(test)]
mod tests;
