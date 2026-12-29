//! Cursus trainer, manifest admission and attempt accounting.

mod accounting;
pub mod admission;
pub mod arms;
pub mod checkpoint;
pub mod contract;
#[cfg(test)]
mod cpu_fit_control;
pub mod device;
pub mod evaluation;
pub mod ledger;
pub mod manifest;
pub mod native;
mod operation;
pub mod optional;
mod parameters;
mod reason;
pub mod state;
mod step;
pub mod trainer;

#[cfg(test)]
mod tests;

/// Errors in the public trainer and producer interfaces.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A metadata object violated its strict JSON schema.
    #[error("invalid metadata: {0}")]
    Json(#[from] serde_json::Error),
    /// Approved data or checkpoint I/O failed.
    #[error("trainer I/O: {0}")]
    Io(#[from] std::io::Error),
    /// A structural invariant failed.
    #[error("invalid trainer contract: {0}")]
    Invalid(&'static str),
    /// Independent authority is missing, changed, stale or insufficient.
    #[error("training admission refused: {0}")]
    Admission(&'static str),
    /// The model rejected its inputs or weights.
    #[error(transparent)]
    Model(#[from] cursus_model::looped::LoopError),
    /// The unchanged native control failed source validation.
    #[error(transparent)]
    Source(#[from] cursus_data::princeps_source::SourceError),
    /// A durable attempt history failed to load or publish.
    #[error("attempt history: {0}")]
    Journal(&'static str),
    /// The current attempt stopped without publishing a partial step.
    #[error("training attempt stopped: {0:?}")]
    Stop(reason::StopReason),
}

/// Result of a trainer, evidence or producer operation.
pub type Result<T> = std::result::Result<T, Error>;
