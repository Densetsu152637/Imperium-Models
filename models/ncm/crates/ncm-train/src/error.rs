//! One error type for the trainer.

use std::fmt::Display;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{context}: {source}")]
    Io { context: String, source: std::io::Error },
    #[error("config: {0}")]
    Config(String),
    #[error("data: {0}")]
    Data(String),
    #[error("checkpoint: {0}")]
    Checkpoint(String),
    #[error("guard: {0}")]
    Guard(String),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<ncm_data::error::Error> for Error {
    fn from(e: ncm_data::error::Error) -> Self {
        Self::Data(e.to_string())
    }
}

/// Attach what was being done to an I/O failure.
pub trait IoContext<T> {
    fn ctx(self, what: impl Display) -> Result<T>;
}

impl<T> IoContext<T> for std::io::Result<T> {
    fn ctx(self, what: impl Display) -> Result<T> {
        self.map_err(|source| Error::Io { context: what.to_string(), source })
    }
}
