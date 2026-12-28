//! Manifest production for the teacher-free Princeps data boundary.

mod approval;
mod deadline;
mod exclusion;
mod positions;
mod projection;
mod tokenizer;

use std::cell::OnceCell;
use std::io;

use cursus_data::long_context::{self as lc, Checker, Checkpoint, LocalFile, Plan, Reader};
use cursus_train::manifest::Tokenizer;

pub use approval::{Operation, PilotLimits, PilotRequest, TrustedPermit, resume_checkpoint_sha256};
pub use exclusion::ReviewedExclusion;

/// A refusal from pilot approval, the checked corpus builder, or the trainer wire reader.
#[derive(Debug, thiserror::Error)]
pub enum PilotError {
    /// Independent approval or the exact projected evidence does not cover this request.
    #[error("pilot input refused: {0}")]
    Refused(&'static str),
    /// The pinned data builder or collision checker refused the input.
    #[error(transparent)]
    Build(#[from] cursus_data::error::Error),
    /// Metadata could not be serialized or did not match its required schema.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// The trainer's input manifest parser refused the projected metadata.
    #[error(transparent)]
    Manifest(#[from] cursus_train::Error),
}

type Result<T> = std::result::Result<T, PilotError>;

/// Verified data-side output for independent review and issuance of trainer permissions.
///
/// Only the trainer's own authority can authorize sampling or compute. The private checkpoint
/// can contain source text and token objects. Keep it inside the approved corpus boundary.
pub struct CheckedPilot {
    manifest: Vec<u8>,
    receipt: Vec<u8>,
    checked_input_sha256: String,
    positions: positions::CheckedPositions,
    checkpoint: Checkpoint,
}

impl CheckedPilot {
    /// Exact trainer InputManifest v1 bytes.
    pub fn manifest_bytes(&self) -> &[u8] {
        &self.manifest
    }

    /// Exact scoped N-EVIDENCE receipt bytes referenced by the trainer run.
    pub fn receipt_bytes(&self) -> &[u8] {
        &self.receipt
    }

    /// Binding of the independently checked source and token projection to its checker receipt.
    ///
    /// This is evidence for a separate issuer. A presented artifact is never the approval store.
    pub fn checked_input_sha256(&self) -> &str {
        &self.checked_input_sha256
    }

    /// Exact positions sidecar bytes derived from the same verified training documents.
    pub fn positions_bytes(&self) -> &[u8] {
        &self.positions.bytes
    }

    /// Exact-byte digest of the checked positions sidecar, for independent data preregistration.
    pub fn positions_sha256(&self) -> &str {
        &self.positions.sha256
    }

    /// Check presented positions against the authoritative bytes of a verified build or resume.
    ///
    /// Changed boundary, mask, order, or object bindings refuse even if token IDs are identical.
    pub fn verify_positions_bytes(&self, candidate: &[u8]) -> Result<()> {
        if candidate != self.positions.bytes.as_slice() {
            return Err(PilotError::Refused("positions differ from the checked pilot"));
        }
        Ok(())
    }

    /// Move the private bytes into approved storage for later re-verification.
    pub fn into_private_checkpoint(self) -> Checkpoint {
        self.checkpoint
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Production,
    #[cfg(test)]
    Synthetic,
}

impl Mode {
    fn now(self, trusted: &lc::Trusted<'_>) -> u64 {
        match self {
            Self::Production => (trusted.clock)().max(lc::utc_now()),
            #[cfg(test)]
            Self::Synthetic => (trusted.clock)(),
        }
    }
}

/// Produce a bounded pilot manifest with current, independently pinned data permission.
///
/// The reader supplies exact immutable sources only after the request and grants are checked.
/// Missing approvals, unknown lineage, stale pins, expired permissions, and held-out collisions
/// all refuse issuance. The training run is assembled and approved independently.
pub fn build(
    request: &PilotRequest<'_>,
    trusted: &lc::Trusted<'_>,
    permit: Option<TrustedPermit<'_>>,
    reader: &impl Reader,
    checker: &Checker,
) -> Result<CheckedPilot> {
    produce(request, trusted, permit, reader, checker, Build::New(Mode::Production))
}

/// Require a separate current resume permit and rebuild against all source and checker pins.
///
/// The stored checkpoint is compared byte for byte. Its receipt, token objects and manifest never
/// supply the approvals or the source bytes for the rebuild.
pub fn resume(
    request: &PilotRequest<'_>,
    trusted: &lc::Trusted<'_>,
    permit: Option<TrustedPermit<'_>>,
    reader: &impl Reader,
    checker: &Checker,
    checkpoint: &Checkpoint,
) -> Result<CheckedPilot> {
    produce(request, trusted, permit, reader, checker, Build::Resume(Mode::Production, checkpoint))
}

#[derive(Clone, Copy)]
enum Build<'a> {
    New(Mode),
    Resume(Mode, &'a Checkpoint),
}

fn produce(
    request: &PilotRequest<'_>,
    trusted: &lc::Trusted<'_>,
    permit: Option<TrustedPermit<'_>>,
    reader: &impl Reader,
    checker: &Checker,
    build: Build<'_>,
) -> Result<CheckedPilot> {
    let (mode, operation, checkpoint) = match build {
        Build::New(mode) => (mode, Operation::Build, None),
        Build::Resume(mode, prior) => (mode, Operation::Resume, Some(prior)),
    };
    let clock = || mode.now(trusted);
    let fresh = lc::Trusted { clock: &clock, ..*trusted };
    let expires_unix = approval::authorize(request, &fresh, permit, operation, checkpoint, mode)?;
    let capture = Capture {
        reader,
        expected: &request.plan.tokenizer,
        identity: OnceCell::new(),
        expires_unix,
        clock: &clock,
        mode,
    };
    let evidence = match build {
        Build::New(_) => lc::build(request.plan, &fresh, &capture, checker)?,
        Build::Resume(_, prior) => lc::resume(request.plan, &fresh, &capture, checker, prior)?,
    };
    let tokenizer = capture
        .identity
        .into_inner()
        .ok_or(PilotError::Refused("the checked build did not read the pinned tokenizer"))?;
    let output = projection::project(request, &fresh, evidence, tokenizer)?;
    if clock() >= expires_unix {
        return Err(PilotError::Refused(
            "pilot operation or source approval expired before issuance",
        ));
    }
    Ok(output)
}

// Retain the identity of the same buffer approved and consumed by the long-context builder.
struct Capture<'a, R> {
    reader: &'a R,
    expected: &'a LocalFile,
    identity: OnceCell<Tokenizer>,
    expires_unix: u64,
    clock: &'a dyn Fn() -> u64,
    mode: Mode,
}

impl<R: Reader> Reader for Capture<'_, R> {
    fn read(&self, file: &LocalFile) -> io::Result<Vec<u8>> {
        if (self.clock)() >= self.expires_unix {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "pilot operation or source approval expired before source read",
            ));
        }
        let first = self.identity.get().is_none();
        if first && file != self.expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "tokenizer must precede corpus I/O",
            ));
        }
        let bytes = self.reader.read(file)?;
        if first {
            if bytes.len() as u64 != file.bytes {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "pinned tokenizer differs"));
            }
            let identity = tokenizer::identity(&bytes, &file.sha256, self.mode)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
            self.identity.set(identity).map_err(|_| io::Error::other("repeated tokenizer read"))?;
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests;
