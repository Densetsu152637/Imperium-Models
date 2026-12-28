//! Offline checkpoint admission for the Princeps source screen.
//!
//! Admission checks a trusted manifest pin and exact local inputs. Native loading, causal replay
//! and any decision to train require separate evidence.

mod admission;
mod checkpoint;
mod conversion;
mod native_tokenizer;

#[cfg(test)]
mod tests;

use admission::Manifest;
use cursus_model::long_context::NATIVE_TOKENIZER_SHA256;
use cursus_model::looped::LoopWeights;
use native_tokenizer::NativeTokenizer;
use sha2::{Digest, Sha256};

pub use admission::{BenchmarkExposure, SourceKind, Stage, TeacherExposure};
pub use conversion::ConversionComparison;

/// Refusals from source admission or the tokenizer comparison.
#[derive(Debug, thiserror::Error)]
pub enum SourceError {
    /// Missing, stale or different manifest approval.
    #[error("source manifest has no matching trusted approval")]
    Approval,
    /// The approved input does not match the manifest schema.
    #[error("invalid source manifest: {0}")]
    Manifest(#[source] serde_json::Error),
    /// Local evaluation is outside the reviewed license grant.
    #[error("the approved rights do not permit local use")]
    License,
    /// Provenance declares known logit distillation.
    #[error("known logit distillation makes this checkpoint ineligible")]
    Distilled,
    /// The manifest makes an unsupported teacher-free claim.
    #[error("teacher-free provenance is unsupported")]
    TeacherFreeClaim,
    /// The approved stage differs or requires a pretrained artifact.
    #[error("checkpoint approval or source kind does not admit the requested stage")]
    Stage,
    /// Required source metadata is incomplete or inconsistent.
    #[error("unrecognized or incomplete source description")]
    Description,
    /// The supplied local reader could not produce both inputs.
    #[error("local source input is unavailable: {0}")]
    LocalInput(#[source] std::io::Error),
    /// An input differs from the approved byte identity.
    #[error("{0} bytes differ from the approved identity")]
    Identity(&'static str),
    /// The contract, descriptor or tensor payload is incompatible.
    #[error("incompatible checkpoint: {0}")]
    Checkpoint(String),
    /// A tokenizer or the comparison input is incompatible.
    #[error("incompatible tokenizer: {0}")]
    Tokenizer(String),
}

/// An admitted pair of untouched inputs. This type makes no native load or replay claim.
pub struct CheckedSource {
    manifest: Manifest,
    weights: LoopWeights,
    tokenizer: NativeTokenizer,
    tokenizer_bytes: Vec<u8>,
}

/// Validates one candidate for `stage`. The owner-controlled expected digest must be supplied
/// independently of the presented manifest. `read_local` supplies (checkpoint, tokenizer)
/// once, after approval and eligibility checks. Those exact byte buffers are consumed.
pub fn check_local_source(
    manifest_bytes: &[u8],
    expected_manifest_digest: Option<[u8; 32]>,
    stage: Stage,
    read_local: impl FnOnce() -> std::io::Result<(Vec<u8>, Vec<u8>)>,
) -> Result<CheckedSource, SourceError> {
    let expected_digest = expected_manifest_digest.ok_or(SourceError::Approval)?;
    if digest(manifest_bytes) != expected_digest {
        return Err(SourceError::Approval);
    }
    let manifest: Manifest =
        serde_json::from_slice(manifest_bytes).map_err(SourceError::Manifest)?;
    manifest.check_eligibility(stage)?;
    let (checkpoint_bytes, tokenizer_bytes) = read_local().map_err(SourceError::LocalInput)?;
    check_identity(&checkpoint_bytes, &manifest.checkpoint_sha256, "checkpoint")?;
    check_identity(&tokenizer_bytes, &manifest.tokenizer_sha256, "native tokenizer")?;

    let weights = checkpoint::check(checkpoint_bytes, &manifest.config, &manifest.tensors)?;
    let tokenizer =
        NativeTokenizer::check(&tokenizer_bytes, &manifest.tokenizer, weights.config.vocab)?;
    Ok(CheckedSource { manifest, weights, tokenizer, tokenizer_bytes })
}

impl CheckedSource {
    /// Immutable source revision recorded by the approved manifest.
    pub fn revision(&self) -> &str {
        &self.manifest.revision
    }

    /// Distinguishes a pretrained candidate from an initialized correctness fixture.
    pub fn kind(&self) -> SourceKind {
        self.manifest.kind
    }

    /// Upstream teacher exposure recorded by the approved manifest.
    pub fn teacher_exposure(&self) -> TeacherExposure {
        self.manifest.teacher_exposure
    }

    /// Upstream benchmark exposure recorded by the approved manifest.
    pub fn benchmark_exposure(&self) -> BenchmarkExposure {
        self.manifest.benchmark_exposure
    }

    /// The exact original tokenizer file held by this control.
    pub fn native_tokenizer_bytes(&self) -> &[u8] {
        &self.tokenizer_bytes
    }

    /// Encodes literal text with the native tokenizer and applies bounded right padding, then
    /// extracts the active prefix that the single-sequence Cursus loader consumes.
    pub fn causal_tokens(&self, text: &str) -> Result<Vec<usize>, SourceError> {
        self.tokenizer.causal_tokens(text)
    }

    /// Resolves a caller-selected structural marker from the approved special-token map.
    /// Padding remains outside the active causal sequence.
    pub fn control_token(&self, marker: &str) -> Result<usize, SourceError> {
        self.manifest
            .tokenizer
            .special_ids
            .get(marker)
            .filter(|&&id| id != self.manifest.tokenizer.pad_id)
            .map(|&id| id as usize)
            .ok_or_else(|| tokenizer_error("expected an approved active special token"))
    }

    /// Retrieves the checked Cursus descriptor and unchanged safetensors payload for
    /// `cursus_model::looped::LoopLm::restore_weights`.
    pub fn into_weights(self) -> LoopWeights {
        self.weights
    }

    /// Compares the original tokenizer to the pinned Cursus 32k tokenizer on identical UTF-8
    /// bytes. Produces a row-copy proposal and static work counts. Performs no model conversion.
    pub fn compare_reference_32k(
        &self,
        reference_bytes: &[u8],
        source_bytes: &[u8],
    ) -> Result<ConversionComparison, SourceError> {
        conversion::compare(self, reference_bytes, source_bytes, NATIVE_TOKENIZER_SHA256)
    }
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn check_identity(bytes: &[u8], expected: &str, label: &'static str) -> Result<(), SourceError> {
    if hex::encode(digest(bytes)) != expected {
        return Err(SourceError::Identity(label));
    }
    Ok(())
}

fn tokenizer_error(error: impl std::fmt::Display) -> SourceError {
    SourceError::Tokenizer(error.to_string())
}
