//! Offline Princeps image routes. Admission owns exact local bytes and the route configuration.
//! Request execution produces only local features and uses the dense Princeps decoder for readout.

mod admission;
mod budget;
mod driver;
mod features;
mod panel;
mod request;
mod score;

#[cfg(test)]
mod protocol_tests;

#[cfg(test)]
mod tests;

pub use admission::{
    Approval, BenchmarkExposure, Component, ComponentSource, Redistribution, RouteKind,
    RouteManifest, SourceKind, Stage, TeacherExposure, TokenizerFormat, TokenizerSpec, admit,
    digest,
};
pub use driver::{
    Arm, Comparison, MatchedCell, MatchedReceipt, MatchedRequest, PcLimits, RegisteredRoute,
    RouteFailure, run_matched, run_matched_arm,
};
pub use features::Preprocess;
pub use panel::{Panel, PanelCase, Partition, RatioWorkflow, TrainingSource, Variant};
pub use request::{Batch, Input, Layout, Observation, Request, Slot, VisualCache};
pub use score::{
    Answer, Box2d, Claim, Counts, Judgement, MeterBasis, Metering, Outcome, Score, ScoredCell,
    score,
};

use crate::looped::{LoopError, LoopLm};

/// Failure at an offline visual route boundary.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VisionError {
    /// An authority, source, or byte identity check refused the route.
    #[error("visual route denied: {0}")]
    Denied(&'static str),
    /// The approved artifact could not be supplied by the local reader.
    #[error("visual route component {0:?} unavailable")]
    Unavailable(Component),
    /// The available description or payload is unsupported by this implementation.
    #[error("visual route incompatible: {0}")]
    Incompatible(&'static str),
    /// A request, position, cost, or batch limit would be exceeded.
    #[error("visual input exceeds its bounds or disagrees with the admitted layout")]
    Bounds,
    /// An immutable feature cache was handed to a different request or context.
    #[error("visual cache identity mismatch")]
    Cache,
    /// Princeps rejected the checkpoint or request.
    #[error(transparent)]
    Model(#[from] LoopError),
}

/// Local resident route. Executable components and their byte identities are inseparable.
pub struct AdmittedRoute {
    reasoner: LoopLm,
    manifest: RouteManifest,
    identity: [u8; 32],
    tokenizer: admission::Tokenizer,
    extractor: features::Extractor,
    estimated_host_bytes: usize,
}

impl AdmittedRoute {
    /// Hash of the served manifest, which binds artifacts and configuration.
    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    /// Reviewed source declarations, feature layout, and resource accounting inputs.
    pub fn manifest(&self) -> &RouteManifest {
        &self.manifest
    }

    /// Host allocation estimate used for admission. Record observed peak memory separately.
    pub fn estimated_host_bytes(&self) -> usize {
        self.estimated_host_bytes
    }

    /// Number of stored scalar parameters in the image encoder and optional adapter.
    pub fn visual_parameters(&self) -> (usize, usize) {
        let components = &self.manifest.components;
        let encoder = components[&Component::Encoder].byte_count / 4;
        let adapter = components.get(&Component::Adapter).map_or(0, |source| source.byte_count / 4);
        (encoder, adapter)
    }

    /// Encodes identical UTF-8 bytes with this route's checked native tokenizer.
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, VisionError> {
        if text.len() > 4096 {
            return Err(VisionError::Bounds);
        }
        let tokens = self.tokenizer.encode(text)?;
        if tokens.len() > self.manifest.layout.max_positions {
            return Err(VisionError::Bounds);
        }
        Ok(tokens)
    }

    /// Starts an isolated synchronous batch with its own feature-cache scope.
    pub fn batch(&self) -> Batch<'_> {
        Batch::new(self)
    }
}
