use std::collections::BTreeMap;

use cursus_model::looped::LoopConfig;
use serde::{Deserialize, Serialize};

use super::SourceError;
use super::checkpoint::TensorSpec;
use super::native_tokenizer::NativeTokenizerSpec;

/// The provenance of the checkpoint's weights.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// Weights inherited from a pretrained source.
    Pretrained,
    /// Initialized weights for correctness testing only.
    InitializedFixture,
}

/// Evidence scope for offline admission. Neither stage authorizes training or redistribution.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Allows an explicitly initialized or an eligible pretrained fixture.
    Correctness,
    /// Requires a real pretrained source for a native control.
    PretrainedControl,
}

/// Teacher exposure reported by the approved source description.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TeacherExposure {
    /// This artifact has initialized weights.
    Initialized,
    /// No deliberate distillation is known from the available evidence.
    NoKnownDistillation,
    /// Upstream evidence does not establish teacher exposure.
    Unknown,
    /// The evidence reports known logit distillation.
    KnownDistilled,
}

/// Benchmark exposure reported by the approved source description.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkExposure {
    /// This artifact has initialized weights.
    Initialized,
    /// Upstream benchmark exposure remains unknown.
    Unknown,
    /// Some exposure was disclosed in the approved description.
    Documented,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Redistribution {
    Permitted,
    Restricted,
    Denied,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    pub version: u32,
    pub source: String,
    pub revision: String,
    pub kind: SourceKind,
    pub stage: Stage,
    pub license: String,
    pub local_use_permitted: bool,
    pub redistribution: Redistribution,
    pub provenance: String,
    pub teacher_exposure: TeacherExposure,
    pub claims_teacher_free: bool,
    pub benchmark_exposure: BenchmarkExposure,
    pub known_limits: String,
    pub checkpoint_sha256: String,
    pub tokenizer_sha256: String,
    pub config: LoopConfig,
    pub position_encoding: String,
    pub cache_layout: String,
    pub tied_input_output: bool,
    pub tokenizer: NativeTokenizerSpec,
    pub tensors: BTreeMap<String, TensorSpec>,
}

impl Manifest {
    pub fn check_eligibility(&self, stage: Stage) -> Result<(), SourceError> {
        if !self.local_use_permitted {
            return Err(SourceError::License);
        }
        if matches!(self.teacher_exposure, TeacherExposure::KnownDistilled) {
            return Err(SourceError::Distilled);
        }
        if self.claims_teacher_free {
            return Err(SourceError::TeacherFreeClaim);
        }
        let initialized = self.kind == SourceKind::InitializedFixture;
        if self.stage != stage || (initialized && matches!(stage, Stage::PretrainedControl)) {
            return Err(SourceError::Stage);
        }
        if self.version != 1
            || self.source.trim().is_empty()
            || self.license.trim().is_empty()
            || self.provenance.trim().is_empty()
            || self.known_limits.trim().is_empty()
            || !matches!(self.revision.len(), 40 | 64)
            || !is_hex(&self.revision)
            || !is_sha256(&self.checkpoint_sha256)
            || !is_sha256(&self.tokenizer_sha256)
            || initialized != matches!(self.teacher_exposure, TeacherExposure::Initialized)
            || initialized != matches!(self.benchmark_exposure, BenchmarkExposure::Initialized)
        {
            return Err(SourceError::Description);
        }
        if self.position_encoding != "cursus_rope_absolute_v1"
            || self.cache_layout != "cursus_kv_per_logical_depth_v1"
            || !self.tied_input_output
        {
            return Err(SourceError::Checkpoint("position, cache or tying contract".into()));
        }
        Ok(())
    }
}

fn is_hex(text: &str) -> bool {
    text.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64 && is_hex(text)
}
