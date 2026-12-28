use std::collections::BTreeMap;
use std::io;

use burn::tensor::Device;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::budget::estimate_host_bytes;
use super::features::Extractor;
use super::{AdmittedRoute, Layout, Preprocess, VisionError};
use crate::looped::{LOOP_WEIGHTS_VERSION, LoopConfig, LoopLm, LoopWeights};

const MANIFEST_BYTES: usize = 64 * 1024;

/// Selects the source topology. In both cases Princeps produces all logits.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteKind {
    /// A compatible native bundle whose vision tower emits decoder-width embeddings.
    Native,
    /// A local tower whose output is mapped by a separately approved learned adapter.
    Adapter,
}

impl RouteKind {
    fn roles(self) -> &'static [Component] {
        match self {
            Self::Native => &[Component::Reasoner, Component::Tokenizer, Component::Encoder],
            Self::Adapter => {
                &[Component::Reasoner, Component::Tokenizer, Component::Encoder, Component::Adapter]
            }
        }
    }
}

/// Independently reviewed artifact roles.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Component {
    Reasoner,
    Tokenizer,
    Encoder,
    Adapter,
}

/// Reviewed evidence scope. No stage here authorizes training.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Correctness,
    PretrainedControl,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    Initialized,
    Pretrained,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TeacherExposure {
    Initialized,
    Unknown,
    NoKnownDistillation,
    KnownDistilled,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkExposure {
    Initialized,
    Unknown,
    Documented,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Redistribution {
    Permitted,
    Restricted,
    Denied,
}

/// Byte and provenance declaration reviewed for each artifact independently.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentSource {
    pub source: String,
    pub revision: String,
    pub license: String,
    pub local_use: bool,
    pub redistribution: Redistribution,
    pub provenance: String,
    pub known_limits: String,
    pub kind: SourceKind,
    pub teacher: TeacherExposure,
    pub benchmark: BenchmarkExposure,
    pub claims_teacher_free: bool,
    pub stage: Stage,
    pub byte_count: usize,
    pub sha256: [u8; 32],
}

impl ComponentSource {
    fn check(&self, stage: Stage) -> Result<(), VisionError> {
        if !self.local_use
            || self.claims_teacher_free
            || self.teacher == TeacherExposure::KnownDistilled
        {
            return Err(VisionError::Denied("rights or provenance"));
        }
        let initialized = self.kind == SourceKind::Initialized;
        if self.stage != stage || (initialized && stage == Stage::PretrainedControl) {
            return Err(VisionError::Denied("source stage"));
        }
        if initialized != (self.teacher == TeacherExposure::Initialized)
            || initialized != (self.benchmark == BenchmarkExposure::Initialized)
            || [self.source.as_str(), &self.license, &self.provenance, &self.known_limits]
                .into_iter()
                .any(|value| value.trim().is_empty())
            || !matches!(self.revision.len(), 40 | 64)
            || !self
                .revision
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            || self.byte_count == 0
        {
            return Err(VisionError::Denied("incomplete source description"));
        }
        Ok(())
    }
}

/// Version-one local route descriptor. The wire format uses SHA-256 as 32-byte JSON arrays.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RouteManifest {
    pub version: u32,
    pub route: RouteKind,
    pub stage: Stage,
    pub reasoner: LoopConfig,
    pub encoder_width: usize,
    pub components: BTreeMap<Component, ComponentSource>,
    pub preprocess: Preprocess,
    pub layout: Layout,
    pub external_reasoning: bool,
}

/// Independent owner pins. Supply these from the authorized run configuration.
#[derive(Clone, Debug)]
pub struct Approval {
    /// SHA-256 of the exact route manifest bytes.
    pub manifest: [u8; 32],
    /// SHA-256 of each source declaration serialized by serde_json in declaration order.
    pub components: BTreeMap<Component, [u8; 32]>,
    /// Scope cleared by the owner for these sources.
    pub stage: Stage,
    /// Static resident host ceiling for this single-PC run.
    pub max_host_bytes: usize,
}

/// Hashes local bytes for approval, provenance, and cache records.
pub fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Admit a complete route before opening any component. The owner-supplied local reader
/// receives the exact permitted size for each role and must enforce that limit during reads.
pub fn admit(
    manifest_bytes: &[u8],
    approval: &Approval,
    device: &Device,
    mut read_local: impl FnMut(Component, usize) -> io::Result<Vec<u8>>,
) -> Result<AdmittedRoute, VisionError> {
    let (manifest, estimated_host_bytes) = check_manifest(manifest_bytes, approval)?;
    let mut read = |role| {
        let source = &manifest.components[&role];
        let bytes =
            read_local(role, source.byte_count).map_err(|_| VisionError::Unavailable(role))?;
        if bytes.len() != source.byte_count || digest(&bytes) != source.sha256 {
            return Err(VisionError::Denied("component byte identity"));
        }
        Ok(bytes)
    };
    let checkpoint = read(Component::Reasoner)?;
    let tokenizer_bytes = read(Component::Tokenizer)?;
    let encoder = read(Component::Encoder)?;
    let adapter = match manifest.route {
        RouteKind::Native => None,
        RouteKind::Adapter => Some(read(Component::Adapter)?),
    };
    let tokenizer = Tokenizer::check(&tokenizer_bytes, manifest.reasoner.vocab)?;
    let extractor = Extractor::load(&manifest, &encoder, adapter.as_deref())?;
    let weights = LoopWeights {
        version: LOOP_WEIGHTS_VERSION,
        config: manifest.reasoner.clone(),
        tensors: checkpoint,
    };
    let reasoner = LoopLm::restore_weights(manifest.reasoner.clone(), weights, device)
        .map_err(|_| VisionError::Incompatible("reasoner checkpoint"))?;
    Ok(AdmittedRoute {
        reasoner,
        tokenizer,
        extractor,
        manifest,
        identity: approval.manifest,
        estimated_host_bytes,
    })
}

fn check_manifest(
    bytes: &[u8],
    approval: &Approval,
) -> Result<(RouteManifest, usize), VisionError> {
    if bytes.len() > MANIFEST_BYTES || digest(bytes) != approval.manifest {
        return Err(VisionError::Denied("manifest approval"));
    }
    let manifest: RouteManifest =
        serde_json::from_slice(bytes).map_err(|_| VisionError::Incompatible("manifest schema"))?;
    if manifest.version != 1 {
        return Err(VisionError::Incompatible("route version"));
    }
    if manifest.external_reasoning || manifest.stage != approval.stage {
        return Err(VisionError::Denied("external reasoning or stage"));
    }
    let roles = manifest.route.roles();
    if manifest.components.len() != roles.len() || approval.components.len() != roles.len() {
        return Err(VisionError::Denied("missing or extra component grants"));
    }
    for role in roles {
        let source = manifest.components.get(role).ok_or(VisionError::Denied("component role"))?;
        let descriptor = serde_json::to_vec(source)
            .map_err(|_| VisionError::Incompatible("source descriptor"))?;
        if approval.components.get(role) != Some(&digest(&descriptor)) {
            return Err(VisionError::Denied("component approval"));
        }
        source.check(approval.stage)?;
    }
    let bytes = estimate_host_bytes(&manifest)?;
    if bytes > approval.max_host_bytes {
        return Err(VisionError::Bounds);
    }
    Ok((manifest, bytes))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Tokenizer {
    version: u32,
    byte_offset: usize,
}

impl Tokenizer {
    fn check(bytes: &[u8], vocab: usize) -> Result<Self, VisionError> {
        let tokenizer: Self = serde_json::from_slice(bytes)
            .map_err(|_| VisionError::Incompatible("native byte tokenizer"))?;
        if tokenizer.version != 1 || tokenizer.byte_offset.saturating_add(256) > vocab {
            return Err(VisionError::Incompatible("native byte tokenizer vocabulary"));
        }
        Ok(tokenizer)
    }

    pub(super) fn encode(&self, text: &str) -> Vec<usize> {
        text.bytes().map(|byte| self.byte_offset + usize::from(byte)).collect()
    }
}
