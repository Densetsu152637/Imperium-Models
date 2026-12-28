use std::collections::{BTreeMap, BTreeSet};
use std::io;

use burn::tensor::Device;
use serde::de::{Error, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::ModelWrapper;
use tokenizers::models::bpe::{BPE, Merges, Vocab};
use tokenizers::{PaddingDirection, PaddingStrategy};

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
    /// Checkpoint tensors for the sole Princeps reasoner.
    Reasoner,
    /// Native tokenizer used by both modalities.
    Tokenizer,
    /// Local patch projection for this route.
    Encoder,
    /// Separately reviewed projection into Princeps residual width.
    Adapter,
}

/// Reviewed evidence scope. No stage here authorizes training.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Initialized local correctness fixtures.
    Correctness,
    /// Reviewed pretrained artifacts for an independently authorized control.
    PretrainedControl,
}

/// Provenance of an artifact selected for a reviewed route.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// Weights or tokenizer generated for fixture correctness.
    Initialized,
    /// Artifact inherited from a pretrained source.
    Pretrained,
}

/// Known teacher or distillation exposure for an artifact.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TeacherExposure {
    /// Initialization without prior teacher exposure.
    Initialized,
    /// Available provenance leaves teacher exposure unknown.
    Unknown,
    /// The reviewed record discloses no known distillation.
    NoKnownDistillation,
    /// The record discloses logit distillation, making the artifact ineligible.
    KnownDistilled,
}

/// Known benchmark exposure inherited from the source.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkExposure {
    /// The fixture has no inherited benchmark exposure.
    Initialized,
    /// Exposure is unknown from available records.
    Unknown,
    /// The reviewed provenance documents exposure.
    Documented,
}

/// Reviewed limits on redistribution of source artifacts.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Redistribution {
    /// The reviewed source allows redistribution within its terms.
    Permitted,
    /// Additional conditions limit redistribution.
    Restricted,
    /// The reviewed source grants no redistribution rights.
    Denied,
}

/// Byte and provenance declaration reviewed for each artifact independently.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentSource {
    /// Canonical source identifier.
    pub source: String,
    /// Immutable lowercase hexadecimal source revision.
    pub revision: String,
    /// Reviewed rights license.
    pub license: String,
    /// Whether the reviewed rights permit the selected local use.
    pub local_use: bool,
    /// Recorded distribution rights. The route does not distribute artifacts.
    pub redistribution: Redistribution,
    /// Evidence for origin and attribution.
    pub provenance: String,
    /// Documented unknowns and limits.
    pub known_limits: String,
    /// Initialized or inherited source.
    pub kind: SourceKind,
    /// Reviewed teacher-exposure category.
    pub teacher: TeacherExposure,
    /// Reviewed benchmark-exposure category.
    pub benchmark: BenchmarkExposure,
    /// An unsupported teacher-free claim causes refusal.
    pub claims_teacher_free: bool,
    /// Stage for which this component is independently approved.
    pub stage: Stage,
    /// Exact allowed local payload size in bytes.
    pub byte_count: usize,
    /// SHA-256 of the exact allowed payload.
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
    /// Wire version of the supported route descriptor.
    pub version: u32,
    /// Native multimodal or separate encoder and adapter topology.
    pub route: RouteKind,
    /// Authorization stage for all listed components.
    pub stage: Stage,
    /// Expected independent Cursus checkpoint configuration.
    pub reasoner: LoopConfig,
    /// Number of features per patch at the encoder output.
    pub encoder_width: usize,
    /// Expected independently stored native tokenizer inventory.
    pub tokenizer: TokenizerSpec,
    /// Exactly one independently approved entry per required artifact role.
    pub components: BTreeMap<Component, ComponentSource>,
    /// Canonical local input preprocessing.
    pub preprocess: Preprocess,
    /// Absolute sequence layout, patch interval and request limits.
    pub layout: Layout,
    /// True is ineligible. All inference stays in the local Princeps reasoner.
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
    let manifest = check_manifest(manifest_bytes, approval)?;
    let estimated_host_bytes =
        supported_footprint(&manifest)?.ok_or(VisionError::Unavailable(Component::Tokenizer))?;
    if estimated_host_bytes > approval.max_host_bytes {
        return Err(VisionError::Bounds);
    }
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
    let tokenizer =
        Tokenizer::check(&tokenizer_bytes, &manifest.tokenizer, manifest.reasoner.vocab)?;
    let extractor = Extractor::load(&manifest, &encoder, adapter.as_deref())?;
    let weights = check_checkpoint(checkpoint, &manifest.reasoner)?;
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

pub(super) fn check_manifest(
    bytes: &[u8],
    approval: &Approval,
) -> Result<RouteManifest, VisionError> {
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
    Ok(manifest)
}

/// The versioned tokenizer format expected by the approved checkpoints.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerFormat {
    /// Byte IDs 0–255 plus three reserved IDs, for initialized correctness artifacts.
    FixtureBytesV1,
    /// Deterministic native ByteLevel BPE in tokenizer JSON format 1.0.
    NativeByteBpeV1,
    /// A recognized declaration of a tokenizer format without a supported local reader.
    #[serde(other)]
    Unsupported,
}

/// Independently reviewed native tokenizer format and reserved IDs.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerSpec {
    /// Wire format expected in the exact approved tokenizer bytes.
    pub format: TokenizerFormat,
    /// Padding ID, which never occupies an active position.
    pub pad_id: usize,
    /// Full checkpoint-native map from reserved spelling to exact ID.
    pub special_ids: BTreeMap<String, usize>,
}

pub(super) fn supported_footprint(manifest: &RouteManifest) -> Result<Option<usize>, VisionError> {
    match manifest.tokenizer.format {
        TokenizerFormat::Unsupported => return Ok(None),
        TokenizerFormat::FixtureBytesV1
            if manifest.stage != Stage::Correctness
                || manifest.components[&Component::Tokenizer].kind != SourceKind::Initialized =>
        {
            return Ok(None);
        }
        TokenizerFormat::FixtureBytesV1 | TokenizerFormat::NativeByteBpeV1 => {}
    }
    manifest.tokenizer.validate(manifest.reasoner.vocab)?;
    if manifest.components[&Component::Tokenizer].byte_count > 16 * 1024 * 1024 {
        return Err(VisionError::Bounds);
    }
    estimate_host_bytes(manifest).map(Some)
}

impl TokenizerSpec {
    fn validate(&self, vocab: usize) -> Result<(), VisionError> {
        let reserved: BTreeSet<usize> = self.special_ids.values().copied().collect();
        if reserved.len() != self.special_ids.len()
            || !reserved.contains(&self.pad_id)
            || reserved.iter().any(|&id| id >= vocab)
            || self.special_ids.keys().any(|name| name.is_empty())
        {
            return Err(VisionError::Incompatible("native special or pad inventory"));
        }
        if self.format == TokenizerFormat::FixtureBytesV1
            && (vocab != 259
                || reserved != BTreeSet::from([256, 257, 258])
                || self.special_ids.get("pad") != Some(&self.pad_id)
                || !self.special_ids.contains_key("bos")
                || !self.special_ids.contains_key("eos"))
        {
            return Err(VisionError::Incompatible("fixture tokenizer inventory"));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureTokenizer {
    version: u32,
    spec: TokenizerSpec,
}

pub(super) enum Tokenizer {
    FixtureBytes,
    Native(Box<NativeTokenizer>),
}

impl Tokenizer {
    fn check(bytes: &[u8], expected: &TokenizerSpec, vocab: usize) -> Result<Self, VisionError> {
        match expected.format {
            TokenizerFormat::FixtureBytesV1 => {
                let file: FixtureTokenizer = serde_json::from_slice(bytes)
                    .map_err(|_| VisionError::Incompatible("fixture byte tokenizer"))?;
                if file.version != 1 || &file.spec != expected {
                    return Err(VisionError::Incompatible("fixture tokenizer descriptor"));
                }
                Ok(Self::FixtureBytes)
            }
            TokenizerFormat::NativeByteBpeV1 => NativeTokenizer::check(bytes, expected, vocab)
                .map(|native| Self::Native(Box::new(native))),
            TokenizerFormat::Unsupported => Err(VisionError::Unavailable(Component::Tokenizer)),
        }
    }

    pub(super) fn is_literal(&self, token: usize) -> bool {
        match self {
            Self::FixtureBytes => token < 256,
            Self::Native(native) => token < native.vocab && !native.added.contains(&(token as u32)),
        }
    }

    pub(super) fn encode(&self, text: &str) -> Result<Vec<usize>, VisionError> {
        match self {
            Self::FixtureBytes => Ok(text.bytes().map(usize::from).collect()),
            Self::Native(native) => native.encode(text),
        }
    }
}

#[derive(Deserialize)]
struct NativeDescription {
    version: String,
    added_tokens: Vec<NativeToken>,
    model: NativeBpe,
}

#[derive(Deserialize)]
struct NativeToken {
    id: u32,
    content: String,
    special: bool,
}

#[derive(Deserialize)]
struct NativeBpe {
    vocab: Vocab,
    merges: NativeMerges,
    dropout: Option<f32>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    fuse_unk: bool,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    ignore_merges: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum NativeMerges {
    Pairs(Merges),
    Legacy(Vec<String>),
}

impl NativeBpe {
    fn without_cache(self) -> Result<BPE, VisionError> {
        let merges = match self.merges {
            NativeMerges::Pairs(pairs) => pairs,
            NativeMerges::Legacy(lines) => lines
                .iter()
                .filter(|line| !line.starts_with("#version"))
                .map(|line| {
                    let Some((left, right)) = line.split_once(' ') else {
                        return Err(VisionError::Incompatible("native BPE merge"));
                    };
                    Ok((left.to_owned(), right.to_owned()))
                })
                .collect::<Result<Merges, _>>()?,
        };
        let mut builder = BPE::builder()
            .vocab_and_merges(self.vocab, merges)
            .cache_capacity(0)
            .fuse_unk(self.fuse_unk)
            .byte_fallback(self.byte_fallback)
            .ignore_merges(self.ignore_merges);
        if let Some(value) = self.dropout {
            builder = builder.dropout(value);
        }
        if let Some(value) = self.unk_token {
            builder = builder.unk_token(value);
        }
        if let Some(value) = self.continuing_subword_prefix {
            builder = builder.continuing_subword_prefix(value);
        }
        if let Some(value) = self.end_of_word_suffix {
            builder = builder.end_of_word_suffix(value);
        }
        builder.build().map_err(|_| VisionError::Incompatible("native BPE"))
    }
}

pub(super) struct NativeTokenizer {
    inner: tokenizers::Tokenizer,
    added: BTreeSet<u32>,
    symbols: BTreeMap<char, u8>,
    vocab: usize,
}

impl NativeTokenizer {
    fn check(bytes: &[u8], spec: &TokenizerSpec, vocab: usize) -> Result<Self, VisionError> {
        let declared: NativeDescription = serde_json::from_slice(bytes)
            .map_err(|_| VisionError::Incompatible("native BPE declaration"))?;
        let mut inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|_| VisionError::Incompatible("native tokenizer JSON"))?;
        if inner.get_vocab_size(true) != vocab
            || (0..vocab).any(|id| inner.id_to_token(id as u32).is_none())
            || inner.get_normalizer().is_some()
            || inner.get_truncation().is_some()
            || !matches!(inner.get_model(), ModelWrapper::BPE(bpe) if bpe.dropout.unwrap_or(0.0) == 0.0)
            || !matches!(inner.get_decoder(), Some(DecoderWrapper::ByteLevel(_)))
        {
            return Err(VisionError::Incompatible("native literal ByteLevel vocabulary"));
        }
        let added = check_native_additions(&declared.version, declared.added_tokens, spec, &inner)?;
        check_native_padding(spec, &inner)?;
        let symbols = byte_symbols();
        if symbols.keys().any(|symbol| {
            inner.token_to_id(&symbol.to_string()).is_none_or(|id| added.contains(&id))
        }) {
            return Err(VisionError::Incompatible("incomplete native byte alphabet"));
        }
        // Replace the deserialized model before any encode can populate its default cache.
        inner.with_model(ModelWrapper::BPE(declared.model.without_cache()?));
        inner.with_padding(None);
        inner.set_encode_special_tokens(true);
        let native = Self { inner, added, symbols, vocab };
        drop(native.encode("A \té\n")?);
        Ok(native)
    }

    fn encode(&self, text: &str) -> Result<Vec<usize>, VisionError> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|_| VisionError::Incompatible("native literal encoding"))?;
        let mut source = text.bytes();
        let ids = encoding.get_ids();
        for &id in ids {
            let token = self
                .inner
                .id_to_token(id)
                .filter(|token| !token.is_empty() && !self.added.contains(&id))
                .ok_or(VisionError::Incompatible("native literal added token"))?;
            for symbol in token.chars() {
                let byte = self
                    .symbols
                    .get(&symbol)
                    .copied()
                    .ok_or(VisionError::Incompatible("native literal byte symbol"))?;
                if source.next() != Some(byte) {
                    return Err(VisionError::Incompatible("native literal byte identity"));
                }
            }
        }
        if source.next().is_some()
            || encoding.get_attention_mask().len() != ids.len()
            || encoding.get_attention_mask().iter().any(|&active| active != 1)
        {
            return Err(VisionError::Incompatible("native literal length or padding"));
        }
        Ok(ids.iter().map(|&id| id as usize).collect())
    }
}

fn check_native_additions(
    version: &str,
    declarations: Vec<NativeToken>,
    spec: &TokenizerSpec,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<BTreeSet<u32>, VisionError> {
    let resolved = tokenizer.get_added_tokens_decoder();
    if version != "1.0" || declarations.len() != resolved.len() {
        return Err(VisionError::Incompatible("native tokenizer version or added tokens"));
    }
    let mut added = BTreeSet::new();
    let mut reserved = BTreeMap::new();
    for item in declarations {
        if !added.insert(item.id)
            || tokenizer.token_to_id(&item.content) != Some(item.id)
            || !resolved.get(&item.id).is_some_and(|actual| {
                actual.content == item.content && actual.special == item.special
            })
        {
            return Err(VisionError::Incompatible("native declared added-token identity"));
        }
        if item.special {
            reserved.insert(item.content, item.id as usize);
        }
    }
    if reserved != spec.special_ids {
        return Err(VisionError::Incompatible("native special or pad inventory"));
    }
    Ok(added)
}

fn check_native_padding(
    spec: &TokenizerSpec,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<(), VisionError> {
    const MAX: usize = 1_048_576;
    let Some(padding) = tokenizer.get_padding() else { return Ok(()) };
    let raw = match padding.strategy {
        PaddingStrategy::Fixed(length) => length,
        PaddingStrategy::BatchLongest => 0,
    };
    let rounded = match padding.pad_to_multiple_of {
        Some(multiple) if (1..=MAX).contains(&multiple) => raw.checked_next_multiple_of(multiple),
        Some(_) => None,
        None => Some(raw),
    };
    if !matches!(padding.direction, PaddingDirection::Right)
        || padding.pad_id as usize != spec.pad_id
        || spec.special_ids.get(&padding.pad_token) != Some(&spec.pad_id)
        || rounded.is_none_or(|length| length > MAX)
    {
        return Err(VisionError::Incompatible("native padding descriptor"));
    }
    Ok(())
}

// ByteLevel's reversible alphabet keeps printable ASCII and Latin-1 bytes and assigns
// the remaining bytes to consecutive Unicode scalars above the byte range.
pub(super) fn byte_symbols() -> BTreeMap<char, u8> {
    let mut escaped = 256u32..;
    (0..=u8::MAX)
        .filter_map(|byte| {
            let symbol = match byte {
                b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => Some(char::from(byte)),
                _ => escaped.next().and_then(char::from_u32),
            };
            symbol.map(|symbol| (symbol, byte))
        })
        .collect()
}

#[derive(Deserialize)]
struct EmbeddedDescriptor {
    cursus_format: String,
    cursus_config: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Default)]
struct TensorHeader {
    descriptor: Option<EmbeddedDescriptor>,
    tensors: BTreeMap<String, TensorEntry>,
}

impl<'de> Deserialize<'de> for TensorHeader {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct UniqueEntries;

        impl<'de> Visitor<'de> for UniqueEntries {
            type Value = TensorHeader;

            fn expecting(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                out.write_str("unique checkpoint metadata and tensor names")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                mut entries: M,
            ) -> Result<TensorHeader, M::Error> {
                let mut header = TensorHeader::default();
                while let Some(name) = entries.next_key::<String>()? {
                    if name == "__metadata__" {
                        if header.descriptor.is_some() {
                            return Err(M::Error::duplicate_field("__metadata__"));
                        }
                        header.descriptor = Some(entries.next_value()?);
                    } else if header.tensors.insert(name, entries.next_value()?).is_some() {
                        return Err(M::Error::custom("duplicate checkpoint tensor"));
                    }
                }
                Ok(header)
            }
        }

        deserializer.deserialize_map(UniqueEntries)
    }
}

fn check_checkpoint(bytes: Vec<u8>, expected: &LoopConfig) -> Result<LoopWeights, VisionError> {
    let size = bytes.first_chunk::<8>().ok_or(VisionError::Incompatible("checkpoint header"))?;
    let size = usize::try_from(u64::from_le_bytes(*size))
        .ok()
        .filter(|size| *size <= 1024 * 1024)
        .ok_or(VisionError::Incompatible("checkpoint header bound"))?;
    let end = 8 + size;
    let encoded =
        bytes.get(8..end).ok_or(VisionError::Incompatible("truncated checkpoint header"))?;
    let header: TensorHeader = serde_json::from_slice(encoded)
        .map_err(|_| VisionError::Incompatible("malformed or duplicate checkpoint entries"))?;
    let descriptor = header.descriptor.ok_or(VisionError::Incompatible("checkpoint descriptor"))?;
    if descriptor.cursus_format != format!("cursus-loop-v{LOOP_WEIGHTS_VERSION}") {
        return Err(VisionError::Incompatible("checkpoint version"));
    }
    let config: LoopConfig = serde_json::from_str(&descriptor.cursus_config)
        .map_err(|_| VisionError::Incompatible("stored decoder configuration"))?;
    if &config != expected {
        return Err(VisionError::Incompatible("stored decoder configuration"));
    }
    check_tensors(&header.tensors, &config, bytes.len() - end)?;
    Ok(LoopWeights { version: LOOP_WEIGHTS_VERSION, config, tensors: bytes })
}

fn check_tensors(
    tensors: &BTreeMap<String, TensorEntry>,
    config: &LoopConfig,
    payload: usize,
) -> Result<(), VisionError> {
    let expected = tensor_shapes(config)?;
    if tensors.len() != expected.len() {
        return Err(VisionError::Incompatible("native tensor inventory"));
    }
    let mut ranges = Vec::with_capacity(tensors.len());
    for (name, shape) in expected {
        let tensor = tensors.get(&name).ok_or(VisionError::Incompatible("native tensor name"))?;
        let extent = shape
            .iter()
            .try_fold(4usize, |bytes, dimension| bytes.checked_mul(*dimension))
            .ok_or(VisionError::Incompatible("native tensor size overflow"))?;
        let [start, end] = tensor.data_offsets;
        if tensor.shape != shape || tensor.dtype != "F32" || end.checked_sub(start) != Some(extent)
        {
            return Err(VisionError::Incompatible("native tensor shape, type or extent"));
        }
        ranges.push((start, end));
    }
    ranges.sort_unstable();
    let mut cursor = 0;
    for (start, end) in ranges {
        if start != cursor || end > payload {
            return Err(VisionError::Incompatible("native tensor data ranges"));
        }
        cursor = end;
    }
    if cursor != payload {
        return Err(VisionError::Incompatible("unclaimed native tensor bytes"));
    }
    Ok(())
}

fn tensor_shapes(config: &LoopConfig) -> Result<BTreeMap<String, Vec<usize>>, VisionError> {
    let counts = config.weights()?;
    let LoopConfig { vocab, width, kv_heads, head_dim, ff, .. } = *config;
    let mut inventory = BTreeMap::from([
        ("emb.weight".into(), vec![vocab, width]),
        ("norm.gamma".into(), vec![width]),
    ]);
    let blocks = ["lead".to_owned(), "tail".to_owned()]
        .into_iter()
        .chain((0..counts.stored_blocks - 2).map(|index| format!("middle.{index}")));
    for block in blocks {
        let tensors = [
            ("n1.gamma", vec![width]),
            ("n2.gamma", vec![width]),
            ("attn.qkv.weight", vec![width, width + 2 * kv_heads * head_dim]),
            ("attn.o.weight", vec![width, width]),
            ("mlp.gate_up.weight", vec![width, 2 * ff]),
            ("mlp.down.weight", vec![ff, width]),
        ];
        inventory
            .extend(tensors.into_iter().map(|(name, shape)| (format!("{block}.{name}"), shape)));
    }
    Ok(inventory)
}

#[cfg(test)]
impl Tokenizer {
    pub(super) fn native_bpe(&self) -> &BPE {
        let Self::Native(tokenizer) = self else { panic!("expected native tokenizer") };
        let ModelWrapper::BPE(model) = tokenizer.inner.get_model() else { panic!("expected BPE") };
        model
    }
}
