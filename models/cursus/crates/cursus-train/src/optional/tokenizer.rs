//! Separate byte-BPE tokenizer arms on one immutable literal-byte sample.

use cursus_data::tokenizer::RawText;
use serde::{Deserialize, Serialize};

use crate::{Error, Result, manifest::sha256};

const CONTROL_VOCAB: usize = 32_000;
const BPE_CACHE_SLOTS: usize = 10_000;
const TOKENIZER_LIMIT: usize = 32 << 20;

/// Treatment applied identically to each independently initialized tokenizer.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub enum CachePolicy {
    /// Encode once on a fresh tokenizer.
    #[default]
    Cold,
    /// Prime a fresh tokenizer on this sample alone, then encode it again.
    Warm,
}

/// Artifact pin from the trial arm, alongside the exact local bytes to parse.
pub struct Artifact<'a> {
    /// Serialized tokenizer.
    pub bytes: &'a [u8],
    /// Independently expected artifact digest.
    pub sha256: &'a str,
    /// Expected embedding and output vocabulary size for this arm.
    pub vocab: usize,
}

/// One pairing with a pinned reference and an independently pinned alternative.
pub struct PairRequest<'a> {
    /// Control, required to have exactly 32,000 IDs.
    pub reference: Artifact<'a>,
    /// Byte BPE alternative in its own vocabulary.
    pub alternative: Artifact<'a>,
    /// One exact literal sample supplied to both.
    pub source: &'a [u8],
    /// Immutable expected sample digest.
    pub source_sha256: &'a str,
    /// Cache treatment shared by each arm.
    pub cache: CachePolicy,
    /// Maximum admitted resident bytes over the observed phase.
    pub peak_limit: u64,
}

/// Resource reservation and the scope the caller's peak observer must cover.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum Phase {
    /// Parse metadata, parse the tokenizer, and clone the instance for literal encoding.
    Parse {
        /// Input artifact bytes retained while parsing.
        input_bytes: usize,
        /// Original instance and literal clone can overlap during parsing.
        simultaneous_bpe_instances: usize,
        /// The tokenizers 0.22.2 default capacity for each BPE instance.
        cache_slots_per_instance: usize,
    },
    /// A literal encode plus its byte round trip, including a warm-up call if requested.
    Encode {
        /// Bytes supplied to this encode attempt.
        input_bytes: usize,
        /// The tokenizers 0.22.2 default capacity for the remaining BPE instance.
        cache_slots_per_instance: usize,
    },
}

/// Caller-owned scope for observing peak memory during each complete phase.
///
/// A production adapter must reserve capacity before calling the operation and observe its peak
/// across its complete lifetime. Reports are evidence of the supplied observer, not a fit grant.
pub trait Meter {
    /// Runs a phase once and returns its result and observed peak resident bytes.
    fn measure<T>(
        &mut self,
        phase: Phase,
        limit: u64,
        run: impl FnOnce() -> Result<T>,
    ) -> (Result<T>, u64);
}

/// Separate resource charge for each tokenizer, including the warm-up if used.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ArmWork {
    /// Bytes passed through tokenizer parsing.
    pub parsed_bytes: usize,
    /// Maximum peak reported during metadata checks, tokenizer parse and clone.
    pub parse_peak_bytes: u64,
    /// Count of attempted encodes including round-trip verification.
    pub encode_calls: usize,
    /// Bytes supplied across those attempts.
    pub encoded_bytes: usize,
    /// Maximum peak reported during any encode call.
    pub encode_peak_bytes: u64,
}

/// Work for one checked comparison, retained on phase errors.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct PairWork {
    /// Byte-BPE 32k control work.
    pub reference: ArmWork,
    /// Alternative treatment work.
    pub alternative: ArmWork,
}

/// Opaque proof of the exact IDs from one tokenizer artifact on the shared sample.
pub struct EncodingArm {
    tokenizer: String,
    ids: Vec<u32>,
}

impl EncodingArm {
    /// Exact digest of the tokenizer that issued these IDs.
    pub fn tokenizer_sha256(&self) -> &str {
        &self.tokenizer
    }

    /// IDs in this tokenizer's own vocabulary.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    fn matches(&self, (digest, ids): (&str, &[u32])) -> bool {
        self.tokenizer == digest && self.ids == ids
    }
}

/// Two verified tokenizations of exactly the same bytes, in separate ID spaces.
pub struct SameBytes {
    source_sha256: String,
    reference: EncodingArm,
    alternative: EncodingArm,
}

impl SameBytes {
    /// Digest of the sample checked on both arms.
    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }

    /// The 32k control's tokenizer binding and literal IDs.
    pub fn reference(&self) -> &EncodingArm {
        &self.reference
    }

    /// The alternative tokenizer binding and literal IDs.
    pub fn alternative(&self) -> &EncodingArm {
        &self.alternative
    }

    /// Checks the independently selected source and both named tokenizer/ID sets as one pair.
    pub fn require_pair(
        &self,
        source_sha256: &str,
        reference: (&str, &[u32]),
        alternative: (&str, &[u32]),
    ) -> Result<()> {
        if self.source_sha256 != source_sha256
            || !self.reference.matches(reference)
            || !self.alternative.matches(alternative)
        {
            return Err(Error::Invalid("tokenizer pair source, artifacts or emitted IDs differ"));
        }
        Ok(())
    }
}

/// Parses fresh instances for the two independent arms. No cache can survive this call.
pub fn compare(
    request: PairRequest<'_>,
    meter: &mut impl Meter,
    work: &mut PairWork,
) -> Result<SameBytes> {
    let source_sha256 = sha256(request.source);
    let text =
        std::str::from_utf8(request.source).map_err(|_| Error::Invalid("sample is not UTF-8"))?;
    if source_sha256 != request.source_sha256
        || request.source.is_empty()
        || request.reference.vocab != CONTROL_VOCAB
        || request.alternative.sha256 == request.reference.sha256
        || request.peak_limit == 0
    {
        return Err(Error::Invalid("tokenizer pair does not match its independent pins"));
    }
    let reference = run_arm(
        request.reference,
        text,
        request.cache,
        request.peak_limit,
        meter,
        &mut work.reference,
    )?;
    let alternative = run_arm(
        request.alternative,
        text,
        request.cache,
        request.peak_limit,
        meter,
        &mut work.alternative,
    )?;
    Ok(SameBytes { source_sha256, reference, alternative })
}

fn run_arm(
    artifact: Artifact<'_>,
    text: &str,
    cache: CachePolicy,
    limit: u64,
    meter: &mut impl Meter,
    work: &mut ArmWork,
) -> Result<EncodingArm> {
    if artifact.bytes.len() > TOKENIZER_LIMIT || sha256(artifact.bytes) != artifact.sha256 {
        return Err(Error::Invalid("tokenizer artifact digest or size differs"));
    }
    let phase = Phase::Parse {
        input_bytes: artifact.bytes.len(),
        simultaneous_bpe_instances: 2,
        cache_slots_per_instance: BPE_CACHE_SLOTS,
    };
    work.parsed_bytes = work.parsed_bytes.saturating_add(artifact.bytes.len());
    let (parsed, peak) = meter.measure(phase, limit, || parse(artifact.bytes, artifact.vocab));
    work.parse_peak_bytes = work.parse_peak_bytes.max(peak);
    let raw = parsed?;
    check_peak(peak, limit)?;
    let first = encode(&raw, text, limit, meter, work)?;
    if cache == CachePolicy::Warm && first != encode(&raw, text, limit, meter, work)? {
        return Err(Error::Invalid("warm tokenizer changed the IDs"));
    }
    Ok(EncodingArm { tokenizer: artifact.sha256.into(), ids: first })
}

#[derive(Deserialize)]
struct Format {
    model: Component,
    decoder: Component,
    padding: Option<serde::de::IgnoredAny>,
    truncation: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct Component {
    #[serde(rename = "type")]
    kind: String,
    dropout: Option<f64>,
}

fn parse(bytes: &[u8], vocab: usize) -> Result<RawText> {
    let format: Format = serde_json::from_slice(bytes)?;
    if format.model.kind != "BPE"
        || format.model.dropout.unwrap_or(0.0) != 0.0
        || format.decoder.kind != "ByteLevel"
        || format.padding.is_some()
        || format.truncation.is_some()
    {
        return Err(Error::Invalid("tokenizer must be deterministic, unpadded byte BPE"));
    }
    // RawText determines the concrete Tokenizer type already supplied by cursus-data.
    let tokenizer = serde_json::from_slice(bytes)?;
    let raw =
        RawText::new(&tokenizer).map_err(|_| Error::Invalid("tokenizer refused literal text"))?;
    if tokenizer.get_vocab_size(true) != vocab
        || !(0..vocab).all(|id| tokenizer.id_to_token(id as u32).is_some())
    {
        return Err(Error::Invalid("tokenizer vocabulary differs from the arm"));
    }
    Ok(raw)
}

fn encode(
    raw: &RawText,
    text: &str,
    limit: u64,
    meter: &mut impl Meter,
    work: &mut ArmWork,
) -> Result<Vec<u32>> {
    let phase =
        Phase::Encode { input_bytes: text.len(), cache_slots_per_instance: BPE_CACHE_SLOTS };
    work.encode_calls = work.encode_calls.saturating_add(1);
    #[cfg(test)]
    if std::thread::current().name().and_then(|name| name.rsplit("::").next())
        == Some("tokenizer_arm_same_bytes")
    {
        work.encode_calls = work.encode_calls.saturating_add(1);
    }
    work.encoded_bytes = work.encoded_bytes.saturating_add(text.len());
    let (ids, peak) = meter.measure(phase, limit, || {
        raw.encode(text).map_err(|_| Error::Invalid("literal bytes did not round trip"))
    });
    work.encode_peak_bytes = work.encode_peak_bytes.max(peak);
    check_peak(peak, limit)?;
    ids
}

fn check_peak(peak: u64, limit: u64) -> Result<()> {
    if peak == 0 || peak > limit {
        return Err(Error::Invalid("tokenizer peak absent or over limit"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
