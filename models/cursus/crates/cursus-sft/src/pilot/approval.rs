use cursus_data::long_context::{self as lc, Origin, Partition, Stage};
use cursus_model::long_context::NATIVE_TOKENIZER_SHA256;
use cursus_train::manifest::sha256;
use serde::{Deserialize, Serialize};

use super::{Mode, PilotError, Result, ReviewedExclusion, deadline, exclusion};

/// Explicit caps reviewed with the exact request.
#[derive(Clone, Copy, Serialize)]
pub struct PilotLimits {
    /// Total declared UTF-8 bytes across the build, including declared transformations.
    pub corpus_bytes: u64,
    /// Maximum tokens in any whole trainer object.
    pub tokens_per_shard: usize,
}

/// One declaration and the external N-SOURCE control digest to bind into the input manifest.
pub struct PilotRequest<'a> {
    /// Exact ordered long-context build request with family and lineage metadata.
    pub plan: &'a lc::Plan,
    /// Independently approved N-SOURCE manifest SHA-256.
    pub control_sha256: &'a str,
    /// Bounded pilot limits.
    pub limits: PilotLimits,
    /// Opaque complete exclusion inventory with its custodian pin.
    pub reviewed_exclusion: ReviewedExclusion<'a>,
}

impl PilotRequest<'_> {
    /// Fingerprint the exact request and all data-side dependencies for an independent issuer.
    ///
    /// This digest alone grants no access. The issuer must verify provenance and operation,
    /// then publish its permit digest separately from the proposed build.
    pub fn intent_sha256(&self, trusted: &lc::Trusted<'_>) -> Result<String> {
        let intent = (
            "princeps-pilot-intent/1",
            self.plan,
            self.control_sha256,
            self.limits,
            trusted.grants_sha256,
            trusted.exclusion_sha256,
            self.reviewed_exclusion.expected_sha256,
            trusted.checker_revision,
            trusted.builder_revision,
        );
        Ok(sha256(&serde_json::to_vec(&intent)?))
    }
}

/// Source access granted for one exact operator request.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    /// Build and check a new pilot input.
    Build,
    /// Rebuild and check a persisted private pilot checkpoint.
    Resume,
}

/// Bytes and digest of the permit obtained through the independent owner authority.
#[derive(Clone, Copy)]
pub struct TrustedPermit<'a> {
    /// Exact metadata bytes issued in the pilot permit format.
    pub bytes: &'a [u8],
    /// Digest resolved from the independently controlled permit store.
    pub expected_sha256: &'a str,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Permit {
    pub version: u32,
    pub intent_sha256: String,
    pub operation: Operation,
    pub expires_unix: u64,
    pub checkpoint_sha256: Option<String>,
    // The reviewer establishes this by inspecting provenance, before permitting any read.
    pub independently_disjoint: bool,
}

pub(super) fn authorize(
    request: &PilotRequest<'_>,
    trusted: &lc::Trusted<'_>,
    permit: Option<TrustedPermit<'_>>,
    operation: Operation,
    prior: Option<&lc::Checkpoint>,
    mode: Mode,
) -> Result<u64> {
    let permit = permit.ok_or(PilotError::Refused("pilot input permit required"))?;
    if sha256(permit.bytes) != permit.expected_sha256 {
        return Err(PilotError::Refused("pilot permit differs from independent pin"));
    }
    let permit: Permit = serde_json::from_slice(permit.bytes)?;
    if permit.version != 1
        || permit.operation != operation
        || permit.intent_sha256 != request.intent_sha256(trusted)?
        || permit.expires_unix <= (trusted.clock)()
    {
        return Err(PilotError::Refused("pilot request, operation or permit expiry differs"));
    }
    if !permit.independently_disjoint {
        return Err(PilotError::Refused("independent provenance required for this pilot"));
    }
    if permit.checkpoint_sha256 != prior.map(resume_checkpoint_sha256).transpose()? {
        return Err(PilotError::Refused("resume checkpoint differs from the independent permit"));
    }
    check_metadata(request, mode)?;
    exclusion::require_complete(&request.reviewed_exclusion, trusted)?;
    let expires_unix = permit.expires_unix.min(deadline::earliest_source(request.plan, trusted)?);
    if (trusted.clock)() >= expires_unix {
        return Err(PilotError::Refused("pilot operation or source grant expired"));
    }
    Ok(expires_unix)
}

/// Compute the pre-read identity of the persisted builder manifest and scoped receipt.
///
/// The operator can pin this value in a resume permit. Resume still checks all stored token
/// objects and collision evidence against a fresh authorized rebuild.
pub fn resume_checkpoint_sha256(checkpoint: &lc::Checkpoint) -> Result<String> {
    let receipt =
        checkpoint.receipt.as_ref().ok_or(PilotError::Refused("missing resume receipt"))?;
    let identity = ("princeps-pilot-resume/1", sha256(&checkpoint.manifest), receipt);
    Ok(sha256(&serde_json::to_vec(&identity)?))
}

fn check_metadata(request: &PilotRequest<'_>, mode: Mode) -> Result<()> {
    let plan = request.plan;
    if !is_digest(request.control_sha256)
        || plan.training_stage != Stage::PilotPretraining
        || plan.development_stage != Stage::PilotDevelopment
    {
        return Err(PilotError::Refused("pinned N-SOURCE control and pilot stages required"));
    }
    let corpus_bytes = plan.materials.values().try_fold(0u64, |sum, item| {
        sum.checked_add(item.content.bytes)
            .ok_or(PilotError::Refused("pilot corpus byte count overflow"))
    })?;
    if corpus_bytes == 0
        || corpus_bytes > request.limits.corpus_bytes
        || request.limits.tokens_per_shard < 2
        || ![Partition::Training, Partition::Development]
            .into_iter()
            .all(|partition| plan.shards.iter().any(|shard| shard.partition == partition))
    {
        return Err(PilotError::Refused("pilot byte or token limit, or split inventory differs"));
    }
    if plan.shards.iter().flat_map(|shard| &shard.records).any(|record| record.weight != 1) {
        return Err(PilotError::Refused("pilot wire requires unit sampling weights"));
    }
    if plan.materials.values().any(|item| {
        item.origin == Origin::OpenModelCorpus && !matches!(item.form, lc::Form::PlainText)
    }) {
        return Err(PilotError::Refused("open model corpus permission covers plain text only"));
    }
    if matches!(mode, Mode::Production)
        && (plan.tokenizer.sha256 != NATIVE_TOKENIZER_SHA256
            || plan.materials.values().any(|item| item.origin == Origin::IndependentSynthetic))
    {
        return Err(PilotError::Refused(
            "pilot requires the pinned 32k tokenizer and live corpus origins",
        ));
    }
    Ok(())
}

pub(super) fn is_digest(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}
