//! Licensed long-context corpora assembled from local, independently granted bytes.

mod admission;
mod artifact;
mod assemble;
mod authority;
mod checker;
mod model;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

pub use authority::{GRANT_VERSION, LocalReader, Reader};
pub use checker::{Checker, Evidence, Receipt};
pub use model::{
    ContentPin, Family, Form, Grant, GrantRecord, Join, LocalFile, Material, ModelIdentity, Origin,
    Partition, PermissionUse, Plan, Sample, Shard, Stage, Storage, Trusted, Unavailable,
    UnavailableStatus, fingerprint_materials, material_fingerprint, tokenizer_fingerprint, utc_now,
};

use crate::error::{Error, Result};
use crate::tokenizer::RawText;

/// Private checkpoint. It includes granted source text and must be stored separately from metadata.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    pub manifest: Vec<u8>,
    pub collision: Evidence,
    pub receipt: Option<Receipt>,
    pub token_shards: Vec<Vec<u8>>,
}

/// Artifacts that completed provenance, permissions, collision and byte round-trip checks.
pub struct VerifiedBuild {
    checkpoint: Checkpoint,
    approval: authority::Approval,
}

impl VerifiedBuild {
    /// Publish metadata and aggregates only.
    pub fn manifest(&self) -> &[u8] {
        &self.checkpoint.manifest
    }

    /// Access the locally consumable token shards.
    pub fn token_shards(&self) -> &[Vec<u8>] {
        &self.checkpoint.token_shards
    }

    /// Export the private checkpoint for a resumed build with fresh grants and checks.
    pub fn into_checkpoint(self) -> Checkpoint {
        self.checkpoint
    }
}

/// Compile-time digest of the builder sources and policy that produce these shards.
pub fn builder_revision() -> Result<String> {
    let sources = [
        include_bytes!("mod.rs").as_slice(),
        include_bytes!("admission.rs").as_slice(),
        include_bytes!("artifact.rs").as_slice(),
        include_bytes!("assemble.rs").as_slice(),
        include_bytes!("authority.rs").as_slice(),
        include_bytes!("checker.rs").as_slice(),
        include_bytes!("checker_bootstrap.py").as_slice(),
        include_bytes!("../tokenizer.rs").as_slice(),
        include_bytes!("model.rs").as_slice(),
        artifact::STRATA.as_bytes(),
        include_bytes!("../../../../configs/princeps-long-context/recheck-triggers.json")
            .as_slice(),
    ];
    json_sha256(&sources.map(normalized_sha256))
}

/// Build locally with independently pinned grants, a seal, and exact source bytes.
pub fn build(
    plan: &Plan,
    trusted: &Trusted<'_>,
    reader: &impl Reader,
    checker: &Checker,
) -> Result<VerifiedBuild> {
    if builder_revision()? != trusted.builder_revision {
        return Err(invalid("builder revision differs from trusted pin"));
    }
    let grants = authority::Grants::load(trusted)?;
    let admission = admission::validate(plan, &grants)?;
    checker.preflight(trusted)?;
    let tokenizer = authority::checked_read(
        reader,
        &plan.tokenizer,
        "tokenizer",
        admission.tokenizer,
        trusted,
    )?;
    let tokenizer = lossless_tokenizer(&tokenizer)?;
    let documents = assemble::assemble(plan, &admission, reader, trusted)?;
    admission.require_live(trusted.now_unix())?;
    let collision = checker::evidence(plan, &admission, &documents)?;
    let receipt = checker.clear(&collision, trusted)?;
    let packed = artifact::pack(plan, &documents, &tokenizer, &receipt, trusted)?;
    let approval = admission.earliest_expiry();
    approval.require_live("build", trusted.now_unix())?;
    Ok(VerifiedBuild {
        approval,
        checkpoint: Checkpoint {
            manifest: packed.manifest,
            collision,
            receipt: Some(receipt),
            token_shards: packed.token_shards,
        },
    })
}

fn lossless_tokenizer(bytes: &[u8]) -> Result<RawText> {
    let config: serde_json::Value = serde_json::from_slice(bytes)?;
    let dropout = &config["model"]["dropout"];
    if config["model"]["type"] != "BPE"
        || !config["truncation"].is_null()
        || !config["padding"].is_null()
        || (!dropout.is_null() && dropout.as_f64() != Some(0.0))
    {
        return Err(invalid("tokenizer requires deterministic BPE without padding or truncation"));
    }
    let tokenizer =
        Tokenizer::from_bytes(bytes).map_err(|error| Error::Tokenizer(error.to_string()))?;
    RawText::new(&tokenizer)
}

/// Rebuild and compare every persisted byte. Stale or incomplete checkpoints cannot be consumed.
pub fn resume(
    plan: &Plan,
    trusted: &Trusted<'_>,
    reader: &impl Reader,
    checker: &Checker,
    checkpoint: &Checkpoint,
) -> Result<VerifiedBuild> {
    let receipt =
        checkpoint.receipt.as_ref().ok_or_else(|| invalid("missing collision receipt"))?;
    let rebuilt = build(plan, trusted, reader, checker)?;
    if rebuilt.checkpoint.collision != checkpoint.collision {
        return Err(invalid("stale checkpoint collision evidence after complete rebuild"));
    }
    checker.verify(&rebuilt.checkpoint.collision, receipt, trusted)?;
    if &rebuilt.checkpoint != checkpoint {
        return Err(invalid("stale checkpoint after complete rebuild"));
    }
    rebuilt.approval.require_live("resume", trusted.now_unix())?;
    Ok(rebuilt)
}

pub(super) fn invalid(reason: impl Into<String>) -> Error {
    Error::Data(reason.into())
}

pub(super) fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub(super) fn normalized_sha256(bytes: &[u8]) -> String {
    sha256(String::from_utf8_lossy(bytes).replace("\r\n", "\n").as_bytes())
}

pub(super) fn json_sha256(data: &impl Serialize) -> Result<String> {
    Ok(sha256(&serde_json::to_vec(data)?))
}

pub(super) fn valid_sha256(hash: &str) -> bool {
    hash.len() == 64
        && hash.bytes().all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}
