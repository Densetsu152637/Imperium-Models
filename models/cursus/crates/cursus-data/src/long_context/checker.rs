//! Bridge exact Rust evidence to the N-EVIDENCE checker with caller-pinned revisions.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::admission::Admission;
use super::assemble::Document;
use super::model::{Form, ModelIdentity, Origin, Partition, Plan, Trusted, tokenizer_binding};
use super::{invalid, json_sha256, normalized_sha256, sha256};
use crate::error::{IoContext, Result};

const CHECKER_SOURCES: [&str; 4] = ["collision.py", "fingerprint.py", "provenance.py", "seal.py"];
const BOOTSTRAP: &str = include_str!("checker_bootstrap.py");
const PLAIN_TEXT: [(&str, &str); 1] = [("$content", "plain-text")];

/// Exact training-side JSONL and metadata carried in a private checkpoint.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub record_shards: Vec<String>,
    pub tokenizer_binding: String,
    pub lineage: Value,
    pub splits: BTreeMap<String, Vec<String>>,
}

/// Receipt returned by the pinned N-EVIDENCE checker.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub shards: Vec<String>,
    pub lineage: String,
    pub splits: BTreeMap<String, String>,
    pub exclusion_digest: String,
    pub checker_revision: String,
    pub records: usize,
    pub grant_sha256: String,
    pub tokenizer_binding_sha256: String,
    pub receipt: String,
}

/// Invoke a trusted local Python executable and a checked-out N-EVIDENCE checker.
pub struct Checker {
    python: PathBuf,
    directory: PathBuf,
}

impl Checker {
    /// Select a trusted Python executable and the local princeps-evidence source directory.
    pub fn new(python: impl Into<PathBuf>, directory: impl Into<PathBuf>) -> Self {
        Self { python: python.into(), directory: directory.into() }
    }

    /// Recompute the compiled-by-convention checker revision from the four local sources.
    pub fn source_revision(directory: &Path) -> Result<String> {
        sources_revision(&sources(directory)?)
    }

    pub(super) fn preflight(&self, trusted: &Trusted<'_>) -> Result<()> {
        let response = self.invoke(&request("preflight", trusted), trusted.checker_revision)?;
        if response["checker_revision"] != trusted.checker_revision {
            return Err(invalid("missing pinned collision preflight"));
        }
        Ok(())
    }

    /// Check exact scoped evidence and return a collision receipt without token artifacts.
    pub fn clear(&self, evidence: &Evidence, trusted: &Trusted<'_>) -> Result<Receipt> {
        self.collision("build", evidence, trusted, None)
    }

    /// Verify the exact checkpoint evidence, including grant and sealed exclusion pins.
    pub fn verify(
        &self,
        evidence: &Evidence,
        receipt: &Receipt,
        trusted: &Trusted<'_>,
    ) -> Result<()> {
        let current = self.collision("verify", evidence, trusted, Some(receipt))?;
        if &current != receipt {
            return Err(invalid("collision verify returned a changed receipt"));
        }
        Ok(())
    }

    fn collision(
        &self,
        action: &str,
        evidence: &Evidence,
        trusted: &Trusted<'_>,
        receipt: Option<&Receipt>,
    ) -> Result<Receipt> {
        let mut payload = request(action, trusted);
        payload["shards"] = json!(evidence.record_shards);
        payload["lineage"] = evidence.lineage.clone();
        payload["tokenizer_binding"] = json!(evidence.tokenizer_binding);
        payload["splits"] = json!(evidence.splits);
        payload["receipt"] = json!(receipt);
        payload["grants"] = json!(
            std::str::from_utf8(trusted.grants)
                .map_err(|_| invalid("grant record is not UTF-8"))?
        );
        payload["grant_sha256"] = json!(trusted.grants_sha256);
        payload["now_unix"] = json!(trusted.now_unix());
        let receipt: Receipt =
            serde_json::from_value(self.invoke(&payload, trusted.checker_revision)?)?;
        let hashes: Vec<_> =
            evidence.record_shards.iter().map(|row| sha256(row.as_bytes())).collect();
        if receipt.shards != hashes
            || receipt.exclusion_digest != trusted.exclusion_sha256
            || receipt.checker_revision != trusted.checker_revision
            || receipt.grant_sha256 != trusted.grants_sha256
            || receipt.tokenizer_binding_sha256 != sha256(evidence.tokenizer_binding.as_bytes())
        {
            return Err(invalid("collision receipt does not describe the exact pinned request"));
        }
        Ok(receipt)
    }

    fn invoke(&self, payload: &Value, expected_revision: &str) -> Result<Value> {
        let sources = sources(&self.directory)?;
        if sources_revision(&sources)? != expected_revision {
            return Err(invalid("collision checker source revision differs from trusted pin"));
        }
        let bytes = serde_json::to_vec(&json!({ "sources": sources, "payload": payload }))?;
        let mut child = Command::new(&self.python)
            .args(["-I", "-S", "-B", "-c", BOOTSTRAP, expected_revision])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .ctx("starting pinned collision checker")?;
        let sent = child
            .stdin
            .take()
            .ok_or_else(|| invalid("missing collision checker input pipe"))
            .and_then(|mut pipe| pipe.write_all(&bytes).ctx("sending collision checker input"));
        let output = child.wait_with_output().ctx("waiting for collision checker")?;
        if !output.status.success() {
            let reason = String::from_utf8_lossy(&output.stderr);
            return Err(invalid(format!("collision check refused: {}", reason.trim())));
        }
        sent?;
        serde_json::from_slice(&output.stdout).map_err(Into::into)
    }
}

fn sources(directory: &Path) -> Result<BTreeMap<&'static str, String>> {
    CHECKER_SOURCES
        .into_iter()
        .map(|name| {
            let source = std::fs::read_to_string(directory.join(name))
                .ctx("reading pinned checker source")?;
            Ok((name, source))
        })
        .collect()
}

fn sources_revision(sources: &BTreeMap<&str, String>) -> Result<String> {
    let inventory: Vec<_> = CHECKER_SOURCES
        .iter()
        .map(|&name| format!("{name} {}", normalized_sha256(sources[name].as_bytes())))
        .collect();
    json_sha256(&inventory)
}

fn request(action: &str, trusted: &Trusted<'_>) -> Value {
    json!({
        "action": action,
        "checker_revision": trusted.checker_revision,
        "exclusion": trusted.exclusion,
        "exclusion_digest": trusted.exclusion_sha256,
    })
}

pub(super) fn evidence(
    plan: &Plan,
    admission: &Admission<'_>,
    documents: &BTreeMap<&str, Document>,
) -> Result<Evidence> {
    let mut shards = [String::new(), String::new()];
    let mut ids = [Vec::new(), Vec::new()];
    let mut lineage = serde_json::Map::new();
    for &id in &admission.bindings.order {
        let item = &plan.materials[id];
        let document = &documents[id];
        let split = match admission.groups[id] {
            Partition::Training => 0,
            Partition::Development => 1,
            Partition::Confirmation | Partition::Final => {
                return Err(invalid("sealed record reached collision input"));
            }
        };
        shards[split].push_str(&serde_json::to_string(&record(id, item, document))?);
        shards[split].push('\n');
        ids[split].push(id.to_owned());
        lineage.insert(id.to_owned(), lineage_entry(plan, admission, id, document)?);
    }
    Ok(Evidence {
        tokenizer_binding: tokenizer_binding(&plan.tokenizer)?,
        record_shards: shards.into_iter().filter(|shard| !shard.is_empty()).collect(),
        lineage: Value::Object(lineage),
        splits: ["training".to_owned(), "development".to_owned()].into_iter().zip(ids).collect(),
    })
}

fn record(id: &str, item: &super::model::Material, document: &Document) -> Value {
    let (ops, edges) = match &item.form {
        Form::PlainText => (json!(PLAIN_TEXT), json!([])),
        Form::Workflow { ops, edges } => (json!(ops.iter().collect::<Vec<_>>()), json!(edges)),
    };
    json!({
        "id": id,
        "family": item.family,
        "ancestry": document.lineage_keys,
        "category": item.origin,
        "content": document.content,
        "ops": ops,
        "edges": edges,
    })
}

fn lineage_entry(
    plan: &Plan,
    admission: &Admission<'_>,
    id: &str,
    document: &Document,
) -> Result<Value> {
    let item = &plan.materials[id];
    let binding = &admission.bindings.by_id[id];
    let (permission_use, stage) = plan.scope(admission.groups[id])?;
    let mut lineage = json!({
        "material_binding": binding.declaration,
        "permission_use": permission_use,
        "stage": stage,
        "source": item.source,
        "revision": item.revision,
        "licence": item.licence,
        "transforms": item.transforms,
        "inputs": document.ancestry.iter().filter(|key| key.as_str() != id).collect::<Vec<_>>(),
        "parents": item.storage.inputs(),
    });
    if item.origin == Origin::OpenModelCorpus {
        let mut corpus = json!(ModelIdentity::from(item));
        corpus["fingerprint"] = json!(binding.fingerprint);
        lineage["model_corpus"] = corpus;
    }
    Ok(lineage)
}
