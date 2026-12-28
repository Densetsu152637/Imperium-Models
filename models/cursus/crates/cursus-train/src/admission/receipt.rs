use std::collections::BTreeMap;
use std::fmt::Write;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use crate::{
    Error, Result,
    manifest::{InputManifest, Origin, Partition, RunManifest, is_digest, sha256},
};

/// The scoped checker binds these approvals for all corpus origins it admits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenTextPins {
    /// Digest of the source clearance held apart from the presented run.
    pub grant_sha256: String,
    /// Digest of the approved immutable tokenizer/build binding.
    pub tokenizer_binding_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EvidenceReceipt {
    checker_revision: String,
    exclusion_digest: String,
    lineage: String,
    records: usize,
    receipt: String,
    shards: Vec<String>,
    splits: Splits,
    #[serde(default, deserialize_with = "present_string")]
    grant_sha256: Option<String>,
    #[serde(default, deserialize_with = "present_string")]
    tokenizer_binding_sha256: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Splits {
    development: String,
    training: String,
}

fn present_string<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error> {
    String::deserialize(deserializer).map(Some)
}

impl EvidenceReceipt {
    pub(super) fn check(
        self,
        run: &RunManifest,
        input: &InputManifest,
    ) -> Result<Option<OpenTextPins>> {
        let model_text =
            input.sources.iter().any(|source| source.origin == Origin::OpenModelWritten);
        let scoped = match (&self.grant_sha256, &self.tokenizer_binding_sha256, model_text) {
            (None, None, false) => None,
            (Some(grant), Some(binding), _) if is_digest(grant) && is_digest(binding) => {
                Some(OpenTextPins {
                    grant_sha256: grant.clone(),
                    tokenizer_binding_sha256: binding.clone(),
                })
            }
            _ => {
                return Err(Error::Admission(
                    "the receipt variant does not clear this corpus origin",
                ));
            }
        };
        let records = input.record_shards.iter().flat_map(|shard| &shard.record_ids).count();
        if !is_digest(&self.checker_revision)
            || self.checker_revision != run.checker_revision
            || self.exclusion_digest != run.exclusion_sha256
            || self.lineage != input.lineage_sha256
            || self.records != records
            || !self
                .shards
                .iter()
                .map(String::as_str)
                .eq(input.record_shards.iter().map(|shard| shard.sha256.as_str()))
            || self.splits.training != partition_digest(input, Partition::Train)?
            || self.splits.development != partition_digest(input, Partition::Development)?
            || self.receipt != run.evidence_sha256
            || self.receipt != digest(&self.body(scoped.as_ref()))?
        {
            return Err(Error::Admission("the collision receipt does not cover this evidence"));
        }
        Ok(scoped)
    }

    fn body(&self, scoped: Option<&OpenTextPins>) -> BTreeMap<&str, Value> {
        let mut body = BTreeMap::from([
            ("checker_revision", json!(self.checker_revision)),
            ("exclusion_digest", json!(self.exclusion_digest)),
            ("lineage", json!(self.lineage)),
            ("records", json!(self.records)),
            ("shards", json!(self.shards)),
            ("splits", json!(self.splits)),
        ]);
        if let Some(pins) = scoped {
            body.insert("grant_sha256", json!(pins.grant_sha256));
            body.insert("tokenizer_binding_sha256", json!(pins.tokenizer_binding_sha256));
        }
        body
    }
}

pub(crate) fn partition_digest(input: &InputManifest, partition: Partition) -> Result<String> {
    let ids = input
        .record_shards
        .iter()
        .filter(|shard| shard.partition == partition)
        .flat_map(|shard| &shard.record_ids)
        .collect::<Vec<_>>();
    let actual = digest(&ids)?;
    if input.partitions.iter().find(|pin| pin.partition == partition).map(|pin| &pin.sha256)
        != Some(&actual)
    {
        return Err(Error::Admission("record order or split digest differs"));
    }
    Ok(actual)
}

/// Bind the independently checked graph and builder output to the exact checker receipt.
pub(super) fn checked_input(evidence_sha256: &str, input: &InputManifest) -> Result<String> {
    digest(&json!({"evidence_sha256": evidence_sha256, "input": input}))
}

// N-EVIDENCE uses json.dumps(sort_keys=True,separators=(',',':'),ensure_ascii=True).
pub(crate) fn digest(value: &impl Serialize) -> Result<String> {
    let mut canonical = serde_json::to_value(value)?;
    canonical.sort_all_objects();
    let json = serde_json::to_string(&canonical)?;
    let mut ascii = String::with_capacity(json.len());
    for ch in json.chars() {
        if ch <= '~' {
            ascii.push(ch);
        } else {
            for unit in ch.encode_utf16(&mut [0; 2]) {
                let _ = write!(ascii, "\\u{unit:04x}");
            }
        }
    }
    Ok(sha256(ascii.as_bytes()))
}
