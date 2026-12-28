use std::collections::BTreeSet;

use cursus_data::long_context::Trusted;
use cursus_train::manifest::sha256;
use serde::Deserialize;

use super::{PilotError, Result, approval::is_digest, projection::canonical_digest};

/// Custodian-reviewed complete exclusion inventory and its independent exact-byte pin.
///
/// Each category contains only opaque hashes of the approved seal entries. Neither the
/// candidate seal nor the operation permit supplies this custodian pin.
pub struct ReviewedExclusion<'a> {
    /// The versioned inventory bytes reviewed by the exclusion custodian.
    pub bytes: &'a [u8],
    /// The expected SHA-256 from the independent inventory store.
    pub expected_sha256: &'a str,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inventory {
    version: String,
    seal_sha256: String,
    confirmation: Vec<String>,
    #[serde(rename = "final")]
    final_set: Vec<String>,
    reserved: Vec<String>,
}

pub(super) fn require_complete(
    approved: &ReviewedExclusion<'_>,
    trusted: &Trusted<'_>,
) -> Result<()> {
    if sha256(approved.bytes) != approved.expected_sha256 {
        return Err(PilotError::Refused("exclusion inventory differs from independent pin"));
    }
    let inventory: Inventory = serde_json::from_slice(approved.bytes)?;
    if inventory.version != "princeps-pilot-exclusion-inventory/1" {
        return Err(PilotError::Refused("unknown pilot exclusion inventory version"));
    }
    let actual = actual_entries(trusted, &inventory.seal_sha256)?;
    let mut expected = BTreeSet::new();
    for partition in [inventory.confirmation, inventory.final_set, inventory.reserved] {
        if partition.is_empty() {
            return Err(PilotError::Refused("reviewed exclusion partition is empty"));
        }
        for digest in partition {
            if !is_digest(&digest) || !expected.insert(digest) {
                return Err(PilotError::Refused(
                    "reviewed exclusion entries overlap or are invalid",
                ));
            }
        }
    }
    if expected != actual {
        return Err(PilotError::Refused(
            "seal does not cover the complete reviewed exclusion inventory",
        ));
    }
    Ok(())
}

fn actual_entries(trusted: &Trusted<'_>, reviewed_seal_sha256: &str) -> Result<BTreeSet<String>> {
    let entries = trusted.exclusion["entries"]
        .as_array()
        .filter(|entries| !entries.is_empty())
        .ok_or(PilotError::Refused("pilot exclusion seal must contain reviewed entries"))?;
    let seal_sha256 = canonical_digest(trusted.exclusion)?;
    if seal_sha256 != trusted.exclusion_sha256 || seal_sha256 != reviewed_seal_sha256 {
        return Err(PilotError::Refused(
            "pilot exclusion seal differs from the reviewed inventory",
        ));
    }
    let digests = entries.iter().map(canonical_digest).collect::<Result<BTreeSet<_>>>()?;
    if digests.len() != entries.len() {
        return Err(PilotError::Refused("pilot exclusion seal repeats an entry"));
    }
    Ok(digests)
}
