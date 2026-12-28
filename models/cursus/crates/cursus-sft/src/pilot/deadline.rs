use std::collections::BTreeSet;

use cursus_data::long_context::{self as lc, Partition, PermissionUse, Stage};
use cursus_train::manifest::sha256;

use super::{PilotError, Result};

/// Preserve the exact applicable deadlines beyond the released builder's approval lifetime.
/// The builder still verifies the grant records, model tuples, provenance, and all reads.
pub(super) fn earliest_source(plan: &lc::Plan, trusted: &lc::Trusted<'_>) -> Result<u64> {
    if sha256(trusted.grants) != trusted.grants_sha256 {
        return Err(PilotError::Refused(
            "source grant record differs from independently pinned digest",
        ));
    }
    let record: lc::GrantRecord = serde_json::from_slice(trusted.grants)?;
    if record.version != lc::GRANT_VERSION {
        return Err(PilotError::Refused("unknown source grant record version"));
    }
    let fingerprints = lc::fingerprint_materials(plan)?;
    let mut required = BTreeSet::from([(
        lc::tokenizer_fingerprint(&plan.tokenizer)?,
        PermissionUse::Build,
        Stage::Tokenizer,
    )]);
    for (id, fingerprint) in fingerprints {
        let family = &plan.materials[&id].family;
        let partition = plan
            .families
            .get(family)
            .ok_or(PilotError::Refused("source has no approved family"))?
            .partition;
        let (use_, stage) = match partition {
            Partition::Training => (PermissionUse::Training, plan.training_stage),
            Partition::Development => (PermissionUse::Evaluation, plan.development_stage),
            Partition::Confirmation | Partition::Final => {
                return Err(PilotError::Refused("sealed partitions cannot supply pilot material"));
            }
        };
        required.insert((fingerprint, use_, stage));
    }

    let mut deadline = u64::MAX;
    for entry in record.entries {
        if required.remove(&(entry.fingerprint, entry.permission_use, entry.stage)) {
            deadline = deadline.min(entry.expires_unix);
        }
    }
    if !required.is_empty() {
        return Err(PilotError::Refused("absent or stale fingerprint/use/stage grant"));
    }
    Ok(deadline)
}
