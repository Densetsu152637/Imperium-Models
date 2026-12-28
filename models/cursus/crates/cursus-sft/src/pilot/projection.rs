use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use cursus_data::long_context::{self as lc, Evidence, Receipt, Storage, VerifiedBuild};
use cursus_train::manifest::{
    ByteRange, InputManifest, Origin, Partition, PartitionPin, RecordShard, Source, TokenShard,
    Tokenizer, sha256,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    CheckedPilot, PilotError, PilotRequest, Result,
    positions::{self, Layout},
};

pub(super) fn project(
    request: &PilotRequest<'_>,
    trusted: &lc::Trusted<'_>,
    build: VerifiedBuild,
    tokenizer: Tokenizer,
) -> Result<CheckedPilot> {
    let checkpoint = build.into_checkpoint();
    let receipt = checkpoint.receipt.as_ref().ok_or(PilotError::Refused("missing receipt"))?;
    let evidence = &checkpoint.collision;
    check_evidence(request, trusted, evidence, receipt)?;
    let sources = project_sources(request.plan, evidence, receipt)?;
    let (record_shards, partitions) = project_records(request.plan, evidence, receipt)?;
    let TokenProjection { token_shards, train_layouts } =
        project_tokens(request, trusted, receipt, &record_shards, &checkpoint, &tokenizer)?;
    let input = InputManifest {
        version: 1,
        control_sha256: request.control_sha256.into(),
        lineage_sha256: receipt.lineage.clone(),
        builder_revision: trusted.builder_revision.into(),
        sources,
        tokenizer,
        record_shards,
        partitions,
        token_shards,
    };
    let manifest = serde_json::to_vec(&input)?;
    InputManifest::parse(&manifest)?;
    let checked_input_sha256 = canonical_digest(&json!({
        "evidence_sha256": receipt.receipt, "input": &input,
    }))?;
    let positions = positions::serialize(
        &manifest,
        &checked_input_sha256,
        &receipt.receipt,
        &input.token_shards,
        train_layouts,
    )?;
    Ok(CheckedPilot {
        manifest,
        receipt: serde_json::to_vec(receipt)?,
        checked_input_sha256,
        positions,
        checkpoint,
    })
}

fn check_evidence(
    request: &PilotRequest<'_>,
    trusted: &lc::Trusted<'_>,
    evidence: &Evidence,
    receipt: &Receipt,
) -> Result<()> {
    if receipt.lineage != canonical_digest(&evidence.lineage)?
        || receipt.tokenizer_binding_sha256 != lc::tokenizer_fingerprint(&request.plan.tokenizer)?
        || receipt.tokenizer_binding_sha256 != sha256(evidence.tokenizer_binding.as_bytes())
        || receipt.checker_revision != trusted.checker_revision
        || receipt.grant_sha256 != trusted.grants_sha256
        || receipt.exclusion_digest != trusted.exclusion_sha256
    {
        return Err(PilotError::Refused("scoped evidence differs from the approved request"));
    }
    Ok(())
}

fn project_sources(plan: &lc::Plan, evidence: &Evidence, receipt: &Receipt) -> Result<Vec<Source>> {
    let bindings = lc::fingerprint_materials(plan)?;
    if evidence.lineage.as_object().map(serde_json::Map::len) != Some(bindings.len()) {
        return Err(PilotError::Refused("checked source inventory differs"));
    }
    plan.materials
        .iter()
        .map(|(id, material)| {
            let lineage = &evidence.lineage[id];
            let binding = lineage["material_binding"]
                .as_str()
                .ok_or(PilotError::Refused("material lineage binding missing"))?;
            // The builder fingerprints the exact declaration, family, and all resolved parent pins.
            let provenance_sha256 = sha256(binding.as_bytes());
            if provenance_sha256 != bindings[id] {
                return Err(PilotError::Refused("material declaration or parent binding differs"));
            }
            let origin = match material.origin {
                lc::Origin::IndependentHuman => Origin::OpenHumanWritten,
                lc::Origin::IndependentSynthetic => Origin::IndependentSynthetic,
                lc::Origin::OpenModelCorpus => Origin::OpenModelWritten,
                _ => return Err(PilotError::Refused("ineligible corpus origin")),
            };
            Ok(Source {
                id: id.clone(),
                revision: material.revision.clone(),
                sha256: material.content.sha256.clone(),
                origin,
                rights: material.licence.to_ascii_lowercase(),
                ancestry: parents(&material.storage).to_vec(),
                transform: serde_json::to_string(&material.transforms)?,
                provenance_sha256,
                clearance_sha256: receipt.grant_sha256.clone(),
            })
        })
        .collect()
}

fn parents(storage: &Storage) -> &[String] {
    match storage {
        Storage::File { inputs, .. } => inputs,
        Storage::Concatenate { parts, .. } => parts,
    }
}

#[derive(Deserialize)]
struct Record {
    id: String,
    family: String,
    category: lc::Origin,
}

fn project_records(
    plan: &lc::Plan,
    evidence: &Evidence,
    receipt: &Receipt,
) -> Result<(Vec<RecordShard>, Vec<PartitionPin>)> {
    // The checker produces one physical JSONL object per nonempty partition, in this order.
    let [training, development] = evidence.record_shards.as_slice() else {
        return Err(PilotError::Refused("pilot requires checked train and development objects"));
    };
    let splits = [
        ("training", Partition::Train, lc::Partition::Training, training),
        ("development", Partition::Development, lc::Partition::Development, development),
    ];
    let mut shards = Vec::new();
    let mut partitions = Vec::new();
    for (split, partition, assignment, jsonl) in splits {
        let records = jsonl
            .lines()
            .map(|line| serde_json::from_str::<Record>(line))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut ids = Vec::with_capacity(records.len());
        for record in records {
            let item = plan
                .materials
                .get(&record.id)
                .ok_or(PilotError::Refused("checked record has no declared material"))?;
            if record.family != item.family
                || record.category != item.origin
                || plan.families.get(&item.family).map(|family| family.partition)
                    != Some(assignment)
            {
                return Err(PilotError::Refused("checked record-to-source edge differs"));
            }
            // Every corpus-data record denotes one exact material fingerprint, including old
            // versions and transformations of the same upstream source. Keep that identity here.
            ids.push(record.id);
        }
        let split_sha = canonical_digest(&ids)?;
        if evidence.splits.get(split) != Some(&ids) || receipt.splits.get(split) != Some(&split_sha)
        {
            return Err(PilotError::Refused("record order or split binding differs"));
        }
        shards.push(RecordShard {
            sha256: sha256(jsonl.as_bytes()),
            partition,
            source_ids: ids.clone(),
            record_ids: ids,
            bytes: jsonl.len(),
        });
        partitions.push(PartitionPin { partition, sha256: split_sha });
    }
    if receipt.records != plan.materials.len()
        || receipt.records != shards.iter().map(|shard| shard.record_ids.len()).sum::<usize>()
        || !receipt.shards.iter().eq(shards.iter().map(|shard| &shard.sha256))
    {
        return Err(PilotError::Refused("checked record shard inventory differs"));
    }
    Ok((shards, partitions))
}

#[derive(Deserialize)]
struct Packed {
    version: String,
    plan_sha256: String,
    builder_revision: String,
    tokenizer: lc::LocalFile,
    grants_sha256: String,
    exclusion_sha256: String,
    shards: Vec<PackedShard>,
    receipt: Receipt,
}

#[derive(Deserialize)]
struct PackedShard {
    partition: lc::Partition,
    records: Vec<PackedRecord>,
    storage: String,
    bytes: usize,
    sha256: String,
    record_shards_sha256: Vec<String>,
    tokenizer_sha256: String,
    builder_revision: String,
    collision_receipt: String,
}

#[derive(Deserialize)]
struct PackedRecord {
    id: String,
    tokens: usize,
    first_token: usize,
    weight: u32,
}

struct TokenProjection {
    token_shards: Vec<TokenShard>,
    train_layouts: Vec<(usize, Layout)>,
}

fn project_tokens(
    request: &PilotRequest<'_>,
    trusted: &lc::Trusted<'_>,
    receipt: &Receipt,
    records: &[RecordShard],
    checkpoint: &lc::Checkpoint,
    tokenizer: &Tokenizer,
) -> Result<TokenProjection> {
    let plan = request.plan;
    let packed: Packed = serde_json::from_slice(&checkpoint.manifest)?;
    let objects = &checkpoint.token_shards;
    if packed.version != "princeps-long-context/1"
        || packed.plan_sha256 != sha256(&serde_json::to_vec(plan)?)
        || packed.builder_revision != trusted.builder_revision
        || packed.tokenizer != plan.tokenizer
        || tokenizer.sha256 != plan.tokenizer.sha256
        || packed.grants_sha256 != trusted.grants_sha256
        || packed.exclusion_sha256 != trusted.exclusion_sha256
        || &packed.receipt != receipt
        || packed.shards.len() != plan.shards.len()
        || objects.len() != plan.shards.len()
    {
        return Err(PilotError::Refused("builder metadata differs from the approved request"));
    }
    let record_index: BTreeMap<_, _> = records
        .iter()
        .map(|record| {
            (
                record.partition,
                (
                    record.sha256.as_str(),
                    record.record_ids.iter().map(String::as_str).collect::<BTreeSet<_>>(),
                ),
            )
        })
        .collect();
    let mut train_layouts = Vec::new();
    let token_shards = packed
        .shards
        .iter()
        .zip(&plan.shards)
        .zip(objects)
        .enumerate()
        .map(|(index, ((shard, declared), object))| {
            let partition = match declared.partition {
                lc::Partition::Training => Partition::Train,
                lc::Partition::Development => Partition::Development,
                _ => return Err(PilotError::Refused("sealed partition cannot supply tokens")),
            };
            let (record_sha256, ids) = record_index
                .get(&partition)
                .ok_or(PilotError::Refused("token object has no checked record partition"))?;
            let layout = check_shard(shard, declared, ids, object, receipt)?;
            if layout.tokens > request.limits.tokens_per_shard
                || shard.tokenizer_sha256 != tokenizer.sha256
                || shard.builder_revision != trusted.builder_revision
            {
                return Err(PilotError::Refused(
                    "token object exceeds the pilot limit or changes identity",
                ));
            }
            if partition == Partition::Train {
                train_layouts.push((index, layout));
            }
            Ok(TokenShard {
                sha256: shard.sha256.clone(),
                bytes: shard.bytes,
                range: ByteRange { start: 0, end: shard.bytes },
                partition,
                records: vec![(*record_sha256).to_owned()],
                tokenizer_sha256: tokenizer.sha256.clone(),
                builder_revision: trusted.builder_revision.into(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TokenProjection { token_shards, train_layouts })
}

fn check_shard(
    shard: &PackedShard,
    declared: &lc::Shard,
    ids: &BTreeSet<&str>,
    object: &[u8],
    receipt: &Receipt,
) -> Result<Layout> {
    if shard.partition != declared.partition
        || shard.storage != "private-u32-le"
        || shard.records.len() != declared.records.len()
        || shard.record_shards_sha256 != receipt.shards
        || shard.collision_receipt != receipt.receipt
        || shard.bytes != object.len()
        || shard.sha256 != sha256(object)
    {
        return Err(PilotError::Refused("packed token object differs"));
    }
    let mut segment_starts = Vec::with_capacity(shard.records.len().saturating_sub(1));
    let mut tokens = 0usize;
    for (sample, declaration) in shard.records.iter().zip(&declared.records) {
        if sample.id != declaration.material
            || sample.weight != declaration.weight
            || sample.first_token != tokens
            || sample.tokens == 0
            || !ids.contains(sample.id.as_str())
        {
            return Err(PilotError::Refused("token range or packed record order differs"));
        }
        if tokens != 0 {
            segment_starts.push(tokens);
        }
        tokens = tokens
            .checked_add(sample.tokens)
            .ok_or(PilotError::Refused("pilot token count overflow"))?;
    }
    if tokens < 2 || tokens.checked_mul(4) != Some(object.len()) {
        return Err(PilotError::Refused("packed range does not cover the whole token object"));
    }
    Ok(Layout { tokens, segment_starts })
}

// Python fingerprint.digest sorts recursively, escapes non-ASCII, and preserves array order.
pub(super) fn canonical_digest(value: &impl Serialize) -> Result<String> {
    let mut canonical: Value = serde_json::to_value(value)?;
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
