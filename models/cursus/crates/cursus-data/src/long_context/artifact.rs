//! Emit private token shards and reproducible metadata after collision clearance.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use tokenizers::Tokenizer;

use super::assemble::Document;
use super::checker::Receipt;
use super::model::{Plan, Storage, Trusted};
use super::{invalid, json_sha256, sha256};
use crate::error::{Error, Result};

pub(super) const STRATA: &str =
    include_str!("../../../../configs/princeps-long-context/strata.json");

pub(super) struct Packed {
    pub(super) manifest: Vec<u8>,
    pub(super) token_shards: Vec<Vec<u8>>,
}

pub(super) fn pack(
    plan: &Plan,
    documents: &BTreeMap<&str, Document>,
    tokenizer: &Tokenizer,
    receipt: &Receipt,
    trusted: &Trusted<'_>,
) -> Result<Packed> {
    let recipe: Value = serde_json::from_str(STRATA)?;
    let minima = strata(&recipe)?;
    let mut token_shards = Vec::new();
    let mut shard_index = Vec::new();
    let mut families: BTreeMap<_, _> =
        plan.families.keys().map(|id| (id.as_str(), FamilyTotals::default())).collect();
    let material_index = material_metadata(plan, documents, &mut families)?;
    for shard in &plan.shards {
        let mut tokens = Vec::new();
        let mut records = Vec::new();
        for sample in &shard.records {
            let id = sample.material.as_str();
            let first_token = tokens.len() / std::mem::size_of::<u32>();
            let count = encode(id, tokenizer, &documents[id].content, &mut tokens)?;
            let weighted = count
                .checked_mul(u64::from(sample.weight))
                .ok_or_else(|| invalid("token allocation overflow"))?;
            let totals = families
                .get_mut(plan.materials[id].family.as_str())
                .ok_or_else(|| invalid("missing family totals"))?;
            let band = stratum(count, &minima)?;
            totals.record(count, weighted, band)?;
            records.push(json!({
                "id": id,
                "tokens": count,
                "weight": sample.weight,
                "stratum": band,
                "first_token": first_token,
            }));
        }
        shard_index.push(json!({
            "partition": shard.partition,
            "records": records,
            "storage": "private-u32-le",
            "bytes": tokens.len(),
            "sha256": sha256(&tokens),
            "record_shards_sha256": receipt.shards,
            "tokenizer_sha256": plan.tokenizer.sha256,
            "builder_revision": trusted.builder_revision,
            "collision_receipt": receipt.receipt,
        }));
        token_shards.push(tokens);
    }
    let manifest = json!({
        "version": "princeps-long-context/1",
        "plan_sha256": json_sha256(plan)?,
        "builder_revision": trusted.builder_revision,
        "tokenizer": plan.tokenizer,
        "grants_sha256": trusted.grants_sha256,
        "exclusion_sha256": trusted.exclusion_sha256,
        "recipe": recipe,
        "historical_evidence": plan.historical_evidence,
        "material": material_index,
        "families": family_metadata(plan, &families),
        "shards": shard_index,
        "receipt": receipt,
    });
    let encoded = serde_json::to_vec(&manifest)?;
    let decoded: Value = serde_json::from_slice(&encoded)?;
    if serde_json::to_vec(&decoded)? != encoded {
        return Err(invalid("manifest is not byte-stable"));
    }
    Ok(Packed { manifest: encoded, token_shards })
}

fn encode(id: &str, tokenizer: &Tokenizer, text: &str, output: &mut Vec<u8>) -> Result<u64> {
    let encoded =
        tokenizer.encode(text, false).map_err(|error| Error::Tokenizer(error.to_string()))?;
    let ids = encoded.get_ids();
    let recovered =
        tokenizer.decode(ids, false).map_err(|error| Error::Tokenizer(error.to_string()))?;
    if recovered.as_bytes() != text.as_bytes() || ids.is_empty() {
        return Err(invalid(format!("{id}: tokenizer byte round trip failed")));
    }
    output.extend(ids.iter().flat_map(|token| token.to_le_bytes()));
    Ok(ids.len() as u64)
}

fn strata(recipe: &Value) -> Result<Vec<(u64, &str)>> {
    let minima =
        recipe["minimum_tokens"].as_object().ok_or_else(|| invalid("missing length strata"))?;
    let mut bounds = minima
        .iter()
        .map(|(name, start)| {
            Ok((start.as_u64().ok_or_else(|| invalid("invalid length stratum"))?, name.as_str()))
        })
        .collect::<Result<Vec<_>>>()?;
    bounds.sort_unstable_by_key(|&(start, _)| Reverse(start));
    if bounds.last().map(|&(start, _)| start) != Some(0)
        || bounds.windows(2).any(|window| window[0].0 == window[1].0)
    {
        return Err(invalid("length strata need distinct bounds including zero"));
    }
    Ok(bounds)
}

fn stratum<'a>(tokens: u64, minima: &[(u64, &'a str)]) -> Result<&'a str> {
    minima
        .iter()
        .find_map(|&(start, name)| (tokens >= start).then_some(name))
        .ok_or_else(|| invalid("missing length stratum"))
}

#[derive(Default)]
struct FamilyTotals {
    source_bytes: u64,
    packed_tokens: u64,
    weighted_tokens: u64,
    lengths: Vec<u64>,
    strata: BTreeMap<String, u64>,
    source_ids: BTreeSet<String>,
}

impl FamilyTotals {
    fn record(&mut self, count: u64, weighted: u64, band: &str) -> Result<()> {
        self.packed_tokens = self
            .packed_tokens
            .checked_add(count)
            .ok_or_else(|| invalid("family token count overflow"))?;
        self.weighted_tokens = self
            .weighted_tokens
            .checked_add(weighted)
            .ok_or_else(|| invalid("family token allocation overflow"))?;
        self.lengths.push(count);
        *self.strata.entry(band.to_owned()).or_default() += 1;
        Ok(())
    }
}

fn material_metadata(
    plan: &Plan,
    documents: &BTreeMap<&str, Document>,
    families: &mut BTreeMap<&str, FamilyTotals>,
) -> Result<BTreeMap<String, Value>> {
    let mut indexed = BTreeMap::new();
    for (id, item) in &plan.materials {
        if matches!(item.storage, Storage::File { .. }) {
            let totals = families
                .get_mut(item.family.as_str())
                .ok_or_else(|| invalid("missing source family totals"))?;
            totals.source_bytes = totals
                .source_bytes
                .checked_add(item.content.bytes)
                .ok_or_else(|| invalid("family source bytes overflow"))?;
            totals.source_ids.insert(id.clone());
        }
        indexed.insert(
            id.clone(),
            json!({
                "identity": item,
                "ancestry": documents[id.as_str()].ancestry,
            }),
        );
    }
    Ok(indexed)
}

fn family_metadata(
    plan: &Plan,
    families: &BTreeMap<&str, FamilyTotals>,
) -> BTreeMap<String, Value> {
    families
        .iter()
        .map(|(&name, totals)| {
            (
                name.to_owned(),
                json!({
                    "assignment": plan.families[name],
                    "source_ids": totals.source_ids,
                    "source_bytes": totals.source_bytes,
                    "packed_tokens": totals.packed_tokens,
                    "weighted_tokens": totals.weighted_tokens,
                    "actual_lengths_tokens": totals.lengths,
                    "strata": totals.strata,
                }),
            )
        })
        .collect()
}
