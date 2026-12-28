use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use super::{inventory, is_digest, nonempty, unique};
use crate::{Error, Result};

/// Trainer-visible partitions. The confirmation and final partitions are sealed.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    Train,
    Development,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
/// The admitted corpus origins, distinguished from test fixtures.
pub enum Origin {
    OpenHumanWritten,
    IndependentSynthetic,
    OpenModelWritten,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Immutable source identity and all named parents.
pub struct Source {
    pub id: String,
    pub revision: String,
    pub sha256: String,
    pub origin: Origin,
    pub rights: String,
    pub ancestry: Vec<String>,
    pub transform: String,
    pub provenance_sha256: String,
    pub clearance_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Tokenizer file, vocabulary and merge identities.
pub struct Tokenizer {
    pub sha256: String,
    pub vocabulary_sha256: String,
    pub merges_sha256: String,
    pub vocab: usize,
}

impl Tokenizer {
    pub(super) fn validate(&self) -> Result<()> {
        if self.vocab == 0
            || self.vocab > i32::MAX as usize
            || [&self.sha256, &self.vocabulary_sha256, &self.merges_sha256]
                .into_iter()
                .any(|s| !is_digest(s))
        {
            return Err(Error::Invalid("tokenizer identity"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// A half-open byte range in an immutable token object.
pub struct ByteRange {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Ordered record IDs and their source identities in one checked object.
/// The same index in both arrays identifies one record-to-source edge.
pub struct RecordShard {
    pub sha256: String,
    pub partition: Partition,
    pub source_ids: Vec<String>,
    pub record_ids: Vec<String>,
    pub bytes: usize,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Canonical digest of an ordered sealed partition.
pub struct PartitionPin {
    pub partition: Partition,
    pub sha256: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// A token-file range with exact record and builder bindings.
pub struct TokenShard {
    pub sha256: String,
    pub bytes: usize,
    pub range: ByteRange,
    pub partition: Partition,
    pub records: Vec<String>,
    pub tokenizer_sha256: String,
    pub builder_revision: String,
}

/// Ordered record and token binding for a producer. Token objects contain LE u32 IDs.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InputManifest {
    pub version: u32,
    pub control_sha256: String,
    pub lineage_sha256: String,
    pub builder_revision: String,
    pub sources: Vec<Source>,
    pub tokenizer: Tokenizer,
    pub record_shards: Vec<RecordShard>,
    pub partitions: Vec<PartitionPin>,
    pub token_shards: Vec<TokenShard>,
}

impl InputManifest {
    /// Parses the complete producer schema and checks ancestry and ranges.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let input: Self = serde_json::from_slice(bytes)?;
        if input.version != 1
            || !is_digest(&input.control_sha256)
            || !is_digest(&input.lineage_sha256)
            || input.builder_revision.trim().is_empty()
        {
            return Err(Error::Invalid("input version, control or builder"));
        }
        input.tokenizer.validate()?;
        let sources = inventory(&input.sources, |source| &source.id)?;
        check_ancestry(&sources)?;
        input.check_shards(&sources)?;
        Ok(input)
    }

    fn check_shards(&self, sources: &BTreeMap<&str, &Source>) -> Result<()> {
        let records = inventory(&self.record_shards, |shard| &shard.sha256)?;
        inventory(&self.token_shards, |shard| &shard.sha256)?;
        let partitions: BTreeSet<_> = self.partitions.iter().map(|pin| pin.partition).collect();
        if partitions.len() != 2
            || partitions.len() != self.partitions.len()
            || self.partitions.iter().any(|pin| !is_digest(&pin.sha256))
        {
            return Err(Error::Invalid("partition inventory"));
        }
        let mut identifiers = BTreeSet::new();
        for record in &self.record_shards {
            if !is_digest(&record.sha256)
                || record.bytes == 0
                || !partitions.contains(&record.partition)
                || record.record_ids.is_empty()
                || record
                    .record_ids
                    .iter()
                    .any(|id| id.trim().is_empty() || !identifiers.insert(id))
                || record.source_ids.len() != record.record_ids.len()
                || record.source_ids.iter().any(|id| !sources.contains_key(id.as_str()))
            {
                return Err(Error::Invalid("record shard provenance"));
            }
        }
        for token in &self.token_shards {
            self.check_token(token, &records)?;
        }
        Ok(())
    }

    fn check_token(
        &self,
        token: &TokenShard,
        records: &BTreeMap<&str, &RecordShard>,
    ) -> Result<()> {
        let ByteRange { start, end } = token.range;
        if !is_digest(&token.sha256)
            || !start.is_multiple_of(4)
            || !end.is_multiple_of(4)
            || end > token.bytes
            || end.saturating_sub(start) < 8
            || token.tokenizer_sha256 != self.tokenizer.sha256
            || token.builder_revision != self.builder_revision
            || token.records.is_empty()
            || !unique(&token.records)
            || token.records.iter().any(|hash| {
                records.get(hash.as_str()).is_none_or(|record| record.partition != token.partition)
            })
        {
            return Err(Error::Invalid("token range or record/tokenizer binding"));
        }
        Ok(())
    }
}

fn check_ancestry(sources: &BTreeMap<&str, &Source>) -> Result<()> {
    let mut remaining = BTreeMap::new();
    let mut children: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut roots = VecDeque::new();
    for (&id, &source) in sources {
        check_source(source)?;
        if source.ancestry.is_empty() {
            roots.push_back(id);
        }
        remaining.insert(id, source.ancestry.len());
        for parent in &source.ancestry {
            let ancestor =
                sources.get(parent.as_str()).ok_or(Error::Invalid("missing ancestor"))?;
            if ancestor.origin == Origin::OpenModelWritten && source.origin != ancestor.origin {
                return Err(Error::Invalid("source conceals model-written ancestry"));
            }
            children.entry(parent).or_default().push(id);
        }
    }
    let mut visited = 0;
    while let Some(id) = roots.pop_front() {
        visited += 1;
        for &child in children.get(id).into_iter().flatten() {
            let count = remaining.get_mut(child).ok_or(Error::Invalid("missing ancestor edge"))?;
            *count -= 1;
            if *count == 0 {
                roots.push_back(child);
            }
        }
    }
    if visited != sources.len() {
        return Err(Error::Invalid("cyclic source lineage"));
    }
    Ok(())
}

fn check_source(source: &Source) -> Result<()> {
    if !nonempty(&[&source.id, &source.revision, &source.transform])
        || !matches!(
            source.rights.as_str(),
            "cc0-1.0"
                | "cc-by-4.0"
                | "cc-by-sa-4.0"
                | "pdm-1.0"
                | "apache-2.0"
                | "mit"
                | "0bsd"
                | "bsd-2-clause"
                | "bsd-3-clause"
                | "isc"
                | "unlicense"
        )
        || [&source.sha256, &source.provenance_sha256, &source.clearance_sha256]
            .into_iter()
            .any(|s| !is_digest(s))
        || !unique(&source.ancestry)
    {
        return Err(Error::Invalid("source rights, provenance or ancestry"));
    }
    Ok(())
}
