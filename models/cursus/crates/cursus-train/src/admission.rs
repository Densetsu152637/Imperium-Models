use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    manifest::{
        InputManifest, Partition, PartitionPin, RecordShard, RunManifest, Source, Stage, sha256,
    },
};

/// Independent pins supplied by the operator rather than the presented run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ManifestPins {
    pub run_sha256: String,
    pub protocol_sha256: String,
    pub exclusion_sha256: String,
    pub preregistration_sha256: String,
    pub receipt_sha256: String,
    pub checker_revision: String,
    pub code_revision: String,
    pub control_sha256: String,
    pub input_sha256: String,
}

/// The receipt's expected digest is provided by the independent clearance store.
#[derive(Clone, Copy)]
pub struct TrustedGrant<'a> {
    pub bytes: &'a [u8],
    pub expected_sha256: &'a str,
}

/// Current authority. Obtain a fresh view before each admission or sample delivery.
#[derive(Clone, Copy)]
pub struct Authority<'a> {
    pub pins: &'a ManifestPins,
    pub grants: &'a [TrustedGrant<'a>],
    pub now_unix: u64,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
    Train,
    Tune,
    Tokenizer,
    Evaluate,
}

impl Purpose {
    fn partition(self) -> Partition {
        match self {
            Self::Train | Self::Tokenizer => Partition::Train,
            Self::Tune | Self::Evaluate => Partition::Development,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GrantUse {
    pub purpose: Purpose,
    pub partition: Partition,
}

/// Current consent and independently verified provenance for one exact input.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GrantRecord {
    pub version: u32,
    pub id: String,
    pub stage: Stage,
    pub expires_unix: u64,
    pub receipt_sha256: String,
    pub exclusion_sha256: String,
    pub input_sha256: String,
    pub sources: Vec<Source>,
    pub uses: Vec<GrantUse>,
}

/// The externally pinned collision/exclusion receipt covers records and partitions.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceReceipt {
    pub version: u32,
    pub checker_revision: String,
    pub exclusion_sha256: String,
    pub record_shards: Vec<RecordShard>,
    pub partitions: Vec<PartitionPin>,
}

/// A matched run, input and receipt; selection and sampling also require current authority.
#[derive(Clone)]
pub struct Plan {
    run: RunManifest,
    input: InputManifest,
    digest: String,
}

/// In-memory immutable staging. Trainer reads serve only the verified bytes of selected ranges.
pub struct StagedShards {
    plan_sha256: String,
    purpose: Purpose,
    shards: Vec<Option<Box<[u8]>>>,
}

impl Plan {
    pub fn parse(run_bytes: &[u8], input_bytes: &[u8], receipt_bytes: &[u8]) -> Result<Self> {
        let run = RunManifest::parse(run_bytes)?;
        let input = InputManifest::parse(input_bytes)?;
        let receipt: EvidenceReceipt = serde_json::from_slice(receipt_bytes)?;
        if run.input_sha256 != sha256(input_bytes)
            || run.receipt_sha256 != sha256(receipt_bytes)
            || run.control_sha256 != input.control_sha256
            || run.tokenizer != input.tokenizer
            || run.shards != input.token_shards
        {
            return Err(Error::Admission("run and input identities differ"));
        }
        if receipt.version != 1
            || receipt.checker_revision != run.checker_revision
            || receipt.exclusion_sha256 != run.exclusion_sha256
            || receipt.record_shards != input.record_shards
            || receipt.partitions != input.partitions
        {
            return Err(Error::Admission("evidence receipt does not cover the input"));
        }
        Ok(Self { run, input, digest: sha256(run_bytes) })
    }

    pub fn run(&self) -> &RunManifest {
        &self.run
    }
    pub fn input(&self) -> &InputManifest {
        &self.input
    }
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Validates all presented grant IDs and the exact stage, ancestry and intended use.
    pub fn authorize(&self, authority: &Authority<'_>, purpose: Purpose) -> Result<()> {
        self.check_pins(authority.pins)?;
        if self.run.stage == Stage::Synthetic && !cfg!(test) {
            return Err(Error::Admission("synthetic grants are restricted to test builds"));
        }
        if !self.input.token_shards.iter().any(|shard| shard.partition == purpose.partition()) {
            return Err(Error::Admission("no shard for the requested partition"));
        }
        let now = if self.run.stage == Stage::Synthetic {
            authority.now_unix
        } else {
            let wall = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|_| Error::Admission("invalid trusted clock"))?;
            authority.now_unix.max(wall.as_secs())
        };
        let mut seen = BTreeSet::new();
        let mut allows_use = false;
        for candidate in authority.grants {
            if sha256(candidate.bytes) != candidate.expected_sha256 {
                return Err(Error::Admission("untrusted grant bytes"));
            }
            let grant: GrantRecord = serde_json::from_slice(candidate.bytes)?;
            allows_use |= self.check_grant(&grant, now, purpose)?;
            if !seen.insert(grant.id) {
                return Err(Error::Admission("duplicate grant ID"));
            }
        }
        if !allows_use
            || seen.len() != self.run.grant_ids.len()
            || self.run.grant_ids.iter().any(|id| !seen.contains(id))
        {
            return Err(Error::Admission("required grant or separate permission is absent"));
        }
        Ok(())
    }

    fn check_pins(&self, pins: &ManifestPins) -> Result<()> {
        let run = &self.run;
        if pins.run_sha256 != self.digest
            || pins.protocol_sha256 != run.protocol_sha256
            || pins.input_sha256 != run.input_sha256
            || pins.exclusion_sha256 != run.exclusion_sha256
            || pins.receipt_sha256 != run.receipt_sha256
            || pins.preregistration_sha256 != run.preregistration_sha256
            || pins.checker_revision != run.checker_revision
            || pins.control_sha256 != run.control_sha256
            || pins.code_revision != run.code_revision
        {
            return Err(Error::Admission("independent manifest pins differ"));
        }
        Ok(())
    }

    fn check_grant(&self, grant: &GrantRecord, now: u64, purpose: Purpose) -> Result<bool> {
        if grant.version != 1
            || grant.stage != self.run.stage
            || grant.expires_unix <= now
            || grant.receipt_sha256 != self.run.receipt_sha256
            || grant.exclusion_sha256 != self.run.exclusion_sha256
            || grant.input_sha256 != self.run.input_sha256
            || grant.sources != self.input.sources
            || grant.uses.is_empty()
            || grant.uses.iter().any(|entry| entry.partition != entry.purpose.partition())
            || grant.uses.iter().collect::<BTreeSet<_>>().len() != grant.uses.len()
        {
            return Err(Error::Admission("grant identity, provenance, stage or validity differs"));
        }
        Ok(grant.uses.contains(&GrantUse { purpose, partition: purpose.partition() }))
    }

    /// Authorizes metadata before calling a separately approved, content-addressed staging reader.
    /// The reader supplies a complete immutable object by digest. It resolves no paths from the
    /// manifest. The trainer verifies the object before exposing any sample bytes.
    pub fn stage(
        &self,
        authority: &Authority<'_>,
        purpose: Purpose,
        mut read: impl FnMut(&str) -> std::io::Result<Vec<u8>>,
    ) -> Result<StagedShards> {
        self.authorize(authority, purpose)?;
        let mut shards = Vec::with_capacity(self.input.token_shards.len());
        for shard in &self.input.token_shards {
            if shard.partition != purpose.partition() {
                shards.push(None);
                continue;
            }
            let bytes = read(&shard.sha256)?;
            if bytes.len() != shard.bytes || sha256(&bytes) != shard.sha256 {
                return Err(Error::Admission("staged object identity differs"));
            }
            shards.push(Some(bytes[shard.range.start..shard.range.end].into()));
        }
        Ok(StagedShards { plan_sha256: self.digest.clone(), purpose, shards })
    }

    /// Rechecks independent identity and use before releasing one exact range.
    pub fn sample<T>(
        &self,
        authority: &Authority<'_>,
        purpose: Purpose,
        staged: &StagedShards,
        index: usize,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        self.authorize(authority, purpose)?;
        if staged.plan_sha256 != self.digest || staged.purpose != purpose {
            return Err(Error::Admission("staged plan or purpose differs"));
        }
        let bytes = staged
            .shards
            .get(index)
            .and_then(Option::as_deref)
            .ok_or(Error::Admission("the selected shard does not belong to this partition"))?;
        Ok(read(bytes))
    }

    pub(crate) fn training_bytes(&self) -> Result<u64> {
        self.training_shards().try_fold(0u64, |total, index| {
            let range = self.input.token_shards[index].range;
            total
                .checked_add((range.end - range.start) as u64)
                .ok_or(Error::Invalid("input residency overflow"))
        })
    }

    pub(crate) fn training_shards(&self) -> impl Iterator<Item = usize> + '_ {
        self.input
            .token_shards
            .iter()
            .enumerate()
            .filter_map(|(index, shard)| (shard.partition == Partition::Train).then_some(index))
    }
}
