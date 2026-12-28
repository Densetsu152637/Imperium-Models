use std::collections::{BTreeMap, BTreeSet};

use cursus_model::looped::{LoopConfig, MiddleWeights};
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};

use crate::{Error, Result, parameters::shapes};

mod input;
pub use input::{
    ByteRange, InputManifest, Origin, Partition, PartitionPin, RecordShard, Source, TokenShard,
    Tokenizer,
};

/// Returns the lowercase hex digest of exact artifact bytes.
pub fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub(crate) fn is_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
/// The three ordinary dense pilot controls.
pub enum ArmId {
    UntiedEqualWeights,
    UntiedEqualWork,
    FixedSharedMiddle,
}

impl ArmId {
    /// The manifest's required arm order.
    pub const ALL: [Self; 3] =
        [Self::UntiedEqualWeights, Self::UntiedEqualWork, Self::FixedSharedMiddle];
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
/// The production pilot scope and the isolated synthetic test scope.
pub enum Stage {
    Pilot,
    Synthetic,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
/// Numerical precision supported by the baseline engine.
pub enum Precision {
    F32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
/// The complete parameter set or an explicit stable-name subset.
pub enum Selection {
    All,
    Only(Vec<String>),
}

impl Selection {
    /// Determines whether the stable parameter name is trainable.
    pub fn contains(&self, name: &str) -> bool {
        match self {
            Self::All => true,
            Self::Only(names) => names.iter().any(|entry| entry == name),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Versioned parameter update selection.
pub struct WeightMask {
    pub version: u32,
    pub selection: Selection,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Model architecture and update mask for one control arm.
pub struct Arm {
    pub id: ArmId,
    #[serde(deserialize_with = "parse_model")]
    pub model: LoopConfig,
    pub mask: WeightMask,
}

impl Arm {
    /// Checks the dense baseline architecture and versioned mask.
    pub fn validate(&self) -> Result<()> {
        let expected = if self.id == ArmId::FixedSharedMiddle {
            MiddleWeights::Shared
        } else {
            MiddleWeights::Untied
        };
        let names = shapes(&self.model)?;
        if self.model.middle_weights != expected
            || self.mask.version != 1
            || self.model.middle_passes > 4096
        {
            return Err(Error::Invalid("arm architecture or weight mask version"));
        }
        if let Selection::Only(selected) = &self.mask.selection
            && (selected.is_empty()
                || !unique(selected)
                || selected.iter().any(|name| !names.contains_key(name)))
        {
            return Err(Error::Invalid("trainable parameter selection"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Parameters for the baseline bias-corrected Adam update.
pub struct Adam {
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// The bounded baseline optimizer schedule.
pub struct Schedule {
    pub learning_rate: f64,
    pub steps: u64,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Separate streams for model initialization, sample order and timing.
pub struct Seeds {
    pub weights: u64,
    pub data: u64,
    pub timing: u64,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Independent per-arm cost and physical peak limits.
pub struct Budget {
    pub wall_ms: u64,
    pub work_macs: u128,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub ssd_bytes: u64,
    pub ssd_write_bytes: u64,
    pub spend_microusd: u64,
}

impl Budget {
    pub(crate) fn present(self) -> bool {
        self.wall_ms > 0
            && self.work_macs > 0
            && self.device_bytes > 0
            && self.host_bytes > 0
            && self.ssd_bytes > 0
            && self.ssd_write_bytes > 0
    }
}

/// Independently assigned task, source pack, length ceiling and repeat.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Trial {
    /// Independently assigned task family.
    pub task: String,
    /// Independently assigned source pack.
    pub source: String,
    /// Maximum actual input length for this cell.
    pub length: usize,
    /// Repeat number for this task, source and seed.
    pub repeat: u32,
}

/// Strict baseline run descriptor. Changing any byte requires a fresh checkpoint.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RunManifest {
    pub version: u32,
    pub protocol_sha256: String,
    pub protocol_revision: String,
    pub code_revision: String,
    pub exclusion_sha256: String,
    pub preregistration_sha256: String,
    pub checker_revision: String,
    pub input_sha256: String,
    pub receipt_sha256: String,
    pub evidence_sha256: String,
    pub shards: Vec<TokenShard>,
    pub tokenizer: Tokenizer,
    pub control_sha256: String,
    pub arms: [Arm; 3],
    pub optimizer: Adam,
    pub schedule: Schedule,
    pub accumulation: usize,
    pub max_eval_positions: usize,
    pub max_decode_tokens: usize,
    pub precision: Precision,
    pub seeds: Seeds,
    pub trial: Trial,
    pub ceilings: Ceilings,
    pub grant_ids: Vec<String>,
    pub stage: Stage,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// All three arm ceilings, in the required baseline inventory.
pub struct Ceilings {
    untied_equal_weights: Budget,
    untied_equal_work: Budget,
    fixed_shared_middle: Budget,
}

impl RunManifest {
    /// Parses an exact versioned baseline manifest and checks its invariants.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let run: Self = serde_json::from_slice(bytes)?;
        run.check_header()?;
        for (arm, expected) in run.arms.iter().zip(ArmId::ALL) {
            arm.validate()?;
            if arm.id != expected
                || arm.model.vocab != run.tokenizer.vocab
                || !run.budget(expected).present()
            {
                return Err(Error::Invalid("arm order, vocabulary or ceiling"));
            }
        }
        Ok(run)
    }

    fn check_header(&self) -> Result<()> {
        let digests = [
            &self.protocol_sha256,
            &self.exclusion_sha256,
            &self.preregistration_sha256,
            &self.input_sha256,
            &self.receipt_sha256,
            &self.evidence_sha256,
            &self.control_sha256,
        ];
        if self.version != 1
            || digests.into_iter().any(|value| !is_digest(value))
            || !nonempty(&[&self.protocol_revision, &self.code_revision, &self.checker_revision])
            || self.shards.is_empty()
            || self.grant_ids.is_empty()
            || !unique(&self.grant_ids)
            || self.grant_ids.iter().any(String::is_empty)
        {
            return Err(Error::Invalid("run identity"));
        }
        if !(0.0..1.0).contains(&self.optimizer.beta1)
            || !(0.0..1.0).contains(&self.optimizer.beta2)
            || !positive(self.optimizer.epsilon)
            || !positive(self.schedule.learning_rate)
            || self.schedule.steps == 0
            || self.accumulation == 0
            || self.accumulation > 1024
            || self.trial.task.trim().is_empty()
            || self.trial.source.trim().is_empty()
            || self.trial.length == 0
            || self.max_eval_positions < 2
            || self.max_eval_positions > i32::MAX as usize
            || self.max_decode_tokens == 0
            || self.max_decode_tokens >= self.max_eval_positions
            || [self.seeds.data, self.seeds.weights].contains(&self.seeds.timing)
        {
            return Err(Error::Invalid("optimizer, schedule, accumulation or seeds"));
        }
        self.tokenizer.validate()
    }

    /// Selects the named arm in a validated run inventory.
    pub fn arm(&self, id: ArmId) -> &Arm {
        &self.arms[match id {
            ArmId::UntiedEqualWeights => 0,
            ArmId::UntiedEqualWork => 1,
            ArmId::FixedSharedMiddle => 2,
        }]
    }

    /// Returns the independently pinned ceiling for an arm.
    pub fn budget(&self, id: ArmId) -> Budget {
        match id {
            ArmId::UntiedEqualWeights => self.ceilings.untied_equal_weights,
            ArmId::UntiedEqualWork => self.ceilings.untied_equal_work,
            ArmId::FixedSharedMiddle => self.ceilings.fixed_shared_middle,
        }
    }
}

fn unique<T: Ord>(values: &[T]) -> bool {
    values.iter().collect::<BTreeSet<_>>().len() == values.len()
}

fn nonempty(values: &[&str]) -> bool {
    values.iter().all(|s| !s.trim().is_empty())
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

pub(super) fn inventory<'a, T>(
    entries: &'a [T],
    key: impl Fn(&'a T) -> &'a str,
) -> Result<BTreeMap<&'a str, &'a T>> {
    let index: BTreeMap<_, _> = entries.iter().map(|entry| (key(entry), entry)).collect();
    if entries.is_empty() || index.len() != entries.len() {
        return Err(Error::Invalid("empty or duplicate inventory"));
    }
    Ok(index)
}

fn parse_model<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<LoopConfig, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Window {
        Full(()),
        Sliding(usize),
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ExactModel {
        vocab: usize,
        width: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        ff: usize,
        middle_passes: usize,
        middle_weights: MiddleWeights,
        window: Window,
        rope_base: f64,
        rope_scale: f64,
        norm_eps: f64,
    }
    let ExactModel {
        vocab,
        width,
        heads,
        kv_heads,
        head_dim,
        ff,
        middle_passes,
        middle_weights,
        window,
        rope_base,
        rope_scale,
        norm_eps,
    } = ExactModel::deserialize(deserializer)?;
    let window = match window {
        Window::Full(()) => None,
        Window::Sliding(width) => Some(width),
    };
    Ok(LoopConfig {
        vocab,
        width,
        heads,
        kv_heads,
        head_dim,
        ff,
        middle_passes,
        middle_weights,
        window,
        rope_base,
        rope_scale,
        norm_eps,
    })
}
