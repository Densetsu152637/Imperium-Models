use cursus_model::looped::TrainingLane;
use serde::{Deserialize, Serialize};

use super::{ArmManifest, ArmSpec};
use crate::{
    Error, Result,
    admission::Plan,
    manifest::{ArmId, ByteRange, TokenShard, is_digest, sha256},
    optional::draft::{DraftAccumulator, DraftSelection, DraftWork, TrainConfig},
};

#[cfg(test)]
use crate::cpu_fit_control::{Fault, active, reject};

pub(crate) const WORK_REVISION: &str = "cursus-selected-arm-macs-v1";
const METADATA_LIMIT: usize = 8 * 1024 * 1024;

/// Exact candidate metadata for an independently approved selected run.
pub struct SelectedInputs<'a> {
    /// Issuer-assigned SHA-256 selector used by the selected FIT connection.
    pub selector: &'a str,
    /// Arm manifest v1 with the selected switches, controls and any frozen policy pin.
    pub arm_manifest: &'a [u8],
    /// Strict ArmSpec with the exact control and mechanism parameters.
    pub arm_spec: &'a [u8],
    /// Original input preregistration bytes pinned by the dense run.
    pub preregistration: &'a [u8],
    /// Original checked training positions and shifted-target exclusions.
    pub positions: &'a [u8],
}

impl SelectedInputs<'_> {
    pub(crate) fn metadata_bytes(&self) -> Result<u64> {
        metadata_bytes(&[self.arm_manifest, self.arm_spec, self.preregistration, self.positions])
    }
}

fn metadata_bytes(documents: &[&[u8]]) -> Result<u64> {
    let bytes = documents
        .iter()
        .try_fold(0usize, |sum, doc| sum.checked_add(doc.len()))
        .filter(|&bytes| bytes <= METADATA_LIMIT)
        .ok_or(Error::Admission("selected metadata exceeds its byte bound"))?;
    // JSON offsets can be shorter than decoded usize offsets. Include parser growth
    // alongside the supplied metadata.
    Ok(16 * bytes as u64 + 4_096)
}

#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SelectionBinding {
    pub version: u32,
    pub selector: String,
    pub run_sha256: String,
    pub input_sha256: String,
    pub evidence_sha256: String,
    pub receipt_sha256: String,
    pub checked_input_sha256: String,
    pub preregistration_sha256: String,
    pub positions_sha256: String,
    pub arm_manifest_sha256: String,
    pub arm_spec_sha256: String,
    pub dense_arm: ArmId,
    pub work_revision: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Preregistration {
    version: String,
    checked_input_sha256: String,
    positions_sha256: String,
    grant_ids: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Positions {
    version: String,
    input_sha256: String,
    checked_input_sha256: String,
    evidence_sha256: String,
    train: Vec<Position>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Position {
    shard_index: usize,
    object_sha256: String,
    range: ByteRange,
    tokens: usize,
    segment_starts: Vec<usize>,
    observed: Vec<bool>,
}

pub(crate) struct SelectedRun {
    pub manifest: ArmManifest,
    spec: Option<ArmSpec>,
    pub draft: Option<DraftSelection>,
    pub binding: SelectionBinding,
    pub digest: String,
    pub metadata_bytes: u64,
    positions: Vec<Position>,
}

impl SelectedRun {
    pub fn parse(plan: &Plan, inputs: SelectedInputs<'_>) -> Result<Self> {
        let metadata_bytes = inputs.metadata_bytes()?;
        let SelectedInputs { selector, arm_manifest, arm_spec, preregistration, positions } =
            inputs;
        if !is_digest(selector) {
            return Err(Error::Admission("selected identity or input preregistration differs"));
        }
        let (pin, positions_sha256, positions) =
            Positions::parse_pinned(plan, preregistration, positions)?;
        let manifest =
            ArmManifest::bind(plan.shared_run(), plan.digest().to_owned(), Some(arm_manifest))?;
        let marker: serde_json::Value = serde_json::from_slice(arm_spec)?;
        let (spec, draft, dense_arm) = if marker.get("draft_version").is_some() {
            let draft: DraftSelection = serde_json::from_slice(arm_spec)?;
            super::work::check_stratum(&plan.run().trial.task)?;
            if manifest.switches() != super::Switches::default() {
                return Err(Error::Admission("draft selection requires the dense controls"));
            }
            let dense = ArmId::FixedSharedMiddle;
            draft.validate(&manifest.baseline().arm(dense).model)?;
            (None, Some(draft), dense)
        } else {
            let spec: ArmSpec = serde_json::from_slice(arm_spec)?;
            let dense = spec.validate(&manifest)?;
            (Some(spec), None, dense)
        };
        let binding = SelectionBinding {
            version: 1,
            selector: selector.into(),
            run_sha256: plan.digest().into(),
            input_sha256: positions.input_sha256,
            evidence_sha256: positions.evidence_sha256,
            receipt_sha256: plan.run().receipt_sha256.clone(),
            checked_input_sha256: pin.checked_input_sha256,
            preregistration_sha256: plan.run().preregistration_sha256.clone(),
            positions_sha256,
            arm_manifest_sha256: sha256(arm_manifest),
            arm_spec_sha256: sha256(arm_spec),
            dense_arm,
            work_revision: WORK_REVISION.into(),
        };
        let digest = sha256(&serde_json::to_vec(&binding)?);
        Ok(Self {
            manifest,
            spec,
            draft,
            binding,
            digest,
            metadata_bytes,
            positions: positions.train,
        })
    }

    pub fn has_adaptive_receipts(&self) -> Result<bool> {
        if self.draft.is_some() {
            return Ok(false);
        }
        Ok(matches!(self.arm_spec()?.options, super::ArmOptions::AdaptiveHalting { .. }))
    }

    pub fn arm_spec(&self) -> Result<&ArmSpec> {
        self.spec.as_ref().ok_or(Error::Invalid("selected recipe is not an architecture arm"))
    }

    pub fn lane<'a>(&'a self, index: usize, tokens: &'a [usize]) -> Result<TrainingLane<'a>> {
        let entry = self.position(index, tokens.len())?;
        Ok(TrainingLane {
            tokens,
            observed: &entry.observed,
            segment_starts: &entry.segment_starts,
        })
    }

    pub fn draft_forecast(
        &self,
        config: TrainConfig,
        samples: impl Iterator<Item = (usize, usize)>,
    ) -> Result<(DraftWork, u128)> {
        let target = &self.manifest.baseline().arm(self.binding.dense_arm).model;
        let mut work = DraftWork::default();
        let mut ordinary = 0;
        for (index, len) in samples {
            let lane = self.position(index, len)?;
            ordinary += lane.observed.iter().filter(|&&observed| observed).count() as u128;
            for observed in lane.document_masks() {
                work.add(DraftAccumulator::forecast_mask(target, config, observed)?);
            }
        }
        Ok((work, ordinary))
    }

    pub(crate) fn position(&self, index: usize, tokens: usize) -> Result<&Position> {
        self.positions
            .binary_search_by_key(&index, |position| position.shard_index)
            .ok()
            .map(|index| &self.positions[index])
            .filter(|position| position.tokens == tokens)
            .ok_or(Error::Admission("sample diverges from selected layout"))
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CpuLayout {
    Compatible,
    Unsupported(&'static str),
}

impl CpuLayout {
    pub(crate) fn parse(plan: &Plan, preregistration: &[u8], positions: &[u8]) -> Result<Self> {
        let bytes = metadata_bytes(&[preregistration, positions]);
        #[cfg(test)]
        let bytes = bytes.or_else(|error| {
            if active(Fault::ByteBound)
                && matches!(error, Error::Admission("selected metadata exceeds its byte bound"))
            {
                crate::cpu_fit_control::record_boundary(Fault::ByteBound);
                Ok(0)
            } else {
                Err(error)
            }
        });
        let over_budget = bytes? > plan.run().budget(ArmId::FixedSharedMiddle).host_bytes;
        #[cfg(test)]
        let over_budget = reject(over_budget, Fault::HostBound);
        if over_budget {
            return Err(Error::Admission("CPU FIT layout metadata exceeds the host budget"));
        }
        let (_, _, positions) = Positions::parse_pinned(plan, preregistration, positions)?;
        for position in positions.train {
            let shard = &plan.input().token_shards[position.shard_index];
            let partial = position.range.start != 0 || position.range.end != shard.bytes;
            #[cfg(test)]
            let partial = reject(partial, Fault::PartialObject);
            if partial {
                return Ok(Self::Unsupported("CPU FIT requires a whole token object per lane"));
            }
            let packed = !position.segment_starts.is_empty();
            #[cfg(test)]
            let packed = if packed && active(Fault::PackedLayout) {
                crate::cpu_fit_control::record_boundary(Fault::PackedLayout);
                false
            } else {
                packed
            };
            if packed {
                return Ok(Self::Unsupported("CPU FIT does not support packed documents"));
            }
            let masked = position.observed.contains(&false);
            #[cfg(test)]
            let masked = reject(masked, Fault::MaskLayout);
            if masked {
                return Ok(Self::Unsupported("CPU FIT does not support excluded targets"));
            }
        }
        Ok(Self::Compatible)
    }
}

impl Positions {
    fn parse_pinned(
        plan: &Plan,
        preregistration: &[u8],
        positions: &[u8],
    ) -> Result<(Preregistration, String, Self)> {
        let changed_preregistration = sha256(preregistration) != plan.run().preregistration_sha256;
        #[cfg(test)]
        let changed_preregistration = reject(changed_preregistration, Fault::Preregistration);
        if changed_preregistration {
            return Err(Error::Admission("selected identity or input preregistration differs"));
        }
        let pin: Preregistration = serde_json::from_slice(preregistration)?;
        let positions_sha256 = sha256(positions);
        let changed_positions = pin.positions_sha256 != positions_sha256;
        #[cfg(test)]
        let changed_positions = reject(changed_positions, Fault::PositionPin);
        if pin.version != "princeps-pilot-input-preregistration/1"
            || pin.checked_input_sha256 != plan.checked_input_sha256()
            || changed_positions
            || pin.grant_ids != plan.run().grant_ids
        {
            return Err(Error::Admission("selected input preregistration fields differ"));
        }
        let positions: Self = serde_json::from_slice(positions)?;
        positions.verify(plan)?;
        Ok((pin, positions_sha256, positions))
    }

    fn verify(&self, plan: &Plan) -> Result<()> {
        let run = plan.run();
        let input = plan.input();
        let count_differs = || self.train.len() != plan.training_shards().count();
        #[cfg(test)]
        let count_differs = || reject(count_differs(), Fault::Inventory);
        if self.version != "princeps-pilot-positions/1"
            || self.input_sha256 != run.input_sha256
            || self.checked_input_sha256 != plan.checked_input_sha256()
            || self.evidence_sha256 != run.evidence_sha256
            || count_differs()
        {
            return Err(Error::Admission("selected positions inventory differs"));
        }
        // RecordShard inventories can span several token objects in the same partition.
        // The independently pinned layout identifies each object's own document boundaries.
        for ((index, shard), position) in input
            .token_shards
            .iter()
            .enumerate()
            .filter(|(_, shard)| shard.partition == crate::manifest::Partition::Train)
            .zip(&self.train)
        {
            position.verify(index, shard)?;
        }
        Ok(())
    }
}

impl Position {
    pub(crate) fn document_masks(&self) -> impl Iterator<Item = &[bool]> {
        self.segment_starts.iter().copied().chain(std::iter::once(self.tokens)).scan(
            0,
            |start, end| {
                let observed = &self.observed[*start..end - 1];
                *start = end;
                Some(observed)
            },
        )
    }

    fn verify(&self, index: usize, shard: &TokenShard) -> Result<()> {
        #[cfg(not(test))]
        let lane_differs = self.shard_index != index
            || self.object_sha256 != shard.sha256
            || self.range != shard.range
            || self.tokens != (shard.range.end - shard.range.start) / 4
            || self.observed.len() != self.tokens.saturating_sub(1);
        #[cfg(test)]
        let lane_differs = reject(self.shard_index != index, Fault::LaneIndex)
            || reject(self.object_sha256 != shard.sha256, Fault::LaneObject)
            || reject(self.range != shard.range, Fault::LaneRange)
            || reject(self.tokens != (shard.range.end - shard.range.start) / 4, Fault::LaneTokens)
            || reject(self.observed.len() != self.tokens.saturating_sub(1), Fault::MaskLength);
        if lane_differs
            || self.segment_starts.windows(2).any(|pair| pair[0] >= pair[1])
            || self
                .segment_starts
                .iter()
                .any(|&start| start == 0 || start >= self.tokens || self.observed[start - 1])
        {
            return Err(Error::Admission("selected source positions, segments or mask differ"));
        }
        Ok(())
    }
}
