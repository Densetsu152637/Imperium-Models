use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{VisionError, digest};

const MAX_PANEL_BYTES: usize = 512 * 1024;
const PROTOCOL: &str = "princeps-matched-visual-v1";

/// Development examples and untouched panel examples have disjoint ancestry.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    /// Development probes, disjoint from the final family lineages.
    Development,
    /// Untouched evaluation partition.
    Final,
}

/// Matched perturbations and controls frozen before execution.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Variant {
    /// A scorable grounded baseline for a family.
    Positive,
    /// A region swap changes the supported decision.
    SwapChangesAnswer,
    /// A region substitution leaves the supported decision intact.
    SwapPreservesAnswer,
    /// A change outside the relevant evidence leaves the decision intact.
    UnrelatedPerturbation,
    /// Evidence is concealed and requires restraint.
    Occluded,
    /// Visible evidence has no stable independent judgement.
    Ambiguous,
    /// The image carries no relevant visible evidence.
    Blank,
    /// Present evidence contradicts the original competing cue.
    Contradiction,
    /// A neutral input at the same image positions.
    Sham,
    /// The matched text-only regression control.
    NoImage,
    /// A sealed held-out evidence composition.
    UnseenComposition,
}

impl Variant {
    pub(super) fn needs_positive(self) -> bool {
        matches!(
            self,
            Self::SwapChangesAnswer
                | Self::SwapPreservesAnswer
                | Self::Contradiction
                | Self::UnrelatedPerturbation
        )
    }

    pub(super) const REQUIRED: [Self; 11] = [
        Self::Positive,
        Self::SwapChangesAnswer,
        Self::SwapPreservesAnswer,
        Self::UnrelatedPerturbation,
        Self::Occluded,
        Self::Ambiguous,
        Self::Blank,
        Self::Contradiction,
        Self::Sham,
        Self::NoImage,
        Self::UnseenComposition,
    ];
}

/// Ratio workflows are evaluation-only, including derived cases.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RatioWorkflow {
    /// Emperor and its derivatives.
    Emperor,
    /// Consul and its derivatives.
    Consul,
    /// Aedile and its derivatives.
    Aedile,
    /// Apparitor and its derivatives.
    Apparitor,
    /// Quaestor and its derivatives.
    Quaestor,
}

/// One split-sealed visual case. Factual answers and annotation bytes are held separately.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PanelCase {
    /// Unique stable task identifier.
    pub id: String,
    /// Task family with complete independent final coverage.
    pub family: String,
    /// Positives and related perturbations share this pair identifier.
    pub pair: String,
    /// Source-disjoint panel partition.
    pub partition: Partition,
    /// Frozen perturbation or control type.
    pub variant: Variant,
    /// Reserved evaluation-only workflow lineage when present.
    pub ratio: Option<RatioWorkflow>,
    /// Reviewed rights for the sealed task.
    pub license: String,
    /// Recorded origin and attribution of task materials.
    pub provenance: String,
    /// Task source fingerprint before derived transformations.
    pub lineage: [u8; 32],
    /// Transitive source and derivative fingerprints.
    pub ancestors: Vec<[u8; 32]>,
    /// Digest of the exact two-segment prompt JSON.
    pub prompt_sha256: [u8; 32],
    /// Digest of canonical decoded RGB8 bytes if present.
    pub image_sha256: Option<[u8; 32]>,
    /// Digest of the equivalent ordered UTF-8 observations.
    pub text_sha256: [u8; 32],
    /// Digest of the independent sealed adjudication bytes.
    pub judgement_sha256: [u8; 32],
}

impl PanelCase {
    pub(super) fn task_digest(&self) -> [u8; 32] {
        let mut bytes = [0; 97];
        bytes[..32].copy_from_slice(&self.prompt_sha256);
        bytes[32..64].copy_from_slice(&self.text_sha256);
        if let Some(image) = self.image_sha256 {
            bytes[64] = 1;
            bytes[65..].copy_from_slice(&image);
        }
        digest(&bytes)
    }

    fn fingerprints(&self) -> impl Iterator<Item = [u8; 32]> + '_ {
        [
            self.lineage,
            self.prompt_sha256,
            self.text_sha256,
            self.judgement_sha256,
            self.task_digest(),
        ]
        .into_iter()
        .chain(self.ancestors.iter().copied())
        .chain(self.image_sha256)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    protocol: String,
    cases: Vec<PanelCase>,
}

/// A matched evaluation manifest validated against its independently held pin.
pub struct Panel {
    identity: [u8; 32],
    cases: BTreeMap<String, PanelCase>,
}

/// Metadata presented for pre-read screening in a separate, explicitly authorized study.
#[derive(Serialize)]
pub struct TrainingSource {
    /// Fingerprint of the exact proposed artifact.
    pub artifact: [u8; 32],
    /// Fingerprint of its root source.
    pub lineage: [u8; 32],
    /// Declared transitive transformations or derivations.
    pub ancestors: Vec<[u8; 32]>,
    /// Workflow lineage, denied for training.
    pub ratio: Option<RatioWorkflow>,
}

impl Panel {
    /// Verifies the exact panel bytes, paired coverage, and transitive split boundaries.
    pub fn open(bytes: &[u8], approved: [u8; 32]) -> Result<Self, VisionError> {
        if bytes.len() > MAX_PANEL_BYTES || digest(bytes) != approved {
            return Err(VisionError::Denied("panel pin"));
        }
        let manifest: Manifest =
            serde_json::from_slice(bytes).map_err(|_| VisionError::Incompatible("panel schema"))?;
        if manifest.version != 1 || manifest.protocol != PROTOCOL {
            return Err(VisionError::Incompatible("panel protocol"));
        }
        let cases = check_cases(manifest.cases)?;
        Ok(Self { identity: approved, cases })
    }

    /// Seal identity to attach to every matched observation.
    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    /// Resolves an exact sealed case ID.
    pub fn case(&self, id: &str) -> Option<&PanelCase> {
        self.cases.get(id)
    }

    /// Lists only cases in the selected partition.
    pub fn cases(&self, partition: Partition) -> impl Iterator<Item = &PanelCase> {
        self.cases.values().filter(move |case| case.partition == partition)
    }

    /// Rejects withdrawn approval, Ratio genealogy, and any evaluated asset or ancestor
    /// by its sealed fingerprint before a caller obtains input access. This is a single
    /// defensive check, separate from any positive authorization or training capability.
    pub fn screen_training_metadata(
        &self,
        source: &TrainingSource,
        approved: Option<[u8; 32]>,
    ) -> Result<(), VisionError> {
        let declared = serde_json::to_vec(source)
            .map_err(|_| VisionError::Incompatible("training lineage"))?;
        if approved != Some(digest(&declared)) || source.ratio.is_some() {
            return Err(VisionError::Denied("training source eligibility"));
        }
        let ancestry: BTreeSet<_> = std::iter::once(source.artifact)
            .chain(std::iter::once(source.lineage))
            .chain(source.ancestors.iter().copied())
            .collect();
        if self.cases.values().any(|case| case.fingerprints().any(|id| ancestry.contains(&id))) {
            return Err(VisionError::Denied("held-out visual derivative"));
        }
        Ok(())
    }
}

fn check_cases(cases: Vec<PanelCase>) -> Result<BTreeMap<String, PanelCase>, VisionError> {
    let mut by_id = BTreeMap::new();
    let mut ancestry = BTreeMap::new();
    let mut pairs = BTreeMap::new();
    let mut positives = BTreeSet::new();
    let mut expected_pairs = BTreeSet::new();
    let mut families: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
    for case in cases {
        if [&case.id, &case.family, &case.pair, &case.license, &case.provenance]
            .into_iter()
            .any(|value| value.trim().is_empty())
            || case.image_sha256.is_none() != (case.variant == Variant::NoImage)
            || (case.variant == Variant::UnseenComposition && case.partition != Partition::Final)
            || (case.ratio.is_some() && case.partition != Partition::Final)
        {
            return Err(VisionError::Incompatible("panel case"));
        }
        for id in case.fingerprints() {
            if ancestry.insert(id, case.partition).is_some_and(|split| split != case.partition) {
                return Err(VisionError::Denied("visual split ancestry"));
            }
        }
        let pair_key = (case.family.clone(), case.pair.clone());
        let binding = (case.partition, case.lineage, case.prompt_sha256);
        if pairs.insert(pair_key.clone(), binding).is_some_and(|earlier| earlier != binding) {
            return Err(VisionError::Denied("paired visual lineage or prompt"));
        }
        if case.variant == Variant::Positive && !positives.insert(pair_key.clone()) {
            return Err(VisionError::Incompatible("duplicate positive baseline"));
        }
        if case.variant.needs_positive() {
            expected_pairs.insert(pair_key);
        }
        let final_variants = families.entry(case.family.clone()).or_default();
        if case.partition == Partition::Final {
            final_variants.insert(case.variant);
        }
        if by_id.insert(case.id.clone(), case).is_some() {
            return Err(VisionError::Incompatible("duplicate panel case"));
        }
    }
    if families.is_empty()
        || families
            .values()
            .any(|variants| Variant::REQUIRED.iter().any(|variant| !variants.contains(variant)))
    {
        return Err(VisionError::Incompatible("missing matched visual coverage"));
    }
    if !expected_pairs.is_subset(&positives) {
        return Err(VisionError::Incompatible("missing paired positive baseline"));
    }
    Ok(by_id)
}
