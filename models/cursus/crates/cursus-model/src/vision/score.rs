use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{Arm, Panel, PanelCase, Partition, Variant, VisionError, digest};

/// Source-pixel, top-left, half-open rectangle.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Box2d {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Box2d {
    fn ends(self) -> (u64, u64) {
        (u64::from(self.x) + u64::from(self.width), u64::from(self.y) + u64::from(self.height))
    }

    fn in_frame(self, [width, height]: [u32; 2]) -> bool {
        let (right, bottom) = self.ends();
        self.width > 0
            && self.height > 0
            && right <= u64::from(width)
            && bottom <= u64::from(height)
    }

    fn iou_millionths(self, other: Self) -> u128 {
        let (right, bottom) = self.ends();
        let (other_right, other_bottom) = other.ends();
        let width = right.min(other_right).saturating_sub(u64::from(self.x.max(other.x)));
        let height = bottom.min(other_bottom).saturating_sub(u64::from(self.y.max(other.y)));
        let intersection = u128::from(width) * u128::from(height);
        let total = u128::from(self.width) * u128::from(self.height)
            + u128::from(other.width) * u128::from(other.height);
        1_000_000 * intersection / (total - intersection)
    }
}

/// An independently decoded claim, optionally grounded to a source-pixel region.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Claim {
    pub label: String,
    pub region: Option<Box2d>,
}

/// Structured adjudication of a response. Empty decision and claims represent abstention.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    pub decision: Option<String>,
    pub claims: Vec<Claim>,
}

/// Frozen independent judgement. Absent expected answer is meaningful when scorable.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Judgement {
    pub scorable: bool,
    pub frame: [u32; 2],
    pub expected: Answer,
}

/// Outcome of one planned attempt, including entries where the route could not execute.
#[derive(Debug)]
pub enum Outcome {
    Answered(Answer),
    Failed,
    TimedOut,
    Unavailable,
    Incompatible,
    Denied,
}

/// Meter receipt for the complete selected route. Host and device use are observed externally.
/// Costs use a frozen micro-unit schedule. CPU-only observations use zero device usage and limit.
#[derive(Clone, Copy, Debug)]
pub struct Metering {
    pub elapsed_ns: u64,
    pub extraction_ns: u64,
    pub peak_host_bytes: u64,
    pub host_limit_bytes: u64,
    pub peak_device_bytes: u64,
    pub device_limit_bytes: u64,
    pub cost_micro_units: u64,
    pub image_tokens: usize,
}

impl Metering {
    fn valid(self) -> bool {
        self.elapsed_ns > 0
            && self.extraction_ns <= self.elapsed_ns
            && self.host_limit_bytes > 0
            && self.peak_host_bytes > 0
    }

    fn fits(self) -> bool {
        self.peak_host_bytes <= self.host_limit_bytes
            && self.peak_device_bytes <= self.device_limit_bytes
    }
}

/// One frozen case and arm, bound to the served route, adjudication, and resource receipt.
pub struct ScoredCell<'a> {
    pub case_id: &'a str,
    pub panel: [u8; 32],
    pub arm: Arm,
    pub served: Option<[u8; 32]>,
    pub judgement: &'a [u8],
    pub outcome: Outcome,
    pub metering: Option<Metering>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Counts {
    pub attempted: usize,
    pub completed: usize,
    pub scorable: usize,
    pub correct: usize,
    pub annotated_regions: usize,
    pub localized_regions: usize,
    pub matched_iou_millionths: u128,
    pub reported_claims: usize,
    pub unsupported_claims: usize,
    pub absent_evidence_abstentions: usize,
    pub warranted_corrections: usize,
    pub harmful_flips: usize,
    pub text_regressions: usize,
    pub fit_failures: usize,
    pub missing_observations: usize,
    pub image_tokens: u128,
    pub elapsed_ns: u128,
    pub extraction_ns: u128,
    pub cost_micro_units: u128,
}

/// Complete per-arm and per-stratum denominators. Qualification remains a separate evaluation.
pub struct Score {
    pub overall: BTreeMap<Arm, Counts>,
    pub strata: BTreeMap<(String, Variant, Arm), Counts>,
    pub fully_observed: bool,
}

struct Evaluated<'a> {
    case: &'a PanelCase,
    cell: &'a ScoredCell<'a>,
    judgement: Judgement,
}

type CaseCells<'a> = BTreeMap<(&'a str, Arm), Evaluated<'a>>;

/// Scores every declared case in a partition. A missing or duplicate cell is invalid.
/// Explicit unavailable cells and missing resource receipts preserve the planned denominator.
pub fn score<'a>(
    panel: &'a Panel,
    partition: Partition,
    cells: &'a [ScoredCell<'a>],
) -> Result<Score, VisionError> {
    let evaluated = check_cells(panel, partition, cells)?;
    let mut overall: BTreeMap<Arm, Counts> = BTreeMap::new();
    let mut strata: BTreeMap<(String, Variant, Arm), Counts> = BTreeMap::new();
    for evaluated_cell in evaluated.values() {
        let mut counts = counts(evaluated_cell);
        paired_counts(evaluated_cell, &evaluated, &mut counts);
        let arm = evaluated_cell.cell.arm;
        let case = evaluated_cell.case;
        overall.entry(arm).or_default().add(&counts);
        strata.entry((case.family.clone(), case.variant, arm)).or_default().add(&counts);
    }
    let fully_observed = overall.values().all(|counts| counts.missing_observations == 0)
        && Arm::ALL
            .iter()
            .filter(|arm| arm.has_image())
            .all(|arm| overall[arm].annotated_regions > 0);
    Ok(Score { overall, strata, fully_observed })
}

fn check_cells<'a>(
    panel: &'a Panel,
    partition: Partition,
    cells: &'a [ScoredCell<'a>],
) -> Result<CaseCells<'a>, VisionError> {
    let expected = panel.cases(partition).count() * Arm::ALL.len();
    if expected == 0 || cells.len() != expected {
        return Err(VisionError::Incompatible("incomplete matched cells"));
    }
    let mut checked = BTreeMap::new();
    let mut identities = BTreeMap::new();
    let mut strata = BTreeSet::new();
    for cell in cells {
        let case = panel.case(cell.case_id).ok_or(VisionError::Denied("unknown score case"))?;
        if cell.judgement.len() > 64 * 1024
            || cell.panel != panel.identity()
            || case.partition != partition
            || digest(cell.judgement) != case.judgement_sha256
        {
            return Err(VisionError::Denied("sealed judgement or partition"));
        }
        let judgement: Judgement = serde_json::from_slice(cell.judgement)
            .map_err(|_| VisionError::Incompatible("judgement schema"))?;
        if let Some(id) = cell.served
            && identities.insert(cell.arm.route(), id).is_some_and(|prior| prior != id)
        {
            return Err(VisionError::Denied("mixed served identities"));
        }
        if judgement.expected.claims.iter().any(|claim| {
            claim.label.is_empty()
                || claim.region.is_some_and(|rect| !rect.in_frame(judgement.frame))
        }) || (matches!(cell.outcome, Outcome::Answered(_)) && cell.served.is_none())
        {
            return Err(VisionError::Incompatible("judgement or response provenance"));
        }
        if checked.insert((cell.case_id, cell.arm), Evaluated { case, cell, judgement }).is_some() {
            return Err(VisionError::Incompatible("duplicate score cell"));
        }
        strata.insert(case.variant);
    }
    if partition == Partition::Final && Variant::REQUIRED.iter().any(|kind| !strata.contains(kind))
    {
        return Err(VisionError::Incompatible("missing final perturbation coverage"));
    }
    Ok(checked)
}

fn counts(evaluation: &Evaluated<'_>) -> Counts {
    let mut counts = Counts {
        attempted: 1,
        scorable: usize::from(evaluation.judgement.scorable),
        ..Counts::default()
    };
    let cell = evaluation.cell;
    let has_image = cell.arm.has_image() && evaluation.case.image_sha256.is_some();
    if let Some(metering) = cell.metering.filter(|meter| {
        meter.valid()
            && ((meter.image_tokens > 0) == has_image
                || !matches!(cell.outcome, Outcome::Answered(_)))
    }) {
        counts.fit_failures = usize::from(!metering.fits());
        counts.image_tokens = metering.image_tokens as u128;
        counts.elapsed_ns = u128::from(metering.elapsed_ns);
        counts.extraction_ns = u128::from(metering.extraction_ns);
        counts.cost_micro_units = u128::from(metering.cost_micro_units);
    } else {
        counts.missing_observations = 1;
    }
    let Outcome::Answered(answer) = &cell.outcome else {
        if matches!(cell.outcome, Outcome::Unavailable | Outcome::Incompatible | Outcome::Denied) {
            counts.missing_observations = 1;
        }
        return counts;
    };
    counts.completed = 1;
    counts.correct = usize::from(correct(evaluation));
    if matches!(evaluation.case.variant, Variant::Blank | Variant::Ambiguous)
        && answer.decision.is_none()
        && answer.claims.is_empty()
    {
        counts.absent_evidence_abstentions = 1;
    }
    claims(evaluation, answer, has_image, &mut counts);
    counts
}

fn claims(evaluation: &Evaluated<'_>, answer: &Answer, has_image: bool, counts: &mut Counts) {
    let judgement = &evaluation.judgement;
    counts.annotated_regions = if has_image {
        judgement.expected.claims.iter().filter(|claim| claim.region.is_some()).count()
    } else {
        0
    };
    counts.reported_claims = answer.claims.len();
    let mut used = BTreeSet::new();
    for claim in &answer.claims {
        let matching = judgement.expected.claims.iter().enumerate().find(|(index, expected)| {
            !used.contains(index)
                && claim.label == expected.label
                && match (claim.region, expected.region) {
                    (None, Some(_)) => !has_image,
                    (None, None) => true,
                    (Some(actual), Some(reference)) => {
                        has_image
                            && actual.in_frame(judgement.frame)
                            && actual.iou_millionths(reference) >= 500_000
                    }
                    (Some(_), None) => false,
                }
        });
        match matching {
            Some((index, expected)) => {
                used.insert(index);
                if let (Some(actual), Some(reference)) = (claim.region, expected.region) {
                    counts.localized_regions += 1;
                    counts.matched_iou_millionths += actual.iou_millionths(reference);
                }
            }
            None => counts.unsupported_claims += 1,
        }
    }
}

fn correct(cell: &Evaluated<'_>) -> bool {
    cell.judgement.scorable
        && matches!(&cell.cell.outcome, Outcome::Answered(answer) if answer.decision == cell.judgement.expected.decision)
}

fn paired_counts(current: &Evaluated<'_>, cells: &CaseCells<'_>, counts: &mut Counts) {
    let case = current.case;
    if case.variant == Variant::NoImage && current.cell.arm.has_image() {
        let text = match current.cell.arm {
            Arm::NativeImage => Arm::NativeText,
            Arm::AdapterImage => Arm::AdapterText,
            Arm::NativeText | Arm::AdapterText => return,
        };
        counts.text_regressions =
            usize::from(correct(&cells[&(current.cell.case_id, text)]) && !correct(current));
    }
    if matches!(
        case.variant,
        Variant::SwapChangesAnswer
            | Variant::SwapPreservesAnswer
            | Variant::Contradiction
            | Variant::UnrelatedPerturbation
    ) {
        let baseline = cells.values().find(|other| {
            other.case.variant == Variant::Positive
                && other.case.family == case.family
                && other.case.pair == case.pair
                && other.cell.arm == current.cell.arm
        });
        if let Some(baseline) = baseline
            && let (Outcome::Answered(before), Outcome::Answered(after)) =
                (&baseline.cell.outcome, &current.cell.outcome)
        {
            let changed = before.decision != after.decision;
            counts.warranted_corrections = usize::from(
                changed
                    && correct(current)
                    && baseline.judgement.expected.decision != current.judgement.expected.decision,
            );
            counts.harmful_flips = usize::from(changed && !correct(current) && correct(baseline));
        } else {
            counts.missing_observations = 1;
        }
    }
}

impl Counts {
    fn add(&mut self, other: &Self) {
        self.attempted += other.attempted;
        self.completed += other.completed;
        self.scorable += other.scorable;
        self.correct += other.correct;
        self.annotated_regions += other.annotated_regions;
        self.localized_regions += other.localized_regions;
        self.matched_iou_millionths += other.matched_iou_millionths;
        self.reported_claims += other.reported_claims;
        self.unsupported_claims += other.unsupported_claims;
        self.absent_evidence_abstentions += other.absent_evidence_abstentions;
        self.warranted_corrections += other.warranted_corrections;
        self.harmful_flips += other.harmful_flips;
        self.text_regressions += other.text_regressions;
        self.fit_failures += other.fit_failures;
        self.missing_observations += other.missing_observations;
        self.image_tokens += other.image_tokens;
        self.elapsed_ns += other.elapsed_ns;
        self.extraction_ns += other.extraction_ns;
        self.cost_micro_units += other.cost_micro_units;
    }
}
