use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{
    Arm, Comparison, MatchedReceipt, Panel, PanelCase, PcLimits, RouteFailure, Stage, Variant,
    VisionError, digest,
};

/// Source-pixel, top-left, half-open rectangle.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Box2d {
    /// Left offset from the source image origin.
    pub x: u32,
    /// Top offset from the source image origin.
    pub y: u32,
    /// Positive horizontal extent in source pixels.
    pub width: u32,
    /// Positive vertical extent in source pixels.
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
    /// Exact independent observation label.
    pub label: String,
    /// Source-pixel region when supplied.
    pub region: Option<Box2d>,
}

/// Structured adjudication of a response. Empty decision and claims represent abstention.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    /// Adjudicated task decision, absent for abstention.
    pub decision: Option<String>,
    /// The independently decoded asserted observations.
    pub claims: Vec<Claim>,
}

/// Frozen independent judgement. Absent expected answer is meaningful when scorable.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Judgement {
    /// Whether the sealed task has an independently scorable decision.
    pub scorable: bool,
    /// Source width and height matching the registered preprocessing.
    pub frame: [u32; 2],
    /// Independent decision and annotations frozen with the task.
    pub expected: Answer,
}

/// Outcome adjudicated for one actual driver attempt.
#[derive(Debug)]
pub enum Outcome {
    /// The independent evaluator supplied a downstream answer.
    Answered(Answer),
    /// Model execution or subsequent task completion failed.
    Failed,
    /// Model execution or subsequent task completion timed out.
    TimedOut,
    /// A registered route could not be opened.
    Unavailable,
    /// The registered route was incompatible with the request.
    Incompatible,
    /// An authorization or byte-integrity boundary refused execution.
    Denied,
}

/// Distinguishes external measurements from arithmetic fixture controls.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MeterBasis {
    /// External meters supplied observed peaks and cost under the registered schedule.
    Observed,
    /// Synthetic values for metric and receipt-validation fixtures.
    SyntheticFixture,
}

/// Whole-route resource receipt. Driver times and tokens corroborate the observer's receipt.
#[derive(Clone, Copy, Debug)]
pub struct Metering {
    /// Marks fixture resource data explicitly.
    pub basis: MeterBasis,
    /// Frozen machine identity and capacities, copied from the comparison registration.
    pub limits: PcLimits,
    /// Complete charged elapsed time in nanoseconds, including driver processing.
    pub elapsed_ns: u64,
    /// Image extraction nanoseconds measured inside the driver.
    pub extraction_ns: u64,
    /// Peak host memory in bytes, measured by the external observer.
    pub peak_host_bytes: u64,
    /// Peak accelerator memory in bytes, measured by the external observer.
    pub peak_device_bytes: u64,
    /// Charged cost under the frozen schedule, in micro-units.
    pub cost_micro_units: u64,
    /// Image positions observed at decoder input.
    pub image_tokens: usize,
}

impl Metering {
    fn fits(self) -> bool {
        self.peak_host_bytes <= self.limits.host_bytes
            && self.peak_device_bytes <= self.limits.device_bytes
    }
}

/// Independently adjudicated record associated with one immutable driver receipt.
pub struct ScoredCell<'a> {
    /// Issued only by a driver using this comparison registration.
    pub receipt: &'a MatchedReceipt,
    /// Exact bytes whose hash was independently sealed with the task.
    pub judgement: &'a [u8],
    /// Independent adjudication against the actual driver result.
    pub outcome: Outcome,
    /// Whole selected route measurements, retained for failed attempts as well.
    pub metering: Option<Metering>,
}

/// Counters over planned, attempted, completed and observed cells for one stratum and arm.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Counts {
    /// All planned cells represented in the supplied records, regardless of outcome.
    pub attempted: usize,
    /// Attempts yielding an adjudicable answer, including abstentions.
    pub completed: usize,
    /// All attempts with a scorable independent judgement.
    pub scorable: usize,
    /// Scorable attempts yielding the expected decision.
    pub correct: usize,
    /// Annotated image regions across all attempts, including failed and missing outcomes.
    pub annotated_regions: usize,
    /// Annotated regions from the subset of attempts that yielded answers.
    pub completed_annotated_regions: usize,
    /// One-to-one grounded region matches with intersection-over-union at least 0.5.
    pub localized_regions: usize,
    /// Sum of matched IoU rounded down to millionths per matched region.
    pub matched_iou_millionths: u128,
    /// All claims made by completed answers.
    pub reported_claims: usize,
    /// Claims without a unique supporting annotation among the completed answers.
    pub unsupported_claims: usize,
    /// Abstentions on blank or ambiguous cells.
    pub absent_evidence_abstentions: usize,
    /// Answer changes justified by a changed sealed judgement in a paired cell.
    pub warranted_corrections: usize,
    /// Answer changes away from a correct positive baseline without support.
    pub harmful_flips: usize,
    /// No-image failures where the matched text control succeeded.
    pub text_regressions: usize,
    /// Metered attempts exceeding the fixed machine limits.
    pub fit_failures: usize,
    /// Attempts missing compatible runtime or resource evidence.
    pub missing_observations: usize,
    /// Attempts whose resource receipts explicitly contain fixture values.
    pub synthetic_metering: usize,
    /// Total image positions observed by the driver.
    pub image_tokens: u128,
    /// Maximum metered peak host bytes among the attempts.
    pub peak_host_bytes: u64,
    /// Maximum metered peak accelerator bytes among the attempts.
    pub peak_device_bytes: u64,
    /// Sum of all charged attempt time in nanoseconds.
    pub elapsed_ns: u128,
    /// Sum of driver image extraction time in nanoseconds.
    pub extraction_ns: u128,
    /// Total charged micro-units over all corroborated attempts, including failed attempts.
    pub cost_micro_units: u128,
}

/// Per-arm and per-family denominators. Statistical qualification is a separate evaluation.
pub struct Score {
    /// Counts across all planned tasks by route and modality.
    pub overall: BTreeMap<Arm, Counts>,
    /// Counts by task family, perturbation and arm.
    pub strata: BTreeMap<(String, Variant, Arm), Counts>,
    /// Whether compatible driver, adjudication, and resource records cover the sealed partition.
    pub complete: bool,
    /// Complete coverage based entirely on externally observed receipts.
    pub fully_observed: bool,
}

struct Evaluated<'a> {
    case: &'a PanelCase,
    cell: &'a ScoredCell<'a>,
    judgement: Judgement,
}

type CaseCells<'a> = BTreeMap<(&'a str, Arm), Evaluated<'a>>;

/// Scores every declared case and arm in a registered partition. Missing cells invalidate the
/// packet. Explicit failed cells preserve denominators, and fixture meters never become observed.
pub fn score<'a>(
    panel: &'a Panel,
    comparison: &Comparison,
    cells: &'a [ScoredCell<'a>],
) -> Result<Score, VisionError> {
    let evaluated = check_cells(panel, comparison, cells)?;
    let mut overall: BTreeMap<Arm, Counts> = BTreeMap::new();
    let mut strata: BTreeMap<(String, Variant, Arm), Counts> = BTreeMap::new();
    for current in evaluated.values() {
        let mut counts = counts(current);
        paired_counts(current, &evaluated, &mut counts)?;
        let arm = current.cell.receipt.arm();
        let case = current.case;
        overall.entry(arm).or_default().add(&counts);
        strata.entry((case.family.clone(), case.variant, arm)).or_default().add(&counts);
    }
    let complete = overall.values().all(|counts| counts.missing_observations == 0);
    let fully_observed = complete && overall.values().all(|counts| counts.synthetic_metering == 0);
    Ok(Score { overall, strata, complete, fully_observed })
}

fn check_cells<'a>(
    panel: &'a Panel,
    comparison: &Comparison,
    cells: &'a [ScoredCell<'a>],
) -> Result<CaseCells<'a>, VisionError> {
    let expected = panel.cases(comparison.partition()).count() * Arm::ALL.len();
    if expected == 0 || cells.len() != expected {
        return Err(VisionError::Incompatible("incomplete matched cells"));
    }
    let mut checked = BTreeMap::new();
    for cell in cells {
        let receipt = cell.receipt;
        let case =
            panel.case(receipt.case_id()).ok_or(VisionError::Denied("unknown score case"))?;
        let judgement = check_cell(panel, comparison, case, cell)?;
        if checked
            .insert((receipt.case_id(), receipt.arm()), Evaluated { case, cell, judgement })
            .is_some()
        {
            return Err(VisionError::Incompatible("duplicate score cell"));
        }
    }
    Ok(checked)
}

fn check_cell(
    panel: &Panel,
    comparison: &Comparison,
    case: &PanelCase,
    cell: &ScoredCell<'_>,
) -> Result<Judgement, VisionError> {
    if !comparison.owns(panel, case, cell.receipt)
        || cell.judgement.len() > 64 * 1024
        || digest(cell.judgement) != case.judgement_sha256
    {
        return Err(VisionError::Denied("unregistered receipt or sealed judgement"));
    }
    let permitted_outcome = matches!(
        (cell.receipt.status(), &cell.outcome),
        (Ok(_), Outcome::Answered(_) | Outcome::Failed | Outcome::TimedOut)
            | (Err(RouteFailure::Execution), Outcome::Failed)
            | (Err(RouteFailure::TimedOut), Outcome::TimedOut)
            | (Err(RouteFailure::Unavailable), Outcome::Unavailable)
            | (Err(RouteFailure::Incompatible), Outcome::Incompatible)
            | (Err(RouteFailure::Denied), Outcome::Denied)
    );
    if !permitted_outcome {
        return Err(VisionError::Denied("adjudication differs from driver outcome"));
    }
    if let Some(meter) = cell.metering {
        check_meter(comparison, cell.receipt, meter)?;
    }
    let judgement: Judgement = serde_json::from_slice(cell.judgement)
        .map_err(|_| VisionError::Incompatible("judgement schema"))?;
    check_judgement(case, &judgement, comparison.frame())?;
    Ok(judgement)
}

fn check_meter(
    comparison: &Comparison,
    receipt: &MatchedReceipt,
    meter: Metering,
) -> Result<(), VisionError> {
    if meter.limits != comparison.limits()
        || meter.image_tokens != receipt.image_tokens()
        || u128::from(meter.extraction_ns) != receipt.extraction().as_nanos()
        || u128::from(meter.elapsed_ns) < receipt.elapsed().as_nanos()
        || meter.extraction_ns > meter.elapsed_ns
        || meter.elapsed_ns == 0
        || meter.peak_host_bytes == 0
        || (meter.basis == MeterBasis::SyntheticFixture && comparison.stage() != Stage::Correctness)
    {
        return Err(VisionError::Denied(
            "resource receipt differs from driver or machine registration",
        ));
    }
    Ok(())
}

pub(super) fn check_judgement(
    case: &PanelCase,
    judgement: &Judgement,
    frame: [u32; 2],
) -> Result<(), VisionError> {
    if judgement.frame != frame {
        return Err(VisionError::Denied("judgement frame differs from registered preprocessing"));
    }
    if judgement.expected.claims.iter().any(|claim| {
        claim.label.is_empty() || claim.region.is_some_and(|rect| !rect.in_frame(judgement.frame))
    }) {
        return Err(VisionError::Incompatible("invalid sealed claim"));
    }
    if case.variant == Variant::Positive
        && (!judgement.scorable
            || judgement.expected.decision.is_none()
            || !judgement.expected.claims.iter().any(|claim| claim.region.is_some()))
    {
        return Err(VisionError::Incompatible("missing scorable positive with grounded evidence"));
    }
    Ok(())
}

fn counts(evaluation: &Evaluated<'_>) -> Counts {
    let cell = evaluation.cell;
    let has_image = cell.receipt.arm().has_image() && evaluation.case.image_sha256.is_some();
    let annotated_regions = if has_image {
        evaluation.judgement.expected.claims.iter().filter(|claim| claim.region.is_some()).count()
    } else {
        0
    };
    let mut counts = Counts {
        attempted: 1,
        scorable: usize::from(evaluation.judgement.scorable),
        annotated_regions,
        image_tokens: cell.receipt.image_tokens() as u128,
        ..Counts::default()
    };
    if let Some(metering) = cell.metering {
        counts.fit_failures = usize::from(!metering.fits());
        counts.synthetic_metering = usize::from(metering.basis == MeterBasis::SyntheticFixture);
        counts.peak_host_bytes = metering.peak_host_bytes;
        counts.peak_device_bytes = metering.peak_device_bytes;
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
    counts.completed_annotated_regions = annotated_regions;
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

fn paired_counts(
    current: &Evaluated<'_>,
    cells: &CaseCells<'_>,
    counts: &mut Counts,
) -> Result<(), VisionError> {
    let case = current.case;
    let arm = current.cell.receipt.arm();
    if case.variant == Variant::NoImage
        && let Some(text) = match arm {
            Arm::NativeImage => Some(Arm::NativeText),
            Arm::AdapterImage => Some(Arm::AdapterText),
            Arm::NativeText | Arm::AdapterText => None,
        }
    {
        counts.text_regressions =
            usize::from(correct(&cells[&(case.id.as_str(), text)]) && !correct(current));
    }
    if !case.variant.needs_positive() {
        return Ok(());
    }
    let baseline = cells
        .values()
        .find(|other| {
            other.case.variant == Variant::Positive
                && other.case.family == case.family
                && other.case.pair == case.pair
                && other.cell.receipt.arm() == arm
        })
        .ok_or(VisionError::Incompatible("missing scored positive baseline"))?;
    let expected_change =
        baseline.judgement.expected.decision != current.judgement.expected.decision;
    if expected_change
        != matches!(case.variant, Variant::SwapChangesAnswer | Variant::Contradiction)
    {
        return Err(VisionError::Incompatible("sealed paired decision contradicts the variant"));
    }
    if let (Outcome::Answered(before), Outcome::Answered(after)) =
        (&baseline.cell.outcome, &current.cell.outcome)
    {
        let changed = before.decision != after.decision;
        counts.warranted_corrections = usize::from(changed && correct(current) && expected_change);
        counts.harmful_flips = usize::from(changed && !correct(current) && correct(baseline));
    } else {
        counts.missing_observations = 1;
    }
    Ok(())
}

impl Counts {
    fn add(&mut self, other: &Self) {
        self.attempted += other.attempted;
        self.completed += other.completed;
        self.scorable += other.scorable;
        self.correct += other.correct;
        self.annotated_regions += other.annotated_regions;
        self.completed_annotated_regions += other.completed_annotated_regions;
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
        self.synthetic_metering += other.synthetic_metering;
        self.image_tokens += other.image_tokens;
        self.peak_host_bytes = self.peak_host_bytes.max(other.peak_host_bytes);
        self.peak_device_bytes = self.peak_device_bytes.max(other.peak_device_bytes);
        self.elapsed_ns += other.elapsed_ns;
        self.extraction_ns += other.extraction_ns;
        self.cost_micro_units += other.cost_micro_units;
    }
}
