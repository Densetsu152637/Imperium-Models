//! Paired, explicitly enabled work measurement using the real verifier.
//!
//! All arms borrow the same target, tokenizer function and frozen workload. The
//! runner witnesses a serial continuation at every publication boundary. Receipt
//! times cover the target prefill and decode operations, including their required
//! score readbacks. The independent oracle, cache comparisons, tokenizer and
//! report serialization run outside those intervals. Use the records to assess
//! correctness and work. Latency alone does not establish a speed improvement.

mod checks;

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::verification::{Control, Request, Slot, StepWork, Target, Verify, VerifyWork};

use super::parity::{compare_prefixes, compare_slots};
use super::{DecodeWork, DraftConfig, DraftHead, Drafting, Error, Inference, Published, decode};

pub use super::parity::ParityError;
pub use checks::PairError;

/// Caller-supplied artifact identities from the pinned experiment manifest.
///
/// Use stable identities for the exact supplied implementation and artifacts.
/// The runner binds all arms to the same objects and settings independently
/// of these labels.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Identity {
    /// Target family or arm.
    pub target: String,
    /// Exact model architecture and deployment shape.
    pub model: String,
    /// Target layer schedule, policy and routing identity.
    pub layers: String,
    /// Exact target parameters, including frozen arm parameters.
    pub target_parameters: String,
    /// Exact tokenizer and decoding settings.
    pub tokenizer: String,
    /// Exact head parameters for the off and enabled arms.
    pub head_parameters: String,
    /// Dataset or case identity in the pinned experiment.
    pub workload: String,
}

/// One target and workload, shared by all measurement arms.
#[derive(Clone, Copy)]
pub struct Case<'a> {
    /// The actual immutable decoder and selected arm.
    pub target: Target<'a>,
    /// Identities of the supplied artifacts.
    pub identity: &'a Identity,
    /// Position limits and original request-local sampler.
    pub request: Request,
    /// The exact frozen legal masks, EOS and absolute boundary.
    pub control: &'a Control,
    /// The exact prompt IDs.
    pub prompt: &'a [usize],
    /// Total output budget and whether to request a verified bonus.
    pub output: Verify,
}

impl<'a> Case<'a> {
    fn bind(self) -> Binding {
        Binding {
            identity: self.identity.clone(),
            request: self.request,
            control: self.control.clone(),
            prompt: self.prompt.to_vec(),
            output: self.output,
        }
    }

    fn prime(
        self,
        work: &mut StepWork,
    ) -> (Result<Slot<'a>, crate::verification::Error>, Duration) {
        let control = self.control.clone();
        let start = Instant::now();
        let result = Slot::new_metered(self.target, self.request, Some(control), self.prompt, work);
        (result, start.elapsed())
    }
}

/// Fully bound inputs exported once with the associated receipt.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Binding {
    /// Artifact identities supplied for the actual shared inputs.
    pub identity: Identity,
    /// Request settings and initial sampler state.
    pub request: Request,
    /// The exact controls used by every phase.
    pub control: Control,
    /// Prompt IDs passed to the target.
    pub prompt: Vec<usize>,
    /// Total output budget and bonus setting.
    pub output: Verify,
}

/// Explicit proposal configuration for the enabled arm.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct Policy {
    /// Maximum proposal steps desired per call, within the slot limit.
    pub horizon: usize,
    /// Disable drafting after this many consecutive zero-acceptance corrections.
    pub reject_after: NonZeroUsize,
}

/// Required arm of a paired request.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum Arm {
    /// No head associated with the request.
    HeadAbsent,
    /// The supplied head is present and the path remains serial.
    HeadOff,
    /// Bounded greedy drafting or normal serial sampling.
    Enabled,
}

/// Receipt status. All measured work remains available on a failure.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub enum Outcome {
    /// Finished measurement and reference checks.
    Complete,
    /// Staged work was explicitly cancelled.
    Cancelled,
    /// Target refused the prompt or request.
    PrefillFailed(String),
    /// A verifier operation failed after priming.
    DecodeFailed(String),
    /// An independent serial control failed.
    ReferenceFailed(String),
    /// A completed or staged prefix differs from the reference.
    Diverged(ParityError),
    /// The tokenizer rejected an emitted ID sequence.
    TokenizerFailed,
}

/// Actual head associated with an arm and its pinned parameter identity.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct HeadBinding {
    /// The runtime head dimensions.
    pub config: DraftConfig,
    /// Identity of the supplied head parameters.
    pub parameters: String,
}

/// Work and exact output observed for one treatment of a bound input.
#[derive(Clone, Debug, Serialize)]
pub struct Receipt {
    /// Treatment exercised during this request.
    pub arm: Arm,
    /// Head architecture present in this treatment, with parameters bound by the case identity.
    pub head: Option<HeadBinding>,
    /// Whether work and parity evidence were completed.
    pub outcome: Outcome,
    /// Target work measured during submitted prompt prefill.
    pub prefill: StepWork,
    /// Elapsed prompt prefill operations.
    pub prefill_elapsed: Duration,
    /// All attempted and published decode work.
    pub decode: DecodeWork,
    /// Individual committed, corrected and discarded proposal traces.
    pub batches: Vec<Published>,
    /// Ordered committed target IDs.
    pub ids: Vec<usize>,
    /// Exact decoded continuation bytes.
    pub bytes: Vec<u8>,
    /// Number of publication boundaries checked against independent serial state.
    pub boundaries_checked: usize,
    /// One further serial operation was compared and cancelled on both states.
    pub continuation_checked: bool,
}

impl Receipt {
    fn new(arm: Arm, head: &HeadBinding) -> Self {
        Self {
            arm,
            head: (arm != Arm::HeadAbsent).then(|| head.clone()),
            outcome: Outcome::Complete,
            prefill: StepWork::default(),
            prefill_elapsed: Duration::ZERO,
            decode: DecodeWork::default(),
            batches: Vec::new(),
            ids: Vec::new(),
            bytes: Vec::new(),
            boundaries_checked: 0,
            continuation_checked: false,
        }
    }
}

/// One pairing whose arms and their exact common binding can be serialized as a receipt.
#[derive(Debug, Serialize)]
pub struct PairMeasurement {
    /// Bound target and workload.
    pub binding: Binding,
    /// Enabled head architecture and parameters.
    pub head: HeadBinding,
    /// Settings of the enabled arm.
    pub policy: Policy,
    /// As-run receipts in required arm order.
    pub arms: Vec<Receipt>,
}

/// Measures the three required treatments against independent serial controls.
///
/// Returns records even when a target fails or an arm has incomplete evidence.
/// Call [PairMeasurement::validate] before crediting the replay.
pub fn measure_pair(
    case: Case<'_>,
    head: &DraftHead,
    policy: Policy,
    detokenize: impl Fn(&[usize]) -> Option<Vec<u8>>,
) -> Result<PairMeasurement, Error> {
    let enabled = Drafting::new(head, policy.horizon, policy.reject_after)?;
    let bound_head =
        HeadBinding { config: head.config(), parameters: case.identity.head_parameters.clone() };
    let modes = [
        (Arm::HeadAbsent, Inference::Serial),
        (Arm::HeadOff, Inference::Serial),
        (Arm::Enabled, Inference::Greedy(enabled)),
    ];
    let arms = modes
        .into_iter()
        .map(|(arm, mode)| {
            let receipt = Receipt::new(arm, &bound_head);
            run(case, mode, receipt, &detokenize)
        })
        .collect();
    Ok(PairMeasurement { binding: case.bind(), head: bound_head, policy, arms })
}

fn run(
    case: Case<'_>,
    mut mode: Inference<'_>,
    mut receipt: Receipt,
    detokenize: &impl Fn(&[usize]) -> Option<Vec<u8>>,
) -> Receipt {
    let (prime, elapsed) = case.prime(&mut receipt.prefill);
    receipt.prefill_elapsed = elapsed;
    let mut slot = match prime {
        Ok(slot) => slot,
        Err(error) => {
            receipt.outcome = Outcome::PrefillFailed(error.to_string());
            return receipt;
        }
    };
    if let Err(outcome) = replay(case, &mut slot, &mut mode, &mut receipt) {
        receipt.outcome = outcome;
    }
    match detokenize(&receipt.ids) {
        Some(bytes) => receipt.bytes = bytes,
        None if receipt.outcome == Outcome::Complete => receipt.outcome = Outcome::TokenizerFailed,
        None => {}
    }
    receipt
}

fn replay(
    case: Case<'_>,
    slot: &mut Slot<'_>,
    mode: &mut Inference<'_>,
    receipt: &mut Receipt,
) -> Result<(), Outcome> {
    let mut reference = reference(case)?;
    compare_slots(slot, &reference).map_err(Outcome::Diverged)?;
    while receipt.ids.len() < case.output.budget && slot.prefix().terminal.is_none() {
        let options = Verify { budget: case.output.budget - receipt.ids.len(), ..case.output };
        let published = decode(slot, mode, options, &mut receipt.decode)
            .map_err(|error| Outcome::DecodeFailed(error.to_string()))?;
        receipt.ids.extend_from_slice(&published.batch.tokens);
        receipt.batches.push(published);
        let last = &receipt.batches[receipt.batches.len() - 1];
        replay_boundary(slot, &mut reference, &last.batch.tokens)?;
        receipt.boundaries_checked += 1;
    }
    continuation(slot, &mut reference)?;
    receipt.continuation_checked = true;
    Ok(())
}

fn reference(case: Case<'_>) -> Result<Slot<'_>, Outcome> {
    Slot::new(case.target, case.request, Some(case.control.clone()), case.prompt)
        .map_err(|error| Outcome::ReferenceFailed(error.to_string()))
}

pub(super) fn replay_boundary(
    candidate: &Slot<'_>,
    reference: &mut Slot<'_>,
    emitted: &[usize],
) -> Result<(), Outcome> {
    if emitted.is_empty() {
        return Err(Outcome::Diverged(ParityError::Output));
    }
    for &id in emitted {
        let next = reference.begin(&reference.revision()).map_err(reference_error)?;
        if reference.serial(&next, 1).map_err(reference_error)?.tokens != [id] {
            return Err(Outcome::Diverged(ParityError::Output));
        }
        reference.commit(&next).map_err(reference_error)?;
    }
    compare_slots(candidate, reference).map_err(Outcome::Diverged)
}

fn continuation(candidate: &mut Slot<'_>, reference: &mut Slot<'_>) -> Result<(), Outcome> {
    let expected = reference.begin(&reference.revision()).map_err(reference_error)?;
    let actual = candidate.begin(&candidate.revision()).map_err(reference_error)?;
    let expected_batch = reference.serial(&expected, 1).map_err(reference_error)?;
    let actual_batch = candidate.serial(&actual, 1).map_err(reference_error)?;
    if expected_batch != actual_batch {
        return Err(Outcome::Diverged(ParityError::Output));
    }
    let left = candidate.pending(&actual).map_err(reference_error)?;
    let right = reference.pending(&expected).map_err(reference_error)?;
    compare_prefixes(left, right).map_err(Outcome::Diverged)?;
    candidate.cancel(&actual).map_err(reference_error)?;
    reference.cancel(&expected).map_err(reference_error)?;
    compare_slots(candidate, reference).map_err(Outcome::Diverged)
}

fn reference_error(error: crate::verification::Error) -> Outcome {
    Outcome::ReferenceFailed(error.to_string())
}

/// Measured verifier-only failure or cancellation. This record authorizes zero output IDs.
#[derive(Debug, Serialize)]
pub struct BranchMeasurement {
    /// The same bound inputs used by the paired runner.
    pub binding: Binding,
    /// Explicit control proposal IDs.
    pub proposals: Vec<usize>,
    /// Prefill result, verifier error, or cancellation.
    pub outcome: Outcome,
    /// Work observed while priming.
    pub prefill: StepWork,
    /// Measured prefill interval.
    pub prefill_elapsed: Duration,
    /// Work observed while staging the supplied proposals.
    pub verify: VerifyWork,
    /// Measured staging and cancellation interval.
    pub verify_elapsed: Duration,
    /// Actual successful unpublished verification batch, if one was produced.
    pub staged: Option<crate::verification::Batch>,
    /// Exact state rollback was checked against an independently primed target.
    pub rollback_checked: bool,
}

/// Stages the supplied proposals and cancels any successful result.
///
/// Invalid prompts and proposals retain their completed work, attempted counts
/// and error. A cancelled or failed control is diagnostic only.
pub fn measure_cancelled_branch(case: Case<'_>, proposals: &[usize]) -> BranchMeasurement {
    let mut result = BranchMeasurement {
        binding: case.bind(),
        proposals: proposals.to_vec(),
        outcome: Outcome::Complete,
        prefill: StepWork::default(),
        prefill_elapsed: Duration::ZERO,
        verify: VerifyWork::default(),
        verify_elapsed: Duration::ZERO,
        staged: None,
        rollback_checked: false,
    };
    let (primed, elapsed) = case.prime(&mut result.prefill);
    result.prefill_elapsed = elapsed;
    let mut slot = match primed {
        Ok(slot) => slot,
        Err(error) => {
            result.outcome = Outcome::PrefillFailed(error.to_string());
            return result;
        }
    };
    result.outcome = measure_stage(&mut slot, &mut result, case.output);
    match reference(case)
        .and_then(|reference| compare_slots(&slot, &reference).map_err(Outcome::Diverged))
    {
        Ok(()) => result.rollback_checked = true,
        Err(outcome) => result.outcome = outcome,
    }
    result
}

fn measure_stage(slot: &mut Slot<'_>, result: &mut BranchMeasurement, options: Verify) -> Outcome {
    let start = Instant::now();
    let staged = (|| {
        let branch = slot.begin(&slot.revision())?;
        result.staged =
            Some(slot.verify_metered(&branch, &result.proposals, options, &mut result.verify)?);
        slot.cancel(&branch)
    })();
    result.verify_elapsed = start.elapsed();
    match staged {
        Ok(()) => Outcome::Cancelled,
        Err(error) => Outcome::DecodeFailed(error.to_string()),
    }
}
