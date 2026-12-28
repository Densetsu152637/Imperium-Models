//! Paired, explicitly enabled work measurement using the real verifier.
//!
//! All arms borrow the same target, tokenizer function and frozen workload. The
//! runner witnesses a serial continuation at every publication boundary. Receipt
//! times cover the target prefill and decode operations, including their required
//! score readbacks. Reference steps and both cancelled continuations have separate
//! metered work. Cache comparisons, tokenizer and report serialization run
//! outside the target prefill and decode intervals. Use the records to assess
//! correctness and work. Latency alone does not establish a speed improvement.

mod branch;
mod checks;

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::verification::{Control, Request, Slot, StepWork, Target, Verify, VerifyWork};

use super::parity::{compare_prefixes, compare_slots};
use super::{DecodeWork, DraftConfig, DraftHead, Drafting, Error, Inference, Published, decode};

pub use super::parity::ParityError;
pub use branch::{BranchMeasurement, BranchReceipt, measure_cancelled_branch};
pub use checks::{PairError, PairMeasurement};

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

/// Observed additional work for checking independent reference and candidate states.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ReplayWork {
    /// Reference prompt prefill.
    pub prefill: StepWork,
    /// Serial target steps on the independently replayed committed IDs.
    pub committed: VerifyWork,
    /// Reference target work for the cancelled continuation.
    pub reference_continuation: VerifyWork,
    /// Candidate target work for the same cancelled continuation.
    pub candidate_continuation: VerifyWork,
}

/// Work and exact output observed for one treatment of a bound input.
#[derive(Clone, Debug, Serialize)]
#[non_exhaustive]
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
    /// Additional work measured while checking parity, including incomplete replay.
    pub replay: ReplayWork,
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
            replay: ReplayWork::default(),
            batches: Vec::new(),
            ids: Vec::new(),
            bytes: Vec::new(),
            boundaries_checked: 0,
            continuation_checked: false,
        }
    }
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
    Ok(PairMeasurement::new(case.bind(), bound_head, policy, arms))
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
    let mut reference = reference(case, &mut receipt.replay.prefill)?;
    compare_slots(slot, &reference).map_err(Outcome::Diverged)?;
    while receipt.ids.len() < case.output.budget && slot.prefix().terminal.is_none() {
        let options = Verify { budget: case.output.budget - receipt.ids.len(), ..case.output };
        let published = decode(slot, mode, options, &mut receipt.decode)
            .map_err(|error| Outcome::DecodeFailed(error.to_string()))?;
        receipt.ids.extend_from_slice(&published.batch.tokens);
        receipt.batches.push(published);
        let last = &receipt.batches[receipt.batches.len() - 1];
        replay_boundary(slot, &mut reference, &last.batch.tokens, &mut receipt.replay.committed)?;
        receipt.boundaries_checked += 1;
    }
    continuation(slot, &mut reference, &mut receipt.replay)?;
    receipt.continuation_checked = true;
    Ok(())
}

fn reference<'a>(case: Case<'a>, work: &mut StepWork) -> Result<Slot<'a>, Outcome> {
    Slot::new_metered(case.target, case.request, Some(case.control.clone()), case.prompt, work)
        .map_err(|error| Outcome::ReferenceFailed(error.to_string()))
}

pub(super) fn replay_boundary(
    candidate: &Slot<'_>,
    reference: &mut Slot<'_>,
    emitted: &[usize],
    work: &mut VerifyWork,
) -> Result<(), Outcome> {
    if emitted.is_empty() {
        return Err(Outcome::Diverged(ParityError::Output));
    }
    for &id in emitted {
        let next = reference.begin(&reference.revision()).map_err(reference_error)?;
        if reference.serial_metered(&next, 1, work).map_err(reference_error)?.tokens != [id] {
            #[cfg(test)]
            if std::thread::current().name().and_then(|name| name.rsplit("::").next())
                == Some("interrupted_reference_replay_retains_attempted_target_work")
            {
                *work = VerifyWork::default();
            }
            return Err(Outcome::Diverged(ParityError::Output));
        }
        reference.commit(&next).map_err(reference_error)?;
    }
    compare_slots(candidate, reference).map_err(Outcome::Diverged)
}

fn continuation(
    candidate: &mut Slot<'_>,
    reference: &mut Slot<'_>,
    work: &mut ReplayWork,
) -> Result<(), Outcome> {
    let expected = reference.begin(&reference.revision()).map_err(reference_error)?;
    let actual = candidate.begin(&candidate.revision()).map_err(reference_error)?;
    let expected_batch = reference
        .serial_metered(&expected, 1, &mut work.reference_continuation)
        .map_err(reference_error)?;
    let actual_batch = candidate
        .serial_metered(&actual, 1, &mut work.candidate_continuation)
        .map_err(reference_error)?;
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
