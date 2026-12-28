use std::time::{Duration, Instant};

use serde::Serialize;

use crate::verification::{Batch, Slot, StepWork, Verify, VerifyWork};

use super::{Binding, Case, Outcome, reference};
use crate::draft::parity::compare_slots;

/// Verifier-only diagnostic. The branch publishes zero IDs.
#[derive(Debug, Serialize)]
pub struct BranchMeasurement {
    binding: Binding,
    #[serde(flatten)]
    receipt: BranchReceipt,
}

impl BranchMeasurement {
    /// Exact inputs used by the staged and reference branches.
    pub fn binding(&self) -> &Binding {
        &self.binding
    }

    /// Read-only observations of staged, failed or cancelled work.
    pub fn receipt(&self) -> &BranchReceipt {
        &self.receipt
    }
}

/// Measurements of an unpublished verifier branch.
#[derive(Debug, Serialize)]
#[non_exhaustive]
pub struct BranchReceipt {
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
    pub staged: Option<Batch>,
    /// Exact state rollback was checked against an independently primed target.
    pub rollback_checked: bool,
    /// Independent prompt work used to verify cancellation, including failed attempts.
    pub reference_prefill: StepWork,
}

/// Stages the supplied proposals and cancels any successful result.
///
/// Invalid prompts and proposals retain their completed work, attempted counts
/// and error. A cancelled or failed control is diagnostic only.
pub fn measure_cancelled_branch(case: Case<'_>, proposals: &[usize]) -> BranchMeasurement {
    BranchMeasurement { binding: case.bind(), receipt: observe(case, proposals) }
}

fn observe(case: Case<'_>, proposals: &[usize]) -> BranchReceipt {
    let mut receipt = BranchReceipt {
        proposals: proposals.to_vec(),
        outcome: Outcome::Complete,
        prefill: StepWork::default(),
        prefill_elapsed: Duration::ZERO,
        verify: VerifyWork::default(),
        verify_elapsed: Duration::ZERO,
        staged: None,
        rollback_checked: false,
        reference_prefill: StepWork::default(),
    };
    let (primed, elapsed) = case.prime(&mut receipt.prefill);
    receipt.prefill_elapsed = elapsed;
    let mut slot = match primed {
        Ok(slot) => slot,
        Err(error) => {
            receipt.outcome = Outcome::PrefillFailed(error.to_string());
            return receipt;
        }
    };
    receipt.outcome = measure_stage(&mut slot, &mut receipt, case.output);
    match reference(case, &mut receipt.reference_prefill)
        .and_then(|reference| compare_slots(&slot, &reference).map_err(Outcome::Diverged))
    {
        Ok(()) => receipt.rollback_checked = true,
        Err(outcome) => receipt.outcome = outcome,
    }
    receipt
}

fn measure_stage(slot: &mut Slot<'_>, receipt: &mut BranchReceipt, options: Verify) -> Outcome {
    let start = Instant::now();
    let staged = stage_and_cancel(slot, receipt, options);
    receipt.verify_elapsed = start.elapsed();
    match staged {
        Ok(()) => Outcome::Cancelled,
        Err(error) => Outcome::DecodeFailed(error.to_string()),
    }
}

fn stage_and_cancel(
    slot: &mut Slot<'_>,
    receipt: &mut BranchReceipt,
    options: Verify,
) -> Result<(), crate::verification::Error> {
    let branch = slot.begin(&slot.revision())?;
    receipt.staged =
        Some(slot.verify_metered(&branch, &receipt.proposals, options, &mut receipt.verify)?);
    slot.cancel(&branch)
}
