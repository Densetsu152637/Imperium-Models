use std::time::Duration;

use serde::Serialize;

use crate::verification::{Sampling, StepWork};

use super::{Arm, Binding, HeadBinding, Outcome, Policy, Receipt};
use crate::draft::{DecodePath, DecodeWork, Published};

/// Paired observations tied to one actual input, head, policy and target.
///
/// The outer receipt owns its binding and arms. Use the shared views to inspect
/// observations or serialize the pair. The artifact labels come from the caller.
/// These observations convey no permission to run or publish an experiment.
///
/// ```
/// use cursus_model::draft::measurement::{PairMeasurement, Receipt};
///
/// fn inspect(pair: &PairMeasurement) -> Result<serde_json::Value, serde_json::Error> {
///     let _ = (pair.binding(), pair.head(), pair.policy());
///     let arms: &[Receipt] = pair.arms();
///     serde_json::to_value((pair, arms))
/// }
/// ```
///
/// An equal-output arm from another run cannot replace a measured treatment.
///
/// ```compile_fail,E0616
/// use cursus_model::draft::measurement::PairMeasurement;
///
/// fn swap_arm(pair: &mut PairMeasurement, other: &PairMeasurement) {
///     pair.arms[2] = other.arms()[2].clone();
/// }
/// ```
///
/// The binding, settings and arm data stay read-only through the public views.
///
/// ```compile_fail,E0594
/// use cursus_model::draft::measurement::PairMeasurement;
///
/// fn replace_prompt(pair: &mut PairMeasurement) {
///     pair.binding().prompt = vec![7];
/// }
/// ```
///
/// ```compile_fail,E0594
/// use cursus_model::draft::measurement::PairMeasurement;
///
/// fn replace_timing(pair: &mut PairMeasurement) {
///     pair.arms()[2].prefill_elapsed = std::time::Duration::ZERO;
/// }
/// ```
///
/// ```compile_fail,E0594
/// use cursus_model::draft::measurement::PairMeasurement;
///
/// fn replace_policy(pair: &mut PairMeasurement) {
///     pair.policy().horizon = 1;
/// }
/// ```
///
/// A serialization can be inspected as data. It cannot recreate an in-process receipt.
///
/// ```compile_fail,E0277
/// use cursus_model::draft::measurement::PairMeasurement;
///
/// let _: PairMeasurement = serde_json::from_str("{}").unwrap();
/// ```
#[derive(Debug, Serialize)]
pub struct PairMeasurement {
    binding: Binding,
    head: HeadBinding,
    policy: Policy,
    arms: Vec<Receipt>,
}

impl PairMeasurement {
    pub(super) fn new(
        binding: Binding,
        head: HeadBinding,
        policy: Policy,
        arms: Vec<Receipt>,
    ) -> Self {
        Self { binding, head, policy, arms }
    }

    /// Exact bound target and workload.
    pub fn binding(&self) -> &Binding {
        &self.binding
    }

    /// Runtime head architecture and its caller-supplied parameter identity.
    pub fn head(&self) -> &HeadBinding {
        &self.head
    }

    /// Settings used for the measured enabled arm.
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// As-run receipts in required treatment order.
    pub fn arms(&self) -> &[Receipt] {
        &self.arms
    }

    #[cfg(test)]
    pub(in crate::draft) fn arms_mut(&mut self) -> &mut Vec<Receipt> {
        &mut self.arms
    }
}

/// Why an observed set of arms cannot be credited as paired evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PairError {
    /// The required head-absent, head-off and enabled controls are missing or duplicated.
    #[error("paired evidence requires three distinct, ordered arms")]
    Arms,
    /// A supplied identity is empty or a head descriptor differs.
    #[error("paired evidence is missing an artifact identity")]
    Identity,
    /// An arm failed, omitted a comparison, or has unobserved target work.
    #[error("paired evidence contains a failed or incomplete arm")]
    Incomplete,
    /// Serial controls used the head, or the enabled arm did not exercise its intended path.
    #[error("an arm did not exercise its required treatment")]
    Treatment,
    /// Exact IDs or decoded bytes differ between arms.
    #[error("committed output differs across arms")]
    Output,
    /// Work does not reconcile with receipts or the matched target.
    #[error("work counters differ from the transcript or matched target")]
    Cost,
}

impl PairMeasurement {
    /// Compares all identities and exact workload inputs with the intended binding
    /// before applying the usual replay checks.
    pub fn validate_against(&self, expected: &Binding) -> Result<(), PairError> {
        if &self.binding != expected {
            return Err(PairError::Identity);
        }
        self.validate()
    }

    /// Checks complete controls, exact output, per-boundary parity and observed work.
    ///
    /// Failed target calls, invalid-head fallback, omitted controls and an
    /// enabled arm without committed greedy verification or sampled draws are ineligible.
    pub fn validate(&self) -> Result<(), PairError> {
        let [reference, off, enabled] = self.arms.as_slice() else {
            return Err(PairError::Arms);
        };
        if [reference.arm, off.arm, enabled.arm] != [Arm::HeadAbsent, Arm::HeadOff, Arm::Enabled] {
            return Err(PairError::Arms);
        }
        validate_identity(self, [reference, off, enabled])?;
        for receipt in [reference, off, enabled] {
            validate_receipt(receipt, self.binding.prompt.len(), self.binding.output)?;
            validate_replay(receipt, &self.binding)?;
            if receipt.batches.iter().any(|batch| {
                batch.proposals.len() > self.policy.horizon.min(self.binding.request.draft_limit)
            }) {
                return Err(PairError::Treatment);
            }
            if receipt.ids != reference.ids || receipt.bytes != reference.bytes {
                return Err(PairError::Output);
            }
            if !same_counts(receipt.prefill, reference.prefill)
                || !same_counts(
                    receipt.decode.verification.target,
                    reference.decode.verification.target,
                )
            {
                return Err(PairError::Cost);
            }
        }
        serial(reference, DecodePath::Serial)?;
        serial(off, DecodePath::Serial)?;
        match self.binding.request.sampling {
            Sampling::Greedy => drafting(enabled, self.policy.reject_after.get()),
            Sampling::Serial(_) if enabled.decode.committed == 0 => Err(PairError::Treatment),
            Sampling::Serial(_) => serial(enabled, DecodePath::SampledSerial),
        }
    }
}

fn validate_identity(pair: &PairMeasurement, arms: [&Receipt; 3]) -> Result<(), PairError> {
    let identity = &pair.binding.identity;
    if [
        &identity.target,
        &identity.model,
        &identity.layers,
        &identity.target_parameters,
        &identity.tokenizer,
        &identity.head_parameters,
        &identity.workload,
    ]
    .into_iter()
    .any(|value| value.trim().is_empty())
        || pair.head.parameters != identity.head_parameters
        || [arms[0].head.as_ref(), arms[1].head.as_ref(), arms[2].head.as_ref()]
            != [None, Some(&pair.head), Some(&pair.head)]
    {
        return Err(PairError::Identity);
    }
    Ok(())
}

fn validate_receipt(
    receipt: &Receipt,
    prompt_len: usize,
    output: crate::verification::Verify,
) -> Result<(), PairError> {
    let work = receipt.decode;
    let target = work.verification.target;
    if receipt.outcome != Outcome::Complete
        || receipt.boundaries_checked != receipt.batches.len()
        || !receipt.continuation_checked
        || receipt.prefill.attempted != receipt.prefill.completed
        || target.attempted != target.completed
        || receipt.prefill.unknown_calls != 0
        || target.unknown_calls != 0
        || work.failed != 0
    {
        return Err(PairError::Incomplete);
    }
    if receipt.ids.len() > output.budget
        || (!output.bonus && work.bonuses != 0)
        || work.committed != receipt.ids.len()
        || work.attempts != receipt.batches.len()
        || receipt.prefill.completed != prompt_len
        || receipt.prefill.readouts != prompt_len
        || target.completed != work.committed
        || target.readouts != work.committed
        || !receipt.batches.iter().flat_map(|batch| &batch.batch.tokens).eq(&receipt.ids)
    {
        return Err(PairError::Cost);
    }
    transcript(&receipt.batches, work)
}

fn validate_replay(receipt: &Receipt, binding: &Binding) -> Result<(), PairError> {
    let work = receipt.replay;
    let stop = binding.control.boundary.unwrap_or(binding.request.max_positions);
    let consumed = binding.prompt.len() + receipt.ids.len();
    let last = receipt.ids.last().copied();
    let eos = last.is_some() && last == binding.control.eos;
    let continuation_rows = usize::from(consumed < stop && !eos);
    let reference = work.reference_continuation.target;
    let candidate = work.candidate_continuation.target;
    if !same_counts(work.prefill, receipt.prefill)
        || !same_counts(work.committed.target, receipt.decode.verification.target)
        || !same_counts(reference, candidate)
        || reference.attempted != continuation_rows
        || reference.completed != continuation_rows
        || reference.readouts != continuation_rows
        || reference.unknown_calls != 0
        || work.committed.examined != 0
        || work.reference_continuation.examined != 0
        || work.candidate_continuation.examined != 0
    {
        return Err(PairError::Cost);
    }
    Ok(())
}

fn transcript(batches: &[Published], work: DecodeWork) -> Result<(), PairError> {
    let mut counted = DecodeWork::default();
    for batch in batches {
        let tokens = &batch.batch.tokens;
        let accepted = batch.batch.accepted;
        let corrected = usize::from(batch.batch.corrected);
        let bonus = usize::from(batch.batch.bonus);
        if batch.path == DecodePath::GreedyDraft {
            let proposals = &batch.proposals;
            if proposals.is_empty()
                || accepted > proposals.len()
                || accepted > tokens.len()
                || tokens[..accepted] != proposals[..accepted]
                || tokens.len() != accepted + corrected + bonus
                || (corrected != 0
                    && (proposals.get(accepted).is_none()
                        || tokens.get(accepted) == proposals.get(accepted)
                        || bonus != 0))
                || (bonus != 0 && accepted != proposals.len())
            {
                return Err(PairError::Treatment);
            }
            counted.head_starts += 1;
            counted.head_scores += proposals.len();
            counted.head_transitions += proposals.len() - 1;
            counted.proposed += proposals.len();
            counted.verification.examined += accepted + corrected;
        } else if !batch.proposals.is_empty()
            || accepted != 0
            || corrected != 0
            || bonus != 0
            || tokens.len() != 1
        {
            return Err(PairError::Treatment);
        }
        counted.accepted += accepted;
        counted.corrections += corrected;
        counted.bonuses += bonus;
    }
    if draft_counts(counted) != draft_counts(work) {
        return Err(PairError::Cost);
    }
    Ok(())
}

fn draft_counts(work: DecodeWork) -> [usize; 8] {
    [
        work.head_starts,
        work.head_scores,
        work.head_transitions,
        work.proposed,
        work.verification.examined,
        work.accepted,
        work.corrections,
        work.bonuses,
    ]
}

fn serial(receipt: &Receipt, path: DecodePath) -> Result<(), PairError> {
    if receipt.decode.invalid_head != 0
        || draft_counts(receipt.decode) != [0; 8]
        || !receipt.batches.iter().all(|batch| batch.path == path)
    {
        return Err(PairError::Treatment);
    }
    Ok(())
}

fn drafting(receipt: &Receipt, limit: usize) -> Result<(), PairError> {
    if receipt.decode.invalid_head != 0 || receipt.decode.verification.examined == 0 {
        return Err(PairError::Treatment);
    }
    let mut zero = 0;
    for published in &receipt.batches {
        if zero >= limit {
            if published.path != DecodePath::RejectionSerial {
                return Err(PairError::Treatment);
            }
        } else {
            if published.path != DecodePath::GreedyDraft {
                return Err(PairError::Treatment);
            }
            zero = if published.batch.corrected && published.batch.accepted == 0 {
                zero + 1
            } else {
                0
            };
        }
    }
    Ok(())
}

fn same_counts(a: StepWork, b: StepWork) -> bool {
    StepWork { elapsed: Duration::ZERO, ..a } == StepWork { elapsed: Duration::ZERO, ..b }
}
