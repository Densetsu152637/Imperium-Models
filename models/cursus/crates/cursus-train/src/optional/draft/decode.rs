//! Independent decode selection and evidence on the existing authoritative slot.

use cursus_model::{
    draft::measurement::{Binding, Case, PairMeasurement, Policy, ReplayWork, measure_pair},
    draft::{DecodePath, DecodeWork, Inference, Published, decode},
    verification::{Slot, Verify},
};
use serde::Serialize;

use super::DraftTrial;
use crate::{Error, Result};

/// Use the ordinary serial slot, or propose with the trained head under an explicit policy.
#[derive(Default)]
pub enum DecodeArm<'a> {
    /// No draft computation during this request.
    #[default]
    Serial,
    /// Proposals are verified, and only the target slot can publish IDs.
    Draft {
        /// Head state used only for proposals.
        trial: &'a DraftTrial,
        /// Expected horizon and fallback threshold.
        policy: Policy,
    },
}

impl DecodeArm<'_> {
    /// Builds request-local fallback state. A serial request does not access any head.
    pub fn start(&self) -> Result<Inference<'_>> {
        match self {
            Self::Serial => Ok(Inference::Serial),
            Self::Draft { trial, policy } => {
                let drafting = cursus_model::draft::Drafting::new(
                    trial.head(),
                    policy.horizon,
                    policy.reject_after,
                )
                .map_err(|_| Error::Invalid("invalid draft policy"))?;
                Ok(Inference::Greedy(drafting))
            }
        }
    }
}

/// Summary of one target publication, including the work that did not survive verification.
#[derive(Debug, Eq, PartialEq, Serialize)]
pub struct BatchRecord {
    /// Target path, including serial fallback.
    pub path: DecodePath,
    /// Number of initial proposals accepted.
    pub accepted_prefix: usize,
    /// Zero-based absolute position of the first rejection.
    pub first_rejection: Option<usize>,
    /// Corrective token from the authoritative target.
    pub correction: Option<usize>,
    /// Number of proposed IDs, including the rejected suffix.
    pub proposals: usize,
}

fn record(start: usize, published: &Published) -> BatchRecord {
    let batch = &published.batch;
    BatchRecord {
        path: published.path,
        accepted_prefix: batch.accepted,
        first_rejection: batch.corrected.then_some(start + batch.accepted),
        correction: if batch.corrected { batch.tokens.get(batch.accepted).copied() } else { None },
        proposals: published.proposals.len(),
    }
}

/// Request ledger kept by the caller even when a target attempt fails.
#[derive(Default, Serialize)]
pub struct DecodeLedger {
    /// Publication transcripts, including head-disabled/absent steps.
    pub batches: Vec<BatchRecord>,
    /// Native proposal, verification and work counters.
    pub work: DecodeWork,
}

impl DecodeLedger {
    /// Runs through the authoritative decoder and records the actual commit.
    pub fn step(
        &mut self,
        slot: &mut Slot<'_>,
        inference: &mut Inference<'_>,
        options: Verify,
    ) -> Result<Published> {
        let start = slot.state().position();
        let result = decode(slot, inference, options, &mut self.work)
            .map_err(|_| Error::Invalid("draft decode refused the request"))?;
        self.batches.push(record(start, &result));
        Ok(result)
    }
}

/// Observed comparison work, including attempts that cannot be credited.
pub struct DecodeComparison {
    pair: PairMeasurement,
}

impl DecodeComparison {
    /// All original receipts, including failed, incomplete and ineligible treatments.
    pub fn evidence(&self) -> &PairMeasurement {
        &self.pair
    }

    /// Checks the independent binding and policy before constructing matched evidence.
    pub fn validate(&self, expected: &Binding, policy: Policy) -> Result<MatchedDecode<'_>> {
        validate_pair(&self.pair, expected, policy)?;
        let batches = std::array::from_fn(|arm| {
            let mut start = expected.prompt.len();
            self.pair.arms()[arm]
                .batches
                .iter()
                .map(|batch| {
                    let item = record(start, batch);
                    start += batch.batch.tokens.len();
                    item
                })
                .collect()
        });
        let replay = std::array::from_fn(|arm| self.pair.arms()[arm].replay);
        Ok(MatchedDecode { pair: &self.pair, batches, replay })
    }
}

/// Checked comparison evidence, including measured replay beyond the treatment calls.
pub struct MatchedDecode<'a> {
    /// The original head-absent, head-off, and enabled receipts.
    pub pair: &'a PairMeasurement,
    /// Per-arm rejection positions and authoritative corrections.
    pub batches: [Vec<BatchRecord>; 3],
    /// Actual reference and continuation work for each measured arm.
    pub replay: [ReplayWork; 3],
}

/// Measures treatments on the same target. A failed arm's work stays in the returned observation.
/// The head must come from a pinned sidecar. Invalid setup is refused before any treatment.
pub fn measure(
    case: Case<'_>,
    trial: &DraftTrial,
    policy: Policy,
    bytes: impl Fn(&[usize]) -> Option<Vec<u8>>,
) -> Result<DecodeComparison> {
    if trial.publication.as_deref() != Some(case.identity.head_parameters.as_str()) {
        return Err(Error::Invalid("draft comparison head differs from its pinned sidecar"));
    }
    let pair = measure_pair(case, trial.head(), policy, bytes)
        .map_err(|_| Error::Invalid("invalid matched draft setup"))?;
    Ok(DecodeComparison { pair })
}

/// Checks independently expected proposal horizon and rejection limit as well as the exact input
/// binding. The pair is evidence only and carries no run or commit permission.
pub fn validate_pair(
    pair: &PairMeasurement,
    binding: &Binding,
    expected_policy: Policy,
) -> Result<()> {
    if pair.policy() != &expected_policy {
        return Err(Error::Invalid("draft comparison policy differs"));
    }
    pair.validate_against(binding).map_err(|_| Error::Invalid("invalid matched draft comparison"))
}
