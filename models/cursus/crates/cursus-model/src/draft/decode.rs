use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use burn::tensor::{Tensor, TensorData};
use serde::Serialize;

use crate::verification::{
    Batch, Error as VerifyError, MAX_DRAFT, Sampling, ScoreKind, Scores, Slot, Verify, VerifyWork,
};

use super::{DraftHead, Error};

/// Explicit, request-local selection of the inference path.
#[derive(Default)]
pub enum Inference<'a> {
    /// Run only the original target operations. This is the default.
    #[default]
    Serial,
    /// Propose at most the configured horizon, then use the real target to verify.
    Greedy(Drafting<'a>),
}

/// Draft inference settings and rejection tracking for one request.
pub struct Drafting<'a> {
    head: &'a DraftHead,
    horizon: usize,
    consecutive_rejections: usize,
    rejection_limit: NonZeroUsize,
}

impl<'a> Drafting<'a> {
    /// Enables a bounded greedy head until consecutive zero-acceptance batches reach
    /// `rejection_limit`. Create a fresh value for each request.
    pub fn new(
        head: &'a DraftHead,
        horizon: usize,
        rejection_limit: NonZeroUsize,
    ) -> Result<Self, Error> {
        if !(1..=MAX_DRAFT).contains(&horizon) {
            return Err(Error::Config);
        }
        Ok(Self { head, horizon, consecutive_rejections: 0, rejection_limit })
    }

    fn observe(&mut self, batch: &Batch) {
        self.consecutive_rejections = if batch.corrected && batch.accepted == 0 {
            self.consecutive_rejections + 1
        } else {
            0
        };
    }
}

/// Path used to obtain a published batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum DecodePath {
    /// Inference is disabled or the request has no room for a proposal.
    Serial,
    /// One or more native proposals were verified against the target.
    GreedyDraft,
    /// The configured sampled request uses its original serial RNG and target.
    SampledSerial,
    /// The request exhausted its consecutive zero-acceptance allowance.
    RejectionSerial,
    /// The head could not produce a usable proposal and the target continued serially.
    InvalidHeadSerial,
}

/// Result after the original authoritative slot has published the batch.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Published {
    /// Target-authorized IDs and their verification outcome.
    pub batch: Batch,
    /// Branch selected for the attempt.
    pub path: DecodePath,
    /// Proposed IDs, including the unexamined suffix discarded after the target stopped.
    pub proposals: Vec<usize>,
}

/// Work observed by the draft wrapper, accumulated across calls for one request.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct DecodeWork {
    /// Every call, including an error or an empty terminal batch.
    pub attempts: usize,
    /// Calls that did not publish.
    pub failed: usize,
    /// Number of head initializations from a committed hidden row.
    pub head_starts: usize,
    /// Number of vocabulary score rows evaluated by the head.
    pub head_scores: usize,
    /// Number of recurrent transitions from a selected draft ID.
    pub head_transitions: usize,
    /// Valid IDs selected by the head, including those dropped after rejection or error.
    pub proposed: usize,
    /// Attempts that fell back because the head failed.
    pub invalid_head: usize,
    /// Invocations of the original verifier or serial target.
    pub verification: VerifyWork,
    /// IDs published by the target.
    pub committed: usize,
    /// Published IDs accepted from the draft.
    pub accepted: usize,
    /// Corrective IDs published by the target.
    pub corrections: usize,
    /// Bonus IDs published by the target.
    pub bonuses: usize,
    /// Time in the head and mask-selection path, including invalid proposals.
    pub head_elapsed: Duration,
    /// Time in the verification path, including the target work and score readbacks.
    pub verification_elapsed: Duration,
    /// End-to-end duration of decode attempts, including branch creation and publication.
    pub elapsed: Duration,
}

/// Stages and publishes one batch using the real slot, with serial fallback on a head failure.
///
/// This function reads the slot's actual control for each absolute proposal position. Every
/// externally visible ID is produced by the existing causal slot and its committed sampler.
/// A verifier error is returned with its work retained and no IDs published by this attempt.
pub fn decode(
    slot: &mut Slot<'_>,
    inference: &mut Inference<'_>,
    options: Verify,
    work: &mut DecodeWork,
) -> Result<Published, Error> {
    let start = Instant::now();
    work.attempts += 1;
    let result = run(slot, inference, options, work);
    work.elapsed += start.elapsed();
    match &result {
        Ok(published) => {
            let batch = &published.batch;
            work.committed += batch.tokens.len();
            work.accepted += batch.accepted;
            work.corrections += usize::from(batch.corrected);
            work.bonuses += usize::from(batch.bonus);
        }
        Err(_) => work.failed += 1,
    }
    result
}

fn run(
    slot: &mut Slot<'_>,
    inference: &mut Inference<'_>,
    options: Verify,
    work: &mut DecodeWork,
) -> Result<Published, Error> {
    let branch = slot.begin(&slot.revision())?;
    let (draft, path) = select(slot, inference, options, work);
    let start = Instant::now();
    let result = match &draft {
        Some(ids) => slot.verify_metered(&branch, ids, options, &mut work.verification),
        None => slot.serial_metered(&branch, options.budget, &mut work.verification),
    };
    work.verification_elapsed += start.elapsed();
    let batch = result?;
    slot.commit(&branch)?;
    if path == DecodePath::GreedyDraft
        && let Inference::Greedy(drafting) = inference
    {
        drafting.observe(&batch);
    }
    Ok(Published { batch, path, proposals: draft.unwrap_or_default() })
}

fn select(
    slot: &Slot<'_>,
    inference: &Inference<'_>,
    options: Verify,
    work: &mut DecodeWork,
) -> (Option<Vec<usize>>, DecodePath) {
    let Inference::Greedy(drafting) = inference else {
        return (None, DecodePath::Serial);
    };
    if slot.sampling() != Sampling::Greedy {
        return (None, DecodePath::SampledSerial);
    }
    if drafting.consecutive_rejections >= drafting.rejection_limit.get() {
        return (None, DecodePath::RejectionSerial);
    }
    let (masks, eos) = slot.proposal_masks(options.budget.min(drafting.horizon));
    if masks.len() == 0 {
        return (None, DecodePath::Serial);
    }

    let start = Instant::now();
    let result = propose(drafting.head, slot.prefix().hidden, masks, eos, work, |_, _| {});
    work.head_elapsed += start.elapsed();
    match result {
        Ok(ids) => (Some(ids), DecodePath::GreedyDraft),
        Err(_) => {
            work.invalid_head += 1;
            (None, DecodePath::InvalidHeadSerial)
        }
    }
}

pub(super) fn propose<'a>(
    head: &DraftHead,
    hidden: &Tensor<3>,
    masks: impl ExactSizeIterator<Item = &'a [bool]>,
    eos: Option<usize>,
    work: &mut DecodeWork,
    mut observe_row: impl FnMut(&[f32], usize),
) -> Result<Vec<usize>, Error> {
    head.check_hidden(hidden)?;
    let count = masks.len();
    let mut ids = Vec::with_capacity(count);
    let mut state = head.start(hidden.clone());
    work.head_starts += 1;
    let device = hidden.device();
    for (index, mask) in masks.enumerate() {
        if mask.len() != head.config().vocab {
            return Err(Error::Shape);
        }
        work.head_scores += 1;
        let logits = head.logits(state.clone()).into_data().convert::<f32>();
        let values = logits.try_into_vec::<f32>().map_err(|_| VerifyError::ScoreRow)?;
        let id = Scores::new(&values, ScoreKind::Logits, mask)?.greedy();
        observe_row(&values, id);
        ids.push(id);
        work.proposed += 1;
        if eos == Some(id) || index + 1 == count {
            break;
        }
        let token = Tensor::from_data(TensorData::new(vec![id as i32], [1, 1]), &device);
        state = head.advance(state, token);
        work.head_transitions += 1;
    }
    Ok(ids)
}
