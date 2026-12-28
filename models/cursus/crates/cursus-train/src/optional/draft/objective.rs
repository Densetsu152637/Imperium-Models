use burn::module::Module;
use burn::tensor::{DType, Tensor};
use cursus_model::draft::{Auxiliary, DraftHead, TrainingBatch, training_loss};
use cursus_model::looped::{LoopLm, SequenceLayout, TrainingLane};
use serde::Serialize;

use super::{
    DraftTrial,
    optimizer::{Inventory, add_sums},
};
use crate::{
    Error, Result,
    parameters::{Values, finite},
};

/// Attempted forwards and completed supervision for one auxiliary update.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct DraftWork {
    /// Separate, no-gradient ordinary target computation for the head inputs.
    pub target_replay_macs: u128,
    /// Eligible origin positions whose first future ID was scored.
    pub head_starts: usize,
    /// Recurrent transitions computed, including transitions with no surviving next label.
    pub head_transitions: usize,
    /// Eligible origin and future-label pairs.
    pub head_scores: usize,
    /// Exact forward matrix MACs in the auxiliary head.
    pub head_forward_macs: u128,
    /// Upper bound for matrix backward MACs, including transitions discarded by later masks.
    pub head_backward_macs: u128,
    /// Sum of unweighted auxiliary losses over completed labels.
    pub loss_sum: f64,
}

#[derive(Default)]
pub(super) struct Objective {
    pub(super) gradients: Values,
    pub(super) labels: usize,
}

impl Objective {
    pub(super) fn accumulate(
        &mut self,
        model: &LoopLm,
        trial: &DraftTrial,
        lanes: &[TrainingLane<'_>],
        work: &mut DraftWork,
    ) -> Result<()> {
        let frozen = model.clone().no_grad();
        let inventory = Inventory::new(trial.head.config());
        for lane in lanes {
            let mut start = 0;
            for end in lane.segment_starts.iter().copied().chain(std::iter::once(lane.tokens.len()))
            {
                // TrainingBatch has already checked offsets and boundary observations.
                let observed = &lane.observed[start..end - 1];
                self.segment(&frozen, trial, &inventory, &lane.tokens[start..end], observed, work)?;
                start = end;
            }
        }
        Ok(())
    }

    fn segment(
        &mut self,
        target: &LoopLm,
        trial: &DraftTrial,
        inventory: &Inventory,
        ids: &[usize],
        observed: &[bool],
        work: &mut DraftWork,
    ) -> Result<()> {
        use cursus_data::tokenizer::PAD_ID;
        let context: Vec<_> = ids.iter().map(|&id| id != PAD_ID as usize).collect();
        let eligible = std::iter::once(false)
            .chain(
                observed
                    .iter()
                    .zip(context.iter().skip(1))
                    .map(|(&observed, &live)| observed && live),
            )
            .collect::<Vec<_>>();
        // Treat explicit pad tokens as a trailing capacity, never as a position to reseed from.
        let len = context.iter().take_while(|&&live| live).count();
        if context[len..].iter().any(|&live| live) {
            return Err(Error::Invalid("padded draft rows must trail the document"));
        }
        let counts = rollout_counts(&eligible[..len], trial.config.horizon);
        if counts.scores == 0 {
            return Ok(());
        }
        let ids = &ids[..len];
        let eligible = &eligible[..len];
        let config = target.config();
        work.target_replay_macs = work.target_replay_macs.saturating_add(
            config
                .work(&vec![config.full_schedule(); ids.len()], SequenceLayout::Uncached, 4)?
                .forward_macs(),
        );
        let hidden = target.forward(ids)?.hidden.detach();
        if hidden.dtype() != DType::F32 {
            return Err(Error::Invalid("draft training requires f32 target readout"));
        }
        let mut starts = vec![false; len];
        starts[0] = true;
        let zero = Tensor::zeros([1], &hidden.device());
        counts.charge(&trial.head, work);
        let loss = training_loss(
            zero,
            Auxiliary::Enabled { head: &trial.head, horizon: trial.config.horizon, weight: 1.0 },
            TrainingBatch {
                hidden: &hidden,
                ids,
                context_allowed: &context[..len],
                eligible,
                document_starts: &starts,
            },
        )
        .map_err(|_| Error::Invalid("draft objective refused the lane"))?;
        if loss.labels != counts.scores {
            return Err(Error::Invalid("draft loss and declared mask disagree"));
        }
        let sum = loss.auxiliary.ok_or(Error::Invalid("missing draft loss"))? * loss.labels as f64;
        if !finite(&sum) {
            return Err(Error::Invalid("nonfinite draft loss"));
        }
        work.loss_sum += f64::from(sum.clone().into_scalar::<f32>());
        let dims = trial.head.config();
        let width = dims.state_width as u128;
        let backward = counts.starts as u128 * width * dims.target_width as u128
            + 2 * counts.scores as u128 * width * dims.vocab as u128
            + 2 * counts.transitions as u128 * width * width;
        work.head_backward_macs = work.head_backward_macs.saturating_add(backward);
        let gradients = inventory.gradients(&trial.head, &sum.backward(), counts.recurrent)?;
        add_sums(&mut self.gradients, gradients);
        self.labels =
            self.labels.checked_add(loss.labels).ok_or(Error::Invalid("draft label overflow"))?;
        Ok(())
    }
}

#[derive(Default)]
struct RolloutCounts {
    starts: usize,
    transitions: usize,
    scores: usize,
    recurrent: bool,
}

impl RolloutCounts {
    fn charge(&self, head: &DraftHead, work: &mut DraftWork) {
        let config = head.config();
        let width = config.state_width as u128;
        let macs = self.starts as u128 * width * config.target_width as u128
            + self.scores as u128 * width * config.vocab as u128
            + self.transitions as u128 * width * width;
        work.head_starts = work.head_starts.saturating_add(self.starts);
        work.head_transitions = work.head_transitions.saturating_add(self.transitions);
        work.head_scores = work.head_scores.saturating_add(self.scores);
        work.head_forward_macs = work.head_forward_macs.saturating_add(macs);
    }
}

fn rollout_counts(eligible: &[bool], horizon: usize) -> RolloutCounts {
    let mut counts = RolloutCounts::default();
    let mut run = 0;
    for &present in eligible.iter().rev() {
        if present {
            run = (run + 1).min(horizon);
            counts.starts += 1;
            counts.scores += run;
            counts.transitions += run.min(horizon - 1);
            counts.recurrent |= run > 1;
        } else {
            run = 0;
        }
    }
    counts
}
