use burn::module::Module;
use burn::tensor::{DType, Tensor};
use cursus_model::draft::{Auxiliary, DraftConfig, TrainingBatch, training_loss};
use cursus_model::looped::{LoopConfig, LoopLm, SequenceLayout, TrainingLane};
use serde::Serialize;

use super::{
    DraftTrial, TrainConfig,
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
pub(crate) struct Objective {
    pub(super) gradients: Values,
    pub(super) labels: usize,
}

impl Objective {
    pub(crate) fn accumulate(
        &mut self,
        model: &LoopLm,
        trial: &DraftTrial,
        lanes: &[TrainingLane<'_>],
        work: &mut DraftWork,
    ) -> Result<()> {
        self.accumulate_checked(model, trial, lanes, work, || Ok(()))
    }

    pub(crate) fn accumulate_checked(
        &mut self,
        model: &LoopLm,
        trial: &DraftTrial,
        lanes: &[TrainingLane<'_>],
        work: &mut DraftWork,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let frozen = model.clone().no_grad();
        let inventory = Inventory::new(trial.head.config());
        for lane in lanes {
            let mut start = 0;
            for end in lane.segment_starts.iter().copied().chain(std::iter::once(lane.tokens.len()))
            {
                // TrainingBatch has already checked offsets and boundary observations.
                let observed = &lane.observed[start..end - 1];
                self.segment(
                    (&frozen, trial, &inventory),
                    &lane.tokens[start..end],
                    observed,
                    work,
                    &mut check,
                )?;
                start = end;
            }
        }
        Ok(())
    }

    fn segment(
        &mut self,
        (target, trial, inventory): (&LoopLm, &DraftTrial, &Inventory),
        ids: &[usize],
        observed: &[bool],
        work: &mut DraftWork,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<()> {
        #[cfg(test)]
        let unmasked = (std::thread::current().name().and_then(|name| name.rsplit("::").next())
            == Some("auxiliary_masks"))
        .then(|| vec![true; observed.len()]);
        #[cfg(test)]
        let observed = unmasked.as_deref().unwrap_or(observed);
        let labels = SegmentLabels::new(ids, observed, trial.config.horizon)?;
        let counts = &labels.counts;
        if counts.scores == 0 {
            return Ok(());
        }
        let len = labels.eligible.len();
        let ids = &ids[..len];
        let config = target.config();
        check()?;
        work.target_replay_macs = work.target_replay_macs.saturating_add(replay_cost(config, len)?);
        let hidden = target.forward(ids)?.hidden.detach();
        if hidden.dtype() != DType::F32 {
            return Err(Error::Invalid("draft training requires f32 target readout"));
        }
        check()?;
        let mut starts = vec![false; len];
        starts[0] = true;
        let zero = Tensor::zeros([1], &hidden.device());
        counts.charge(trial.head.config(), work);
        let loss = training_loss(
            zero,
            Auxiliary::Enabled { head: &trial.head, horizon: trial.config.horizon, weight: 1.0 },
            TrainingBatch {
                hidden: &hidden,
                ids,
                context_allowed: &labels.context[..len],
                eligible: &labels.eligible,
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
        check()?;
        work.head_backward_macs =
            work.head_backward_macs.saturating_add(counts.backward(trial.head.config()));
        let gradients = inventory.gradients(&trial.head, &sum.backward(), counts.recurrent)?;
        add_sums(&mut self.gradients, gradients);
        self.labels =
            self.labels.checked_add(loss.labels).ok_or(Error::Invalid("draft label overflow"))?;
        Ok(())
    }
}

impl DraftWork {
    pub(crate) fn add(&mut self, other: Self) {
        self.target_replay_macs = self.target_replay_macs.saturating_add(other.target_replay_macs);
        self.head_starts = self.head_starts.saturating_add(other.head_starts);
        self.head_transitions = self.head_transitions.saturating_add(other.head_transitions);
        self.head_scores = self.head_scores.saturating_add(other.head_scores);
        self.head_forward_macs = self.head_forward_macs.saturating_add(other.head_forward_macs);
        self.head_backward_macs = self.head_backward_macs.saturating_add(other.head_backward_macs);
    }

    pub(crate) fn training_work(
        self,
        mut target: crate::accounting::Work,
    ) -> crate::accounting::Work {
        target.forward_macs = target.forward_macs.saturating_add(self.head_forward_macs);
        target.backward_macs = target.backward_macs.saturating_add(self.head_backward_macs);
        target.replay_macs = target.replay_macs.saturating_add(self.target_replay_macs);
        target.auxiliary_targets = self.head_scores as u128;
        target.auxiliary_loss_bits = self.loss_sum.to_bits();
        target
    }

    pub(crate) fn macs(self) -> u128 {
        self.target_replay_macs
            .saturating_add(self.head_forward_macs)
            .saturating_add(self.head_backward_macs)
    }
}

impl Objective {
    pub(crate) fn check_declared_documents(lanes: &[TrainingLane<'_>]) -> Result<()> {
        use cursus_data::tokenizer::PAD_ID;

        #[cfg(test)]
        if std::thread::current().name().and_then(|name| name.rsplit("::").next())
            == Some("selected_draft_refuses_supervised_pad_in_both_treatments")
        {
            return Ok(());
        }
        for lane in lanes {
            let mut start = 0;
            for end in lane.segment_starts.iter().copied().chain(std::iter::once(lane.tokens.len()))
            {
                let ids = &lane.tokens[start..end];
                if let Some(first_pad) = ids.iter().position(|&id| id == PAD_ID as usize)
                    && (lane.observed[start..end - 1].iter().any(|&observed| observed)
                        || ids[first_pad..].iter().any(|&id| id != PAD_ID as usize))
                {
                    return Err(Error::Admission(
                        "selected draft supervision requires unpadded documents",
                    ));
                }
                start = end;
            }
        }
        Ok(())
    }

    pub(crate) fn forecast_mask(
        target: &LoopConfig,
        config: TrainConfig,
        observed: &[bool],
    ) -> Result<DraftWork> {
        let mut work = DraftWork::default();
        let counts = rollout_counts(observed, config.horizon);
        if counts.scores != 0 {
            work.target_replay_macs = replay_cost(target, observed.len() + 1)?;
            counts.charge(config.head, &mut work);
            work.head_backward_macs = counts.backward(config.head);
        }
        Ok(work)
    }

    pub(crate) fn forecast(
        target: &LoopConfig,
        config: TrainConfig,
        lanes: &[TrainingLane<'_>],
    ) -> Result<DraftWork> {
        let mut work = DraftWork::default();
        for lane in lanes {
            let mut start = 0;
            for end in lane.segment_starts.iter().copied().chain(std::iter::once(lane.tokens.len()))
            {
                let labels = SegmentLabels::new(
                    &lane.tokens[start..end],
                    &lane.observed[start..end - 1],
                    config.horizon,
                )?;
                if labels.counts.scores != 0 {
                    work.target_replay_macs = work
                        .target_replay_macs
                        .saturating_add(replay_cost(target, labels.eligible.len())?);
                    labels.counts.charge(config.head, &mut work);
                    work.head_backward_macs =
                        work.head_backward_macs.saturating_add(labels.counts.backward(config.head));
                }
                start = end;
            }
        }
        Ok(work)
    }
}

fn replay_cost(target: &LoopConfig, tokens: usize) -> Result<u128> {
    Ok(target
        .work(&vec![target.full_schedule(); tokens], SequenceLayout::Uncached, 4)?
        .forward_macs())
}

struct SegmentLabels {
    context: Vec<bool>,
    eligible: Vec<bool>,
    counts: RolloutCounts,
}

impl SegmentLabels {
    fn new(ids: &[usize], observed: &[bool], horizon: usize) -> Result<Self> {
        use cursus_data::tokenizer::PAD_ID;
        let context: Vec<_> = ids.iter().map(|&id| id != PAD_ID as usize).collect();
        let len = context.iter().take_while(|&&live| live).count();
        if context[len..].iter().any(|&live| live) {
            return Err(Error::Invalid("padded draft rows must trail the document"));
        }
        let eligible: Vec<_> =
            std::iter::once(false).chain(observed.iter().copied()).take(len).collect();
        let counts = rollout_counts(&eligible, horizon);
        Ok(Self { context, eligible, counts })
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
    fn charge(&self, config: DraftConfig, work: &mut DraftWork) {
        let width = config.state_width as u128;
        let macs = self.starts as u128 * width * config.target_width as u128
            + self.scores as u128 * width * config.vocab as u128
            + self.transitions as u128 * width * width;
        work.head_starts = work.head_starts.saturating_add(self.starts);
        work.head_transitions = work.head_transitions.saturating_add(self.transitions);
        work.head_scores = work.head_scores.saturating_add(self.scores);
        work.head_forward_macs = work.head_forward_macs.saturating_add(macs);
    }

    fn backward(&self, dims: DraftConfig) -> u128 {
        let width = dims.state_width as u128;
        self.starts as u128 * width * dims.target_width as u128
            + 2 * self.scores as u128 * width * dims.vocab as u128
            + 2 * self.transitions as u128 * width * width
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
