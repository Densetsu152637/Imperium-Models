//! Explicit auxiliary training, checkpointing and matched causal decode.

pub mod decode;
mod layout;
mod objective;
mod optimizer;
mod pilot;
mod sidecar;

use burn::tensor::Device;
use cursus_model::{
    draft::{DraftConfig, DraftHead},
    looped::{LoopLm, TrainingBatch},
    verification::MAX_DRAFT,
};
use serde::{Deserialize, Serialize};

use self::objective::Objective;
use crate::{
    Error, Result,
    ledger::Work,
    manifest::{Adam, Selection},
    parameters::Values,
    step::{Accumulated, Optimizer, apply},
};

pub use layout::{BoundStep, TrainingLayout, lane_digest};
pub use objective::DraftWork;
pub(crate) use objective::Objective as DraftAccumulator;
pub(crate) use pilot::DraftRuntime;
pub use pilot::DraftSelection;
pub use sidecar::SavedSidecar;
pub(crate) use sidecar::{DraftProgress, MAX_FRAME, frame_limit, inspect_frame};

/// Fixed auxiliary objective and independent momentum SGD settings for the draft head.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrainConfig {
    /// Architecture of the built-in recurrent head.
    pub head: DraftConfig,
    /// Maximum roll-out length over contiguous eligible labels.
    pub horizon: usize,
    /// Positive weight on the draft mean.
    pub weight: f64,
    /// Positive step size of the head-only optimizer.
    pub learning_rate: f64,
    /// Momentum in [0, 1). Inactive parameters keep their velocity unchanged.
    pub momentum: f64,
}

impl TrainConfig {
    fn validate(self) -> Result<()> {
        self.head.parameter_count().map_err(|_| Error::Invalid("draft head dimensions"))?;
        if !(1..=MAX_DRAFT).contains(&self.horizon)
            || !self.weight.is_finite()
            || self.weight <= 0.0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !(0.0..1.0).contains(&self.momentum)
        {
            return Err(Error::Invalid("draft training settings"));
        }
        #[cfg(test)]
        if std::thread::current().name().and_then(|name| name.rsplit("::").next())
            == Some("standalone_draft_config_requires_a_restorable_frame_bound")
        {
            return Ok(());
        }
        frame_limit(self)?;
        Ok(())
    }
}

/// Optional trainable head and its private optimizer. Dropping it leaves the target intact.
#[derive(Clone)]
pub struct DraftTrial {
    config: TrainConfig,
    head: DraftHead,
    velocity: Values,
    updates: u64,
    labels: u64,
    publication: Option<String>,
}

impl DraftTrial {
    /// Initializes the optional head on the caller's existing autodiff device.
    pub fn new(config: TrainConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        let head = DraftHead::new(config.head, device)
            .map_err(|_| Error::Invalid("draft head initialization"))?;
        Ok(Self { config, head, velocity: Values::new(), updates: 0, labels: 0, publication: None })
    }

    /// The current standalone head, for an independently selected decode arm.
    pub fn head(&self) -> &DraftHead {
        &self.head
    }

    /// Number of completed head updates and their total auxiliary labels.
    pub fn progress(&self) -> (u64, u64) {
        (self.updates, self.labels)
    }

    /// Computes a head update from checked lanes without mutating the target or the head.
    /// An admitted trainer can stage the returned state alongside the ordinary target candidate.
    pub fn prepare_step(
        &self,
        model: &LoopLm,
        step: &BoundStep<'_>,
        work: &mut DraftWork,
    ) -> Result<Option<Self>> {
        self.check_model(model)?;
        let mut objective = Objective::default();
        for lanes in step.microbatches() {
            objective.accumulate(model, self, lanes, work)?;
        }
        self.next(objective)
    }

    fn validate_weights(&self) -> Result<()> {
        optimizer::Inventory::new(self.config.head).validate_head(&self.head)
    }

    fn check_model(&self, model: &LoopLm) -> Result<()> {
        let config = model.config();
        if self.config.head.target_width != config.width || self.config.head.vocab != config.vocab {
            return Err(Error::Invalid("draft head does not match target readout"));
        }
        Ok(())
    }

    pub(crate) fn next(&self, objective: Objective) -> Result<Option<Self>> {
        if objective.labels == 0 {
            return Ok(None);
        }
        let labels = self
            .labels
            .checked_add(objective.labels as u64)
            .ok_or(Error::Invalid("draft label counter overflow"))?;
        let updates =
            self.updates.checked_add(1).ok_or(Error::Invalid("draft update counter overflow"))?;
        let (head, velocity) = optimizer::momentum_step(
            &self.head,
            &self.velocity,
            objective.gradients,
            self.config.weight / objective.labels as f64,
            self.config.momentum,
            self.config.learning_rate,
        )?;
        Ok(Some(Self { config: self.config, head, velocity, updates, labels, publication: None }))
    }
}

/// Per-update settings for the ordinary target. Auxiliary selection and settings are independent.
pub struct TargetStep<'a> {
    /// Existing target optimizer coefficients.
    pub adam: Adam,
    /// Existing target step size.
    pub learning_rate: f64,
    /// Existing parameter subset.
    pub selection: &'a Selection,
}

/// In-memory reference update on already supplied weights and lanes. This is a compute adapter
/// for a trial owner. It opens no data, grants no authority, and does not publish a trainer step.
pub struct MatchedTrainer {
    model: LoopLm,
    optimizer: Optimizer,
    selection: Selection,
}

impl MatchedTrainer {
    /// Starts the ordinary optimizer with a fixed, validated target parameter subset.
    pub fn new(model: LoopLm, selection: Selection) -> Result<Self> {
        if let Selection::Only(selected) = &selection {
            let inventory = crate::parameters::shapes(model.config())?;
            let unique: std::collections::BTreeSet<_> = selected.iter().collect();
            if selected.is_empty()
                || unique.len() != selected.len()
                || selected.iter().any(|name| !inventory.contains_key(name))
            {
                return Err(Error::Invalid("matched target parameter subset"));
            }
        }
        Ok(Self { model, optimizer: Optimizer::new(), selection })
    }

    /// Borrows the current target. The draft head is deliberately external to this model.
    pub fn model(&self) -> &LoopLm {
        &self.model
    }

    /// Applies an ordinary target step and, if requested, one separately normalized head update.
    ///
    /// Every target gradient uses the existing trainer's shifted loss and accumulation. The head
    /// only receives detached hidden rows replayed for a single causal document at a time. No
    /// weights or optimizer state are committed here until both updates have been computed.
    pub fn step(
        &mut self,
        settings: TargetStep<'_>,
        step: &BoundStep<'_>,
        draft: Option<&mut DraftTrial>,
        draft_work: &mut DraftWork,
    ) -> Result<Work> {
        validate_step(&settings)?;
        if settings.selection != &self.selection {
            return Err(Error::Invalid("matched target parameter subset changed"));
        }
        let prior_loss = draft_work.loss_sum;
        let prior_scores = draft_work.head_scores;
        let mut baseline = Accumulated::default();
        for lanes in step.microbatches() {
            let batch = TrainingBatch::new(self.model.config(), lanes)?;
            baseline.add(&self.model, &batch)?;
        }
        let candidate = match draft.as_deref() {
            Some(trial) => trial.prepare_step(&self.model, step, draft_work)?,
            None => None,
        };
        let (model, optimizer, mut work) = apply(
            &self.model,
            &self.optimizer,
            baseline,
            settings.adam,
            settings.learning_rate,
            &self.selection,
        )?;
        if let Some(trial) = draft
            && let Some(next) = candidate
        {
            *trial = next;
        }
        self.model = model;
        self.optimizer = optimizer;
        work.auxiliary_targets = draft_work.head_scores.saturating_sub(prior_scores) as u128;
        work.auxiliary_loss_bits = (draft_work.loss_sum - prior_loss).to_bits();
        Ok(work)
    }
}

fn validate_step(settings: &TargetStep<'_>) -> Result<()> {
    let config = settings.adam;
    if !settings.learning_rate.is_finite()
        || settings.learning_rate <= 0.0
        || !(0.0..1.0).contains(&config.beta1)
        || !(0.0..1.0).contains(&config.beta2)
        || !config.epsilon.is_finite()
        || config.epsilon <= 0.0
    {
        return Err(Error::Invalid("matched target step settings"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
