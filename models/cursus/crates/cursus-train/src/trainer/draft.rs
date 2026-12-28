use cursus_model::looped::TrainingBatch;

use super::Trainer;
use crate::{
    Error, Result,
    accounting::Work,
    admission::{AuthorityProvider, Purpose, StagedShards},
    arms::{DraftTrainingWork, runtime::ArmRuntime},
    operation::{Pending, guarded},
    optional::draft::{DraftAccumulator, DraftRuntime, DraftSelection, DraftWork},
    parameters::Values,
    state::{Observe, SelectedWork, State},
    step::{Accumulated, Optimizer},
};

pub(super) struct DraftUpdate {
    pub target: Accumulated,
    pub head: DraftAccumulator,
}

impl Trainer {
    pub(super) fn accumulate_draft(
        &self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        observe: &mut Observe<'_>,
        pending: &mut Pending,
        next: &mut State,
    ) -> Result<DraftUpdate> {
        let selected =
            self.plan.selected.as_ref().ok_or(Error::Invalid("draft selection missing"))?;
        let recipe = selected.draft.ok_or(Error::Invalid("draft recipe missing"))?;
        let runtime = self.runtime()?;
        let model = &runtime.model;
        let side = runtime.selected.as_ref().ok_or(Error::Invalid("draft runtime missing"))?;
        if side.draft.is_some() != recipe.training.is_some() {
            return Err(Error::Invalid("draft runtime and recipe differ"));
        }
        let mut update =
            DraftUpdate { target: Accumulated::default(), head: DraftAccumulator::default() };
        let mut work = DraftWork::default();
        for _ in 0..self.plan.run().accumulation {
            let samples = self.sample(authority, staged, next, &mut pending.record)?;
            let lanes = samples
                .iter()
                .map(|(index, ids)| selected.lane(*index, ids))
                .collect::<Result<Vec<_>>>()?;
            let batch = TrainingBatch::new(model.config(), &lanes)?;
            let mut target_bound = Work::default();
            target_bound.add_batch(&batch)?;
            let extra = match recipe.training {
                Some(config) => {
                    let actual = DraftAccumulator::forecast(model.config(), config, &lanes)?;
                    let (signed, targets) = selected.draft_forecast(
                        config,
                        samples.iter().map(|(index, ids)| (*index, ids.len())),
                    )?;
                    if actual != signed || targets != target_bound.target_tokens {
                        return Err(Error::Admission(
                            "sampled draft masks differ from the approved layout",
                        ));
                    }
                    actual.macs()
                }
                None => 0,
            };
            let forecast = pending
                .record
                .work
                .macs()
                .saturating_add(target_bound.macs())
                .saturating_add(extra);
            pending.forecast(forecast.max(pending.record.cost.work_macs))?;
            pending.poll(observe)?;
            pending.forecast(forecast.max(pending.record.cost.work_macs))?;
            let dense = guarded(|| {
                update.target.add_checked(model, &batch, || {
                    pending.poll(observe)?;
                    self.live(authority, Purpose::Train)
                })
            });
            self.record_draft(pending, &update.target.work, work, recipe);
            dense?;
            if let Some(head) = &side.draft {
                let result = guarded(|| {
                    update.head.accumulate_checked(model, &head.trial, &lanes, &mut work, || {
                        pending.poll(observe)?;
                        self.live(authority, Purpose::Train)
                    })
                });
                self.record_draft(pending, &update.target.work, work, recipe);
                result?;
            }
            pending.poll(observe)?;
        }
        update.target.work = pending.record.work;
        Ok(update)
    }

    fn record_draft(
        &self,
        pending: &mut Pending,
        target: &Work,
        draft: DraftWork,
        recipe: DraftSelection,
    ) {
        let mut work = *target;
        work.forward_macs = work.forward_macs.saturating_add(draft.head_forward_macs);
        work.backward_macs = work.backward_macs.saturating_add(draft.head_backward_macs);
        work.replay_macs = work.replay_macs.saturating_add(draft.target_replay_macs);
        work.auxiliary_targets = draft.head_scores as u128;
        work.auxiliary_loss_bits = draft.loss_sum.to_bits();
        pending.record.work = work;
        pending.record.cost.work_macs = pending.record.cost.work_macs.max(work.macs());
        pending
            .record
            .selected_work
            .get_or_insert_with(|| SelectedWork::new(self.plan.run().trial.task.clone()));
        pending.draft_work = Some(DraftTrainingWork {
            state_width: recipe.training.map_or(0, |config| config.head.state_width),
            horizon: recipe.training.map_or(0, |config| config.horizon),
            target_replay_macs: draft.target_replay_macs,
            head_starts: draft.head_starts,
            head_scores: draft.head_scores,
            head_transitions: draft.head_transitions,
            head_forward_macs: draft.head_forward_macs,
            head_backward_bound: draft.head_backward_macs,
            prepared_update: false,
        });
    }

    pub(super) fn update_draft(
        &self,
        objective: DraftAccumulator,
        mut check: impl FnMut(bool) -> Result<()>,
    ) -> Result<ArmRuntime> {
        let selected =
            self.plan.selected.as_ref().ok_or(Error::Invalid("draft selection missing"))?;
        let side =
            self.runtime()?.selected.as_ref().ok_or(Error::Invalid("draft runtime missing"))?;
        let draft = match &side.draft {
            Some(current) => {
                check(false)?;
                Some(match current.trial.next(objective)? {
                    Some(candidate) => {
                        check(true)?;
                        DraftRuntime::seal(candidate, &selected.digest)?
                    }
                    None => current.clone(),
                })
            }
            None => None,
        };
        let step = draft.as_ref().map_or(0, |draft| draft.trial.progress().0);
        Ok(ArmRuntime::restore(Values::new(), Optimizer::new(), step, draft))
    }
}
