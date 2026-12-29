use cursus_model::looped::{TrainingBatch, TrainingLane};

use super::{Trainer, draft::DraftUpdate};
use crate::{
    Error, Result,
    accounting::JOURNAL_LIMIT,
    admission::{AuthorityProvider, Purpose, StagedShards},
    checkpoint::{Checkpoint, Durability},
    device::FitBoundary,
    operation::{Pending, guarded},
    optional::draft::DraftAccumulator,
    parameters::Values,
    state::{Observe, Operation, State, StopReason},
    step::{Accumulated, apply},
};

#[cfg(feature = "cuda")]
use super::cuda;

/// Synthetic faults applied to the same step stages used by the public operation.
#[cfg(test)]
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum TestFault {
    Sync,
    StageIo,
    Directory,
    NonfiniteSecond,
    SettlementWall(u64),
}

enum ExtensionUpdate {
    Dense,
    Arm(Values),
    Draft(DraftAccumulator),
}

impl Trainer {
    /// Runs one metered optimizer attempt against the bound run journal.
    /// A wall stop during settlement preserves any already published optimizer frame.
    pub fn step(
        &mut self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        observe: &mut Observe<'_>,
    ) -> Result<()> {
        if self.state.step >= self.plan.run().schedule.steps {
            self.live(authority, Purpose::Train).inspect_err(|error| self.stop(error))?;
            return Err(Error::Stop(StopReason::ScheduleComplete));
        }
        let max_samples = self.plan.step_receipt_units(self.capacity)?;
        let mut pending =
            self.begin(authority, Purpose::Train, Operation::Step, self.ledger.save, max_samples)?;
        let result = guarded(|| self.step_inner(authority, staged, observe, &mut pending));
        if let Err(error) = &result {
            self.stop(error);
        }
        let published = if result.is_ok() { self.frame.as_deref() } else { None };
        #[cfg(test)]
        if published.is_some()
            && let Some(TestFault::SettlementWall(wall_ms)) = self.fault
        {
            pending.test_settlement_wall_ms = Some(wall_ms);
        }
        if self.cpu_only_fit() && self.durability == Durability::DirectoryUnconfirmed {
            pending.withhold_settlement();
        }
        let result =
            pending.complete_fit(&self.path, observe, result, published, self.fit_session.as_ref());
        if let Err(error) = &result {
            self.stop(error);
        } else if self.durability == Durability::DirectoryUnconfirmed {
            self.stop(&Error::Stop(StopReason::Checkpoint));
        }
        if let Some(draft) = pending.draft_work {
            self.draft_attempts.insert(pending.record.sequence, draft);
        }
        self.attempts.push(pending.record);
        result
    }

    fn step_inner(
        &mut self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        observe: &mut Observe<'_>,
        pending: &mut Pending,
    ) -> Result<()> {
        pending.poll(observe)?;
        self.live(authority, Purpose::Train)?;
        if let Some(session) = &self.fit_session {
            session.check_update(&self.plan, authority, pending.record.next_step)?;
        }
        #[cfg(feature = "cuda")]
        if let Some(guard) = &mut self.guard {
            #[cfg(test)]
            super::accelerator::before_driver(super::accelerator::Call::Guard)?;
            cuda::check_guard(guard.begin_step(pending.record.next_step))?;
        }
        let mut next = self.state.clone();
        let (accumulated, extension) =
            self.accumulate_extension(authority, staged, observe, pending, &mut next)?;
        self.live(authority, Purpose::Train)?;
        if let Some(session) = &self.fit_session {
            session.check_update(&self.plan, authority, pending.record.next_step)?;
        }
        let run = self.plan.run();
        #[cfg(test)]
        super::effects::record(|effects| effects.apply += 1);
        let (model, optimizer, mut work) = apply(
            self.model()?,
            &self.runtime()?.optimizer,
            accumulated,
            run.optimizer,
            run.schedule.learning_rate,
            &run.arm(self.arm).mask.selection,
        )?;
        let side = self.apply_extension(extension, authority, observe, pending, &mut work)?;
        self.sync_update()?;
        #[cfg(feature = "cuda")]
        if let (Some(guard), Some(runtime)) = (&mut self.guard, &self.runtime) {
            #[cfg(test)]
            super::accelerator::before_driver(super::accelerator::Call::Guard)?;
            cuda::check_guard(guard.end_step(pending.record.next_step, true, &runtime.device))?;
        }
        pending.poll(observe)?;
        work.optimizer_steps = 1;
        next.step = pending.record.next_step;
        next.work.add(work);
        pending.record.work = work;
        self.live(authority, Purpose::Train)?;
        let saved_model = &model;
        #[cfg(test)]
        let saved_model = if self.cpu_only_fit()
            && crate::cpu_fit_control::active(crate::cpu_fit_control::Fault::OldWeights)
        {
            self.model()?
        } else {
            saved_model
        };
        let mut checkpoint = Checkpoint::capture(
            &self.plan,
            self.arm,
            self.capacity,
            (saved_model, &optimizer, side.as_ref()),
            &next,
        )
        .map_err(|_| Error::Stop(StopReason::Checkpoint))?;
        pending.poll(observe)?;
        self.live(authority, Purpose::Train)?;
        pending.before_write(self.ledger.save.saturating_add(2 * JOURNAL_LIMIT))?;
        #[cfg(not(test))]
        let staging_path = self.path.clone();
        #[cfg(test)]
        let staging_path = if self.fault == Some(TestFault::StageIo) {
            self.path.join("payload")
        } else {
            self.path.clone()
        };
        let frame =
            checkpoint.stage(&staging_path).map_err(|_| Error::Stop(StopReason::Checkpoint))?;
        pending.measure_terminal(observe)?;
        self.live(authority, Purpose::Train)?;
        pending
            .debit_tail(crate::accounting::HEADER_LIMIT.saturating_add(2 * JOURNAL_LIMIT + 40))?;
        pending.record.frame_cost = Some(pending.record.cost);
        next.cost = pending.projected();
        checkpoint.target.header.state = next.clone();
        let frame = frame
            .seal(checkpoint.target.header)
            .map_err(|_| Error::Stop(StopReason::Checkpoint))?;
        pending.prepare(&self.path, &frame.digest)?;
        let digest = frame.digest.clone();
        let durability = pending.publish(
            || {
                #[cfg(test)]
                if self.cpu_only_fit()
                    && crate::cpu_fit_control::active(
                        crate::cpu_fit_control::Fault::StepPublication,
                    )
                {
                    return Ok(());
                }
                self.live_at(authority, Purpose::Train, FitBoundary::Publication)
            },
            || {
                #[cfg(test)]
                super::effects::record(|effects| effects.publish += 1);
                frame.publish(&self.path).map_err(|_| Error::Stop(StopReason::Checkpoint))
            },
        )?;
        // The live guards above verified the runtime and nothing can stop it through the
        // exclusive &mut borrow between publishing the frame and installing the committed tuple.
        let runtime = self.runtime.as_mut().expect("live optimizer publication");
        runtime.model = model;
        runtime.optimizer = optimizer;
        runtime.selected = side;
        self.state = next;
        self.frame = Some(digest);
        self.durability = durability;
        #[cfg(test)]
        if self.fault == Some(TestFault::Directory) {
            self.durability = Durability::DirectoryUnconfirmed;
        }
        Ok(())
    }

    fn apply_extension(
        &self,
        extension: ExtensionUpdate,
        authority: &dyn AuthorityProvider,
        observe: &mut Observe<'_>,
        pending: &mut Pending,
        work: &mut crate::accounting::Work,
    ) -> Result<Option<crate::arms::runtime::ArmRuntime>> {
        match extension {
            ExtensionUpdate::Dense => Ok(None),
            ExtensionUpdate::Arm(gradients) => self.update_selected(gradients, work),
            ExtensionUpdate::Draft(head) => self
                .update_draft(head, |prepared| {
                    if prepared && let Some(draft) = pending.draft_work.as_mut() {
                        draft.prepared_update = true;
                    }
                    pending.poll(observe)?;
                    self.live(authority, Purpose::Train)?;
                    if let Some(session) = &self.fit_session {
                        session.check_update(&self.plan, authority, pending.record.next_step)?;
                    }
                    Ok(())
                })
                .map(Some),
        }
    }

    fn accumulate_extension(
        &self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        observe: &mut Observe<'_>,
        pending: &mut Pending,
        next: &mut State,
    ) -> Result<(Accumulated, ExtensionUpdate)> {
        match &self.plan.selected {
            Some(selected) if selected.draft.is_some() => {
                let DraftUpdate { target, head } =
                    self.accumulate_draft(authority, staged, observe, pending, next)?;
                Ok((target, ExtensionUpdate::Draft(head)))
            }
            Some(_) => {
                let (target, gradients) =
                    self.accumulate_selected(authority, staged, observe, pending, next)?;
                Ok((target, ExtensionUpdate::Arm(gradients)))
            }
            None => Ok((
                self.accumulate(authority, staged, observe, pending, next)?,
                ExtensionUpdate::Dense,
            )),
        }
    }

    fn sync_update(&self) -> Result<()> {
        #[cfg(test)]
        if self.fault == Some(TestFault::Sync) {
            return Err(Error::Stop(StopReason::DeviceLost));
        }
        let runtime = self.runtime()?;
        #[cfg(test)]
        super::accelerator::require_flex(&runtime.device, super::accelerator::Call::Sync)?;
        runtime.device.sync().map_err(|_| Error::Stop(StopReason::DeviceLost))
    }

    fn accumulate(
        &self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        observe: &mut Observe<'_>,
        pending: &mut Pending,
        next: &mut State,
    ) -> Result<Accumulated> {
        let mut result = Accumulated::default();
        for _microbatch in 0..self.plan.run().accumulation {
            let tokens = self.sample(authority, staged, next, &mut pending.record)?;
            let observed: Vec<_> =
                tokens.iter().map(|(_, ids)| vec![true; ids.len().saturating_sub(1)]).collect();
            #[cfg(test)]
            let observed = if self.cpu_only_fit()
                && crate::cpu_fit_control::active(crate::cpu_fit_control::Fault::DropTarget)
            {
                let mut observed = observed;
                observed[0][0] = false;
                observed
            } else {
                observed
            };
            let lanes: Vec<_> = tokens
                .iter()
                .zip(&observed)
                .map(|((_, ids), mask)| TrainingLane::single(ids, mask))
                .collect();
            let batch = TrainingBatch::new(self.model()?.config(), &lanes)?;
            let work = batch.work()?;
            let required = [
                work.projection_macs,
                work.rotation_macs,
                work.attention_macs,
                work.readout_macs,
                work.backward_macs.unwrap_or_default(),
            ]
            .into_iter()
            .try_fold(0u128, u128::checked_add)
            .ok_or(Error::Stop(StopReason::Work))?;
            self.live(authority, Purpose::Train)?;
            pending.precharge_work(required)?;
            let outcome = guarded(|| {
                #[cfg(test)]
                super::effects::record(|effects| effects.forward += 1);
                #[cfg(test)]
                if _microbatch == 1 && self.fault == Some(TestFault::NonfiniteSecond) {
                    let mut held = crate::parameters::weights(self.model()?)?;
                    let value =
                        held.get_mut("emb.weight").ok_or(Error::Invalid("fixture embedding"))?;
                    *value = value.clone() * f32::NAN;
                    let poisoned = crate::parameters::replace(self.model()?.clone(), held)?;
                    return result.add(&poisoned, &batch);
                }
                result.add(self.model()?, &batch)
            });
            pending.record.work = result.work;
            pending.record.cost.work_macs = pending.record.cost.work_macs.max(result.work.macs());
            outcome?;
            pending.poll(observe)?;
        }
        Ok(result)
    }
}
