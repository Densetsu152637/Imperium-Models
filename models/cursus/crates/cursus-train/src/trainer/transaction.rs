use std::path::Path;
use std::time::Instant;

use cursus_model::looped::{LoopLm, TrainingBatch, TrainingLane};

use super::Trainer;
use crate::{
    Error, Result,
    admission::{AuthorityProvider, Purpose, StagedShards},
    checkpoint::{Checkpoint, Durability, Journal},
    ledger::Cost,
    state::{AttemptRecord, Observation, State, StopReason},
    step::{Accumulated, Optimizer, apply},
};

#[cfg(feature = "cuda")]
use super::cuda;

pub(super) struct Commit {
    pub model: LoopLm,
    pub optimizer: Optimizer,
    pub state: State,
    pub digest: String,
    pub durability: Durability,
}

pub(super) struct StepInput<'a> {
    pub authority: &'a dyn AuthorityProvider,
    pub staged: &'a StagedShards,
    pub prior: Cost,
    pub start: Instant,
}

impl Trainer {
    pub(super) fn step_inner(
        &mut self,
        input: &StepInput<'_>,
        path: &Path,
        observe: &mut impl FnMut() -> Observation,
        attempt: &mut AttemptRecord,
        journal: &mut Journal,
    ) -> Result<Commit> {
        let StepInput { authority, prior, start, .. } = *input;
        if self.state.step >= self.plan.run().schedule.steps {
            return Err(Error::Stop(StopReason::ScheduleComplete));
        }
        self.poll(observe(), start, prior, attempt)?;
        #[cfg(feature = "cuda")]
        if let Some(guard) = &mut self.guard {
            cuda::check_guard(guard.begin_step(attempt.next_step))?;
        }
        let mut next = self.state.clone();
        let accumulated = self.accumulate(input, observe, attempt, &mut next)?;
        self.live(authority, Purpose::Train)?;
        let run = self.plan.run();
        let (model, optimizer, mut work) = apply(
            &self.model,
            &self.optimizer,
            accumulated,
            run.optimizer,
            run.schedule.learning_rate,
            &run.arm(self.arm).mask.selection,
        )?;
        self.device.sync().map_err(|_| Error::Stop(StopReason::DeviceLost))?;
        #[cfg(feature = "cuda")]
        if let Some(guard) = &mut self.guard {
            cuda::check_guard(guard.end_step(attempt.next_step, true, &self.device))?;
        }
        self.poll(observe(), start, prior, attempt)?;
        work.optimizer_steps = 1;
        next.step = attempt.next_step;
        next.work.add(work);
        attempt.work = work;
        self.live(authority, Purpose::Train)?;
        let mut checkpoint =
            Checkpoint::capture(&self.plan, self.arm, self.capacity, &model, &optimizer, &next)
                .map_err(|_| Error::Stop(StopReason::Checkpoint))?;
        self.poll(observe(), start, prior, attempt)?;
        self.live(authority, Purpose::Train)?;
        let frame = checkpoint.stage(path).map_err(|_| Error::Stop(StopReason::Checkpoint))?;
        self.poll(observe(), start, prior, attempt)?;
        next.cost = prior.total(attempt.cost);
        checkpoint.header.state = next.clone();
        let frame =
            frame.seal(checkpoint.header).map_err(|_| Error::Stop(StopReason::Checkpoint))?;
        journal.prepare(path, attempt.clone(), &frame.digest)?;
        self.live(authority, Purpose::Train)?;
        let digest = frame.digest.clone();
        let durability = frame.publish(path).map_err(|_| Error::Stop(StopReason::Checkpoint))?;
        Ok(Commit { model, optimizer, state: next, digest, durability })
    }

    fn accumulate(
        &self,
        input: &StepInput<'_>,
        observe: &mut impl FnMut() -> Observation,
        attempt: &mut AttemptRecord,
        next: &mut State,
    ) -> Result<Accumulated> {
        let mut result = Accumulated::default();
        for _ in 0..self.plan.run().accumulation {
            let tokens = self.sample(input.authority, input.staged, next, attempt)?;
            let observed: Vec<_> =
                tokens.iter().map(|ids| vec![true; ids.len().saturating_sub(1)]).collect();
            let lanes: Vec<_> = tokens
                .iter()
                .zip(&observed)
                .map(|(ids, mask)| TrainingLane::single(ids, mask))
                .collect();
            let batch = TrainingBatch::new(self.model.config(), &lanes)?;
            let mut forecast = attempt.work;
            forecast.add_batch(&batch)?;
            if input.prior.work_macs.saturating_add(forecast.macs())
                > self.plan.run().budget(self.arm).work_macs
            {
                return Err(Error::Stop(StopReason::Work));
            }
            self.live(input.authority, Purpose::Train)?;
            let outcome = result.add(&self.model, &batch);
            attempt.work = result.work;
            attempt.cost.work_macs = attempt.cost.work_macs.max(attempt.work.macs());
            outcome?;
            self.poll(observe(), input.start, input.prior, attempt)?;
        }
        Ok(result)
    }
}
