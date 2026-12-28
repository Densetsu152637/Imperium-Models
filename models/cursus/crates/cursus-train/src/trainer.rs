use std::path::Path;
use std::time::Instant;

use burn::tensor::Device;
use cursus_guard::loss::{DEVICE_LOST_EXIT, catch_device_loss};
use cursus_model::looped::{LoopLm, TrainingBatch, TrainingLane};
use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose, StagedShards},
    checkpoint::{Checkpoint, append_attempt, lock_step, unfinished_cost},
    ledger::{Cost, MemoryLedger, Work},
    manifest::{ArmId, RunManifest, Stage},
    step::{Accumulated, Optimizer, apply},
};

#[cfg(feature = "cuda")]
mod cuda;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Cancelled,
    Wall,
    Work,
    Resource,
    Checkpoint,
    NonFinite,
    DeviceLost,
    Admission,
    Input,
    ScheduleComplete,
}

impl StopReason {
    pub fn exit_code(self) -> u8 {
        if self == Self::DeviceLost { DEVICE_LOST_EXIT } else { 1 }
    }
}

/// External observations are cumulative for the current step, including any external charges.
#[derive(Clone, Copy, Debug, Default)]
pub struct Observation {
    pub stop: Option<StopReason>,
    pub cost: Cost,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub ssd_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Rng {
    pub state: u64,
    pub draws: u64,
}

impl Rng {
    fn draw(&mut self) -> u64 {
        self.draws = self.draws.saturating_add(1);
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub step: u64,
    pub cursor: u64,
    pub rng: Rng,
    pub cost: Cost,
    pub work: Work,
}

impl State {
    fn new(seed: u64) -> Self {
        Self {
            step: 0,
            cursor: 0,
            rng: Rng { state: seed, draws: 0 },
            cost: Cost::default(),
            work: Work::default(),
        }
    }

    pub(crate) fn validate(&self, run: &RunManifest, arm: ArmId) -> Result<()> {
        let budget = run.budget(arm);
        let expected = self.step.checked_mul(run.accumulation as u64);
        if self.step > run.schedule.steps
            || Some(self.rng.draws) != expected
            || self.cursor < self.rng.draws
            || self.rng.state
                != run.seeds.data.wrapping_add(self.rng.draws.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            || self.work.optimizer_steps != u128::from(self.step)
            || self.work.macs() > self.cost.work_macs
            || self.cost.work_macs > budget.work_macs
            || self.cost.wall_ms > budget.wall_ms
            || self.cost.spend_microusd > budget.spend_microusd
        {
            return Err(Error::Invalid("checkpoint counters, RNG or budget"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptRecord {
    pub run_sha256: String,
    pub arm: ArmId,
    pub next_step: u64,
    pub reason: Option<StopReason>,
    pub cost: Cost,
    pub work: Work,
}

pub struct Trainer {
    pub(crate) plan: Plan,
    pub(crate) arm: ArmId,
    model: LoopLm,
    optimizer: Optimizer,
    state: State,
    device: Device,
    capacity: [usize; 2],
    ledger: MemoryLedger,
    attempts: Vec<AttemptRecord>,
    stopped: bool,
    uncommitted_cost: Cost,
    #[cfg(feature = "cuda")]
    guard: Option<cursus_guard::training::Guard>,
    #[cfg(feature = "cuda")]
    fit_expires_unix: Option<u64>,
}

impl Trainer {
    /// Explicit CPU baseline. Authority is checked before creating the model.
    pub fn start_cpu(plan: &Plan, authority: &dyn AuthorityProvider, arm: ArmId) -> Result<Self> {
        plan.authorize(authority, Purpose::Train)?;
        let capacity = cpu_capacity(plan);
        let ledger = check_capacity(plan, arm, capacity)?;
        Self::make(plan, arm, capacity, ledger, Device::flex().autodiff(), None)
    }

    /// Rechecks current authority before opening and validating the previous frame.
    pub fn resume_cpu(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        path: &Path,
    ) -> Result<Self> {
        plan.authorize(authority, Purpose::Train)?;
        let capacity = cpu_capacity(plan);
        let ledger = check_capacity(plan, arm, capacity)?;
        let checkpoint = Checkpoint::read_bound(path, Some((plan, arm)))?;
        let uncommitted_cost =
            unfinished_cost(path, plan, arm, checkpoint.header.state.step.saturating_add(1))?;
        let mut trainer =
            Self::make(plan, arm, capacity, ledger, Device::flex().autodiff(), Some(checkpoint))?;
        trainer.uncommitted_cost = uncommitted_cost;
        Ok(trainer)
    }

    fn make(
        plan: &Plan,
        arm: ArmId,
        capacity: [usize; 2],
        ledger: MemoryLedger,
        device: Device,
        checkpoint: Option<Checkpoint>,
    ) -> Result<Self> {
        let run = plan.run();
        static INITIALIZE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let initial =
            INITIALIZE.lock().map_err(|_| Error::Invalid("model initialization is poisoned"))?;
        device.seed(run.seeds.weights);
        let model = LoopLm::new(run.arm(arm).model.clone(), &device)?;
        crate::parameters::weights(&model)?;
        drop(initial);
        let (model, optimizer, state) = match checkpoint {
            Some(checkpoint) => checkpoint.restore(model, &device)?,
            None => (model, Optimizer::new(), State::new(run.seeds.data)),
        };
        Ok(Self {
            plan: plan.clone(),
            arm,
            model,
            optimizer,
            state,
            device,
            capacity,
            ledger,
            attempts: Vec::new(),
            stopped: false,
            uncommitted_cost: Cost::default(),
            #[cfg(feature = "cuda")]
            guard: None,
            #[cfg(feature = "cuda")]
            fit_expires_unix: None,
        })
    }

    pub fn state(&self) -> &State {
        &self.state
    }
    pub fn memory_ledger(&self) -> &MemoryLedger {
        &self.ledger
    }
    pub fn attempts(&self) -> &[AttemptRecord] {
        &self.attempts
    }
    pub(crate) fn model(&self) -> &LoopLm {
        &self.model
    }

    pub fn checkpoint(&self) -> Result<Checkpoint> {
        Checkpoint::capture(self, &self.model, &self.optimizer, &self.state)
    }

    pub fn export_weights(&self) -> Result<cursus_model::looped::LoopWeights> {
        Ok(self.model.save_weights()?)
    }

    /// Runs one optimizer step and publishes one complete, atomically replaced checkpoint.
    /// A failed attempt stops the trainer instance. A new invocation must re-establish authority.
    pub fn step(
        &mut self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        path: &Path,
        mut observe: impl FnMut() -> Observation,
    ) -> Result<()> {
        if self.stopped {
            return Err(Error::Stop(StopReason::Cancelled));
        }
        let mut attempt = AttemptRecord {
            run_sha256: self.plan.digest().into(),
            arm: self.arm,
            next_step: self.state.step.saturating_add(1),
            reason: None,
            cost: Cost::default(),
            work: Work::default(),
        };
        let lock = self.plan.authorize(authority, Purpose::Train).and_then(|()| {
            lock_step(path, &self.plan, self.arm, self.state.step).map_err(|error| match error {
                Error::Admission(_) => error,
                _ => Error::Stop(StopReason::Checkpoint),
            })
        });
        let result = lock
            .as_ref()
            .map_err(|error| match error {
                Error::Stop(reason) => Error::Stop(*reason),
                _ => Error::Admission("authority or checkpoint publication refused"),
            })
            .and_then(|_| {
                catch_device_loss(|| {
                    self.step_inner(authority, staged, path, &mut observe, &mut attempt)
                })
                .map_err(|_| Error::Stop(StopReason::DeviceLost))
                .and_then(std::convert::identity)
            });
        if let Err(error) = &result {
            attempt.reason = Some(match error {
                Error::Stop(reason) => *reason,
                Error::Admission(_) => StopReason::Admission,
                _ => StopReason::Input,
            });
            attempt.work.skipped_steps = 1;
            attempt.work.optimizer_steps = 0;
            attempt.work.changed_values = 0;
            attempt.work.optimizer_states = 0;
            self.stopped = true;
        }
        self.attempts.push(attempt.clone());
        // The checkpoint is already committed on success. A failed journal write is surfaced
        // and the trainer cannot start another attempt until a new invocation.
        if let Err(error) = append_attempt(path, &attempt) {
            self.stopped = true;
            if result.is_ok() {
                return Err(error);
            }
        }
        drop(lock);
        result
    }

    fn step_inner(
        &mut self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        path: &Path,
        observe: &mut impl FnMut() -> Observation,
        attempt: &mut AttemptRecord,
    ) -> Result<()> {
        let start = Instant::now();
        self.plan.authorize(authority, Purpose::Train)?;
        if self.state.step >= self.plan.run().schedule.steps {
            return Err(Error::Stop(StopReason::ScheduleComplete));
        }
        self.poll(observe(), start, attempt)?;
        #[cfg(feature = "cuda")]
        if let Some(guard) = &mut self.guard {
            cuda::check_guard(guard.begin_step(attempt.next_step))?;
        }
        let mut next = self.state.clone();
        let accumulated = self.accumulate(authority, staged, observe, attempt, &mut next, start)?;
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
        self.poll(observe(), start, attempt)?;
        work.optimizer_steps = 1;
        next.step = attempt.next_step;
        next.work.add(work);
        attempt.work = work;
        next.cost = self.charged_cost().total(attempt.cost);
        let checkpoint = Checkpoint::capture(self, &model, &optimizer, &next)
            .map_err(|_| Error::Stop(StopReason::Checkpoint))?;
        self.poll(observe(), start, attempt)?;
        next.cost = self.charged_cost().total(attempt.cost);
        let mut checkpoint = checkpoint;
        checkpoint.header.state.cost = next.cost;
        checkpoint.save(path, || self.poll(observe(), start, attempt)).map_err(
            |error| match error {
                Error::Stop(_) => error,
                _ => Error::Stop(StopReason::Checkpoint),
            },
        )?;
        self.uncommitted_cost = Cost::default();
        self.model = model;
        self.optimizer = optimizer;
        self.state = next;
        Ok(())
    }

    fn accumulate(
        &self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        observe: &mut impl FnMut() -> Observation,
        attempt: &mut AttemptRecord,
        next: &mut State,
        start: Instant,
    ) -> Result<Accumulated> {
        let mut result = Accumulated::default();
        for _ in 0..self.plan.run().accumulation {
            let tokens = self.sample(authority, staged, next)?;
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
            if self.charged_cost().work_macs.saturating_add(forecast.macs())
                > self.plan.run().budget(self.arm).work_macs
            {
                return Err(Error::Stop(StopReason::Work));
            }
            attempt.work = forecast;
            attempt.cost.work_macs = forecast.macs();
            result.add(&self.model, &batch)?;
            self.poll(observe(), start, attempt)?;
        }
        Ok(result)
    }

    fn sample(
        &self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        state: &mut State,
    ) -> Result<Vec<Vec<usize>>> {
        let indices: Vec<_> = self.plan.training_shards().collect();
        let start = state.rng.draw().wrapping_add(state.cursor) % indices.len() as u64;
        let mut lanes = Vec::new();
        for offset in 0..self.capacity[0].min(indices.len()) {
            let index = indices[(start as usize + offset) % indices.len()];
            let ids = self.plan.sample(authority, Purpose::Train, staged, index, |bytes| {
                if bytes.len() / 4 > self.capacity[1] {
                    return Err(Error::Stop(StopReason::Resource));
                }
                Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| u32::from_le_bytes(*bytes) as usize)
                    .collect())
            })??;
            lanes.push(ids);
        }
        state.cursor = state
            .cursor
            .checked_add(lanes.len() as u64)
            .ok_or(Error::Invalid("data cursor overflow"))?;
        Ok(lanes)
    }

    fn charged_cost(&self) -> Cost {
        self.state.cost.total(self.uncommitted_cost)
    }

    fn poll(
        &self,
        observation: Observation,
        start: Instant,
        attempt: &mut AttemptRecord,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(expiry) = self.fit_expires_unix
            && std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(true, |now| now.as_secs() >= expiry)
        {
            return Err(Error::Stop(StopReason::Resource));
        }
        let ceiling = self.plan.run().budget(self.arm);
        let elapsed = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        attempt.cost.wall_ms = if self.plan.run().stage == Stage::Synthetic {
            observation.cost.wall_ms
        } else {
            observation.cost.wall_ms.max(elapsed)
        };
        attempt.cost.allocation_ms = attempt.cost.allocation_ms.max(observation.cost.allocation_ms);
        attempt.cost.spend_microusd =
            attempt.cost.spend_microusd.max(observation.cost.spend_microusd);
        attempt.cost.work_macs = attempt.cost.work_macs.max(observation.cost.work_macs);
        let projected = self.charged_cost().total(attempt.cost);
        let reason = if projected.wall_ms > ceiling.wall_ms || elapsed > ceiling.wall_ms {
            Some(StopReason::Wall)
        } else if projected.work_macs > ceiling.work_macs {
            Some(StopReason::Work)
        } else if projected.spend_microusd > ceiling.spend_microusd
            || observation.device_bytes > ceiling.device_bytes
            || observation.host_bytes > ceiling.host_bytes
            || observation.ssd_bytes > ceiling.ssd_bytes
        {
            Some(StopReason::Resource)
        } else {
            observation.stop
        };
        reason.map_or(Ok(()), |reason| Err(Error::Stop(reason)))
    }
}

fn cpu_capacity(plan: &Plan) -> [usize; 2] {
    let len = plan.training_shards().count();
    [
        len.min(2),
        plan.training_shards()
            .map(|index| {
                let range = plan.input().token_shards[index].range;
                (range.end - range.start) / 4
            })
            .max()
            .unwrap_or(0),
    ]
}

fn check_capacity(plan: &Plan, arm: ArmId, [batch, tokens]: [usize; 2]) -> Result<MemoryLedger> {
    let ledger = MemoryLedger::calculate(plan.run().arm(arm), batch, tokens)?
        .with_input(plan.input_residency()?)?;
    if !ledger.fits(plan.run().budget(arm)) {
        return Err(Error::Stop(StopReason::Resource));
    }
    Ok(ledger)
}
