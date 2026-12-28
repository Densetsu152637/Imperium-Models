use std::path::Path;
use std::time::Instant;

use burn::tensor::Device;
use cursus_guard::loss::catch_device_loss;
use cursus_model::looped::LoopLm;

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose, StagedShards},
    checkpoint::{Checkpoint, Durability, LockedJournal},
    device::{AdmittedFit, Backend, FitCheck, FitRequest, authorize_device, recheck},
    ledger::{Cost, MemoryLedger},
    manifest::{ArmId, Stage},
    state::{AttemptRecord, SampleUse},
    step::Optimizer,
};

pub use crate::state::{Observation, State, StopReason};

#[cfg(feature = "cuda")]
mod cuda;
mod transaction;

/// A live baseline session. Optimizer steps publish through a single checkpoint transaction.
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
    frame: Option<String>,
    durability: Durability,
    fit_expires_unix: u64,
    pub(crate) evaluation_cost: Cost,
    #[cfg(feature = "cuda")]
    guard: Option<cursus_guard::training::Guard>,
}

impl Trainer {
    /// Starts the explicit CPU backend after an independent fit approval and persisted ledger.
    pub fn start_cpu(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        fit: &dyn FitCheck,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        Self::open_cpu(plan, authority, arm, None, fit, write_ledger)
    }

    /// Reopens a durable CPU checkpoint after independent launch and current source admission.
    pub fn resume_cpu(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        path: &Path,
        fit: &dyn FitCheck,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        Self::open_cpu(plan, authority, arm, Some(path), fit, write_ledger)
    }

    fn open_cpu(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        path: Option<&Path>,
        fit: &dyn FitCheck,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        let [batch, tokens] = cpu_capacity(plan);
        let request = FitRequest {
            invocation: "cpu-baseline",
            device_index: 0,
            batch,
            tokens,
            resume: path.is_some(),
            purpose: Purpose::Train,
            extra_host_bytes: 0,
        };
        let fit = authorize_device(
            plan,
            authority,
            arm,
            Backend::Cpu,
            &request,
            Some(fit),
            write_ledger,
        )?;
        let capacity = [batch, tokens];
        let checkpoint = Self::load_resume(plan, authority, arm, capacity, path, fit.expires)?;
        recheck(plan, authority, Purpose::Train, fit.expires)?;
        Self::make(plan, authority, arm, capacity, fit, Device::flex().autodiff(), checkpoint)
    }

    fn load_resume(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        capacity: [usize; 2],
        path: Option<&Path>,
        expires: u64,
    ) -> Result<Option<(Checkpoint, String)>> {
        let Some(path) = path else {
            return Ok(None);
        };
        recheck(plan, authority, Purpose::Train, expires)?;
        let checkpoint = Checkpoint::read_bound(path, Some((plan, arm, capacity)))?;
        recheck(plan, authority, Purpose::Train, expires)?;
        LockedJournal::open(path, plan, arm, capacity, Some(&checkpoint.1))?;
        Ok(Some(checkpoint))
    }

    fn make(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        capacity: [usize; 2],
        fit: AdmittedFit,
        device: Device,
        checkpoint: Option<(Checkpoint, String)>,
    ) -> Result<Self> {
        static INITIALIZE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let run = plan.run();
        let lock =
            INITIALIZE.lock().map_err(|_| Error::Invalid("model initialization is poisoned"))?;
        recheck(plan, authority, Purpose::Train, fit.expires)?;
        device.seed(run.seeds.weights);
        let model = LoopLm::new(run.arm(arm).model.clone(), &device)?;
        crate::parameters::weights(&model)?;
        drop(lock);
        let (model, optimizer, state, frame) = match checkpoint {
            Some((checkpoint, digest)) => {
                recheck(plan, authority, Purpose::Train, fit.expires)?;
                let (model, optimizer, state) = checkpoint.restore(model, &device)?;
                (model, optimizer, state, Some(digest))
            }
            None => (model, Optimizer::new(), State::new(run.seeds.data), None),
        };
        Ok(Self {
            plan: plan.clone(),
            arm,
            model,
            optimizer,
            state,
            device,
            capacity,
            ledger: fit.memory,
            attempts: Vec::new(),
            stopped: false,
            frame,
            durability: Durability::Synced,
            fit_expires_unix: fit.expires,
            evaluation_cost: Cost::default(),
            #[cfg(feature = "cuda")]
            guard: None,
        })
    }

    /// Read-only status of the last published optimizer boundary.
    pub fn state(&self) -> &State {
        &self.state
    }

    /// Analytical memory envelope written before allocating this session.
    pub fn memory_ledger(&self) -> &MemoryLedger {
        &self.ledger
    }

    /// Attempt records from this live session. Earlier attempts can be read from its journal.
    pub fn attempts(&self) -> &[AttemptRecord] {
        &self.attempts
    }

    /// Returns evaluation costs accrued since the last durable optimizer attempt. A caller that
    /// ends after evaluation must include this receipt in its independently metered run record.
    pub fn pending_evaluation_cost(&self) -> Cost {
        self.evaluation_cost
    }

    /// Durability of the last publication. A directory-sync failure terminates the session.
    pub fn durability(&self) -> Durability {
        self.durability
    }

    pub(crate) fn model(&self) -> &LoopLm {
        &self.model
    }

    pub(crate) fn live(&self, authority: &dyn AuthorityProvider, purpose: Purpose) -> Result<()> {
        if self.stopped {
            return Err(Error::Stop(StopReason::Cancelled));
        }
        recheck(&self.plan, authority, purpose, self.fit_expires_unix)
    }

    pub(crate) fn stop(&mut self) {
        self.stopped = true;
        #[cfg(feature = "cuda")]
        drop(self.guard.take());
    }

    /// Captures the committed model and optimizer while the session and approval remain live.
    pub fn checkpoint(&mut self, authority: &dyn AuthorityProvider) -> Result<Checkpoint> {
        if let Err(error) = self.live(authority, Purpose::Train) {
            self.stop();
            return Err(error);
        }
        let result = catch_device_loss(|| {
            Checkpoint::capture(
                &self.plan,
                self.arm,
                self.capacity,
                &self.model,
                &self.optimizer,
                &self.state,
            )
        });
        match result {
            Ok(result) => result,
            Err(_) => {
                self.stop();
                Err(Error::Stop(StopReason::DeviceLost))
            }
        }
    }

    /// Exports trained weights in the tagged cursus-loop-v1 file format.
    pub fn export_weights(&mut self, authority: &dyn AuthorityProvider, path: &Path) -> Result<()> {
        if let Err(error) = self.live(authority, Purpose::Train) {
            self.stop();
            return Err(error);
        }
        let result = catch_device_loss(|| self.model.save_checkpoint(path));
        match result {
            Ok(result) => Ok(result?),
            Err(_) => {
                self.stop();
                Err(Error::Stop(StopReason::DeviceLost))
            }
        }
    }

    /// Runs a single optimizer attempt. Only an atomic publication changes the live state.
    pub fn step(
        &mut self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        path: &Path,
        mut observe: impl FnMut() -> Observation,
    ) -> Result<()> {
        if let Err(error) = self.live(authority, Purpose::Train) {
            self.stop();
            return Err(error);
        }
        if self.state.step >= self.plan.run().schedule.steps {
            return Err(Error::Stop(StopReason::ScheduleComplete));
        }
        let locked =
            LockedJournal::open(path, &self.plan, self.arm, self.capacity, self.frame.as_deref());
        let mut locked = match locked {
            Ok(locked) => locked,
            Err(error) => {
                self.stop();
                return Err(error);
            }
        };
        let start = Instant::now();
        let prior = self.state.cost.total(locked.journal.failed_cost()).total(self.evaluation_cost);
        let reservation = self.ledger.step_write_reservation()?;
        if prior.reserved_write_bytes.checked_add(reservation).is_none_or(|next| {
            next.max(prior.ssd_write_bytes) > self.plan.run().budget(self.arm).ssd_write_bytes
        }) {
            self.stop();
            return Err(Error::Stop(StopReason::Resource));
        }
        let mut attempt = match locked.journal.begin(path, self.state.step.saturating_add(1)) {
            Ok(attempt) => attempt,
            Err(error) => {
                self.stop();
                return Err(error);
            }
        };
        attempt.evaluation_cost = self.evaluation_cost;
        attempt.cost.reserved_write_bytes = reservation;
        let input = transaction::StepInput { authority, staged, prior, start };
        let result = catch_device_loss(|| {
            self.step_inner(&input, path, &mut observe, &mut attempt, &mut locked.journal)
        })
        .unwrap_or(Err(Error::Stop(StopReason::DeviceLost)));
        match result {
            Ok(commit) => {
                self.model = commit.model;
                self.optimizer = commit.optimizer;
                self.state = commit.state;
                self.frame = Some(commit.digest);
                self.durability = commit.durability;
                self.evaluation_cost = Cost::default();
                if commit.durability == Durability::DirectoryUnconfirmed {
                    self.stop();
                }
                self.attempts.push(attempt);
                Ok(())
            }
            Err(error) => {
                attempt.roll_back(stop_reason(&error));
                self.attempts.push(attempt.clone());
                self.stop();
                locked.journal.record_failure(path, attempt)?;
                self.evaluation_cost = Cost::default();
                Err(error)
            }
        }
    }

    fn sample(
        &self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        state: &mut State,
        attempt: &mut AttemptRecord,
    ) -> Result<Vec<Vec<usize>>> {
        let indices: Vec<_> = self.plan.training_shards().collect();
        if indices.is_empty() {
            return Err(Error::Stop(StopReason::Input));
        }
        let draw = state.rng.draw();
        let start = draw.wrapping_add(state.cursor) % indices.len() as u64;
        let mut lanes = Vec::new();
        for offset in 0..self.capacity[0].min(indices.len()) {
            self.live(authority, Purpose::Train)?;
            let index = indices[(start as usize + offset) % indices.len()];
            let ids: Vec<usize> =
                self.plan.sample(authority, Purpose::Train, staged, index, |bytes| {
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
            attempt.samples.push(SampleUse { index, draw, tokens: ids.len() });
            lanes.push(ids);
        }
        state.cursor = state
            .cursor
            .checked_add(lanes.len() as u64)
            .ok_or(Error::Invalid("data cursor overflow"))?;
        Ok(lanes)
    }

    fn poll(
        &self,
        observation: Observation,
        start: Instant,
        prior: Cost,
        attempt: &mut AttemptRecord,
    ) -> Result<()> {
        let ceiling = self.plan.run().budget(self.arm);
        let elapsed = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        let reported_wall = if self.plan.run().stage == Stage::Synthetic {
            observation.cost.wall_ms
        } else {
            observation.cost.wall_ms.max(elapsed)
        };
        attempt.cost.wall_ms = attempt.cost.wall_ms.max(reported_wall);
        attempt.cost.allocation_ms = attempt.cost.allocation_ms.max(observation.cost.allocation_ms);
        attempt.cost.spend_microusd =
            attempt.cost.spend_microusd.max(observation.cost.spend_microusd);
        attempt.cost.work_macs =
            attempt.cost.work_macs.max(observation.cost.work_macs).max(attempt.work.macs());
        attempt.cost.ssd_write_bytes =
            attempt.cost.ssd_write_bytes.max(observation.cost.ssd_write_bytes);
        let projected = prior.total(attempt.cost);
        let reason = if projected.wall_ms > ceiling.wall_ms || elapsed > ceiling.wall_ms {
            Some(StopReason::Wall)
        } else if projected.work_macs > ceiling.work_macs {
            Some(StopReason::Work)
        } else if projected.ssd_write_bytes.max(projected.reserved_write_bytes)
            > ceiling.ssd_write_bytes
            || projected.spend_microusd > ceiling.spend_microusd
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

fn stop_reason(error: &Error) -> StopReason {
    match error {
        Error::Stop(reason) => *reason,
        Error::Admission(_) => StopReason::Admission,
        Error::Io(_) | Error::Journal(_) => StopReason::Checkpoint,
        _ => StopReason::Input,
    }
}

fn cpu_capacity(plan: &Plan) -> [usize; 2] {
    let train = plan.training_shards().count();
    let tokens = plan
        .training_shards()
        .map(|index| {
            let range = plan.input().token_shards[index].range;
            (range.end - range.start) / 4
        })
        .max()
        .unwrap_or(0);
    [train.min(2), tokens.max(plan.run().max_eval_positions)]
}
