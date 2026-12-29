use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};

use burn::tensor::Device;
use cursus_model::looped::LoopLm;

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose, SampleSource, StagedShards},
    arms::runtime::ArmRuntime,
    checkpoint::{Checkpoint, DraftCheckpoint, Durability, ExpectedFrame, LockedJournal},
    device::{
        AdmittedFit, Backend, DeviceAdmission, FitBoundary, FitCheck, FitRequest, FitRoute,
        FitSession, authorize_device, check_session,
    },
    ledger::MemoryLedger,
    manifest::{ArmId, Partition},
    operation::{Pending, guarded},
    state::{AttemptRecord, Operation, SampleUse},
    step::Optimizer,
};

pub use crate::state::{Observation, ObservationPhase, Observe, State, StopReason};

#[cfg(any(test, feature = "cuda"))]
pub(crate) mod accelerator;
#[cfg(feature = "cuda")]
mod cuda;
mod draft;
#[cfg(test)]
pub(crate) mod effects;
mod selected;
mod transaction;
#[cfg(test)]
pub(crate) use transaction::TestFault;

/// An operation's independently approved checkpoint directory and cumulative telemetry provider.
pub struct RunIo<'a> {
    /// Run-specific frame path in an existing, authorized directory. Journal and lock travel with it.
    pub checkpoint: &'a Path,
    /// Repeated operation-local polls and an explicit final receipt.
    pub observe: &'a mut Observe<'a>,
}

/// A live training session bound to one storage location. Publishing an optimizer frame replaces
/// the live weights. A wall stop during settlement leaves the published weights in place.
pub struct Trainer {
    pub(crate) plan: Plan,
    pub(crate) arm: ArmId,
    runtime: Option<Runtime>,
    state: State,
    pub(crate) capacity: [usize; 2],
    ledger: MemoryLedger,
    attempts: Vec<AttemptRecord>,
    draft_attempts: std::collections::BTreeMap<u64, crate::arms::DraftTrainingWork>,
    frame: Option<String>,
    path: PathBuf,
    durability: Durability,
    fit_expires_unix: u64,
    fit_session: Option<FitSession>,
    stage_leases: [Weak<()>; 2],
    #[cfg(test)]
    pub(crate) fault: Option<TestFault>,
    #[cfg(test)]
    pub(crate) test_clock: Option<std::rc::Rc<std::cell::Cell<u64>>>,
    #[cfg(feature = "cuda")]
    guard: Option<cursus_guard::training::Guard>,
}

struct Runtime {
    model: LoopLm,
    optimizer: Optimizer,
    selected: Option<ArmRuntime>,
    device: Device,
}

impl Trainer {
    /// Starts the explicit CPU backend after independent fit approval and durable startup intent.
    pub fn start_cpu(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        fit: &dyn FitCheck,
        io: RunIo<'_>,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        Self::open_cpu(plan, authority, arm, false, fit, io, write_ledger)
    }

    /// Reopens the exact committed CPU boundary after fresh launch and input authorization.
    pub fn resume_cpu(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        fit: &dyn FitCheck,
        io: RunIo<'_>,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        Self::open_cpu(plan, authority, arm, true, fit, io, write_ledger)
    }

    fn open_cpu(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        resume: bool,
        fit: &dyn FitCheck,
        io: RunIo<'_>,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        let [batch, tokens] = cpu_capacity(plan);
        let request = FitRequest {
            invocation: if plan.selected.is_some() { "cpu-selected" } else { "cpu-baseline" },
            device_index: 0,
            batch,
            tokens,
            resume,
            purpose: Purpose::Train,
            extra_host_bytes: 0,
        };
        let fit = authorize_device(
            DeviceAdmission {
                plan,
                authority,
                arm,
                backend: Backend::Cpu,
                request: &request,
                fit: Some(fit),
                route: FitRoute::Train,
                trial_step: None,
                checkpoint: Some(io.checkpoint),
            },
            write_ledger,
        )?;
        let launch = Launch { plan, authority, arm, capacity: [batch, tokens], resume, fit };
        Self::open(launch, io, || Ok(Device::flex().autodiff()))
    }

    fn open(
        mut launch: Launch<'_>,
        io: RunIo<'_>,
        make_device: impl FnOnce() -> Result<Device>,
    ) -> Result<Self> {
        match Self::open_admitted(&launch, io, make_device) {
            Ok(mut trainer) => {
                trainer.fit_session = launch.fit.session.take();
                Ok(trainer)
            }
            Err(error) => {
                if let Some(session) = &launch.fit.session {
                    session.failed(&error);
                }
                Err(error)
            }
        }
    }

    fn open_admitted(
        launch: &Launch<'_>,
        io: RunIo<'_>,
        make_device: impl FnOnce() -> Result<Device>,
    ) -> Result<Self> {
        let Launch { plan, authority, arm, capacity, resume, ref fit, .. } = *launch;
        let path =
            fit.storage.clone().ok_or(Error::Admission("approved checkpoint path is absent"))?;
        let expected = if resume { ExpectedFrame::Any } else { ExpectedFrame::Exact(None) };
        fit.check(plan, authority, Purpose::Train)?;
        let session = fit.session.as_ref();
        let locked = LockedJournal::open_profile(
            &path,
            plan,
            arm,
            capacity,
            expected,
            session.and_then(FitSession::cpu_lineage),
        )?;
        fit.check(plan, authority, Purpose::Train)?;
        let starting = if resume { Operation::Resume } else { Operation::Start };
        if let Some(session) = session {
            session.approve_operation(&locked, plan, authority, starting)?;
        }
        let frame = locked.frame.as_ref().map(|frame| frame.digest.clone());
        if resume && frame.is_none() {
            return Err(Error::Admission("no committed frame is available to resume"));
        }
        let mut operation = Pending::begin(
            locked,
            &path,
            operation_budget(plan, arm, session),
            plan.run().stage,
            starting,
            0,
            0,
        )?
        .with_fit(session);
        let result = guarded(|| {
            operation.poll(io.observe)?;
            fit.check(plan, authority, Purpose::Train)?;
            let checkpoint = if resume {
                if session.and_then(FitSession::cpu_lineage).is_some() {
                    fit.check_at(plan, authority, Purpose::Train, FitBoundary::Allocation)?;
                }
                let (checkpoint, actual) =
                    Checkpoint::read_bound(&path, Some((plan, arm, capacity)))?;
                let changed_frame = Some(&actual) != frame.as_ref();
                #[cfg(test)]
                let changed_frame = crate::cpu_fit_control::reject(
                    changed_frame,
                    crate::cpu_fit_control::Fault::Reread,
                );
                if changed_frame {
                    return Err(Error::Admission("resume frame changed during its locked read"));
                }
                Some(checkpoint)
            } else {
                None
            };
            let trainer = Self::make(launch, path.clone(), frame, checkpoint, make_device)?;
            operation.measure_terminal(io.observe)?;
            operation.publish(
                || fit.check_at(plan, authority, Purpose::Train, FitBoundary::Publication),
                || Ok(()),
            )?;
            Ok(trainer)
        });
        if let Err(error) = &result
            && let Some(session) = &fit.session
        {
            session.failed(error);
        }
        operation.complete_fit(&path, io.observe, result, None, session)
    }

    fn make(
        launch: &Launch<'_>,
        path: PathBuf,
        frame: Option<String>,
        checkpoint: Option<DraftCheckpoint>,
        make_device: impl FnOnce() -> Result<Device>,
    ) -> Result<Self> {
        let Launch { plan, authority, arm, capacity, ref fit, .. } = *launch;
        let run = plan.run();
        let (model, device) = crate::parameters::seeded_model_on_device(
            &run.arm(arm).model,
            run.seeds.weights,
            || {
                fit.check(plan, authority, Purpose::Train)?;
                fit.check_at(plan, authority, Purpose::Train, FitBoundary::Allocation)?;
                #[cfg(test)]
                if let Some(session) = &fit.session {
                    session.allocate()?;
                }
                let device = make_device()?;
                fit.check(plan, authority, Purpose::Train)?;
                Ok(device)
            },
        )?;
        let (model, optimizer, selected, state) = match checkpoint {
            Some(checkpoint) => {
                if plan.selected.is_some()
                    || fit.session.as_ref().and_then(FitSession::cpu_lineage).is_some()
                {
                    fit.check_at(plan, authority, Purpose::Train, FitBoundary::Allocation)?;
                } else {
                    fit.check(plan, authority, Purpose::Train)?;
                }
                checkpoint.restore(model, &device, plan.selected.as_deref(), || {
                    fit.check_at(plan, authority, Purpose::Train, FitBoundary::Allocation)
                })?
            }
            None => {
                let selected = if let Some(selected) = &plan.selected {
                    fit.check_at(plan, authority, Purpose::Train, FitBoundary::Allocation)?;
                    Some(ArmRuntime::initialize(selected, model.config(), &device, || {
                        fit.check_at(plan, authority, Purpose::Train, FitBoundary::Allocation)
                    })?)
                } else {
                    None
                };
                (model, Optimizer::new(), selected, State::new(run.seeds.data))
            }
        };
        #[cfg(test)]
        accelerator::require_flex(&device, accelerator::Call::Sync)?;
        device.sync().map_err(|_| Error::Stop(StopReason::DeviceLost))?;
        Ok(Self {
            plan: plan.clone(),
            arm,
            runtime: Some(Runtime { model, device, optimizer, selected }),
            state,
            capacity,
            ledger: fit.memory.clone(),
            attempts: Vec::new(),
            draft_attempts: std::collections::BTreeMap::new(),
            frame,
            path,
            durability: Durability::Synced,
            fit_expires_unix: fit.expiry(),
            fit_session: None,
            stage_leases: [Weak::new(), Weak::new()],
            #[cfg(test)]
            fault: None,
            #[cfg(test)]
            test_clock: None,
            #[cfg(feature = "cuda")]
            guard: None,
        })
    }

    /// Read-only state at the last committed optimizer boundary.
    pub fn state(&self) -> &State {
        &self.state
    }

    /// Analytical memory envelope written before allocating this session.
    pub fn memory_ledger(&self) -> &MemoryLedger {
        &self.ledger
    }

    /// Resolved or stopped optimizer attempts in this live session. The journal also holds all
    /// other operation kinds and prior sessions.
    pub fn attempts(&self) -> &[AttemptRecord] {
        &self.attempts
    }

    /// Draft work for an attempt observed by this session, including failed attempts.
    pub fn draft_training(&self, sequence: u64) -> Option<&crate::arms::DraftTrainingWork> {
        self.draft_attempts.get(&sequence)
    }

    /// Durability of the last publication. A directory-sync failure terminates the session.
    pub fn durability(&self) -> Durability {
        self.durability
    }

    pub(crate) fn model(&self) -> Result<&LoopLm> {
        Ok(&self.runtime()?.model)
    }

    fn runtime(&self) -> Result<&Runtime> {
        self.runtime.as_ref().ok_or(Error::Stop(StopReason::Cancelled))
    }

    pub(crate) fn live(&self, authority: &dyn AuthorityProvider, purpose: Purpose) -> Result<()> {
        self.runtime()?;
        check_session(
            &self.plan,
            authority,
            purpose,
            self.fit_expires_unix,
            self.fit_session.as_ref(),
        )
    }

    pub(crate) fn live_at(
        &self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        boundary: FitBoundary,
    ) -> Result<()> {
        self.runtime()?;
        if let Some(session) = &self.fit_session {
            session.check_boundary(&self.plan, authority, purpose, boundary)
        } else {
            self.live(authority, purpose)
        }
    }

    pub(crate) fn read_sample<T>(
        &self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        staged: &StagedShards,
        index: usize,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        let partition = match purpose.partition() {
            Partition::Train => 0,
            Partition::Development => 1,
        };
        let wrong_session = (self.plan.selected.is_some() || self.cpu_only_fit())
            && staged
                .session_lease()
                .is_none_or(|lease| !self.stage_leases[partition].ptr_eq(&Arc::downgrade(lease)));
        #[cfg(test)]
        let wrong_session = wrong_session
            && !(self.cpu_only_fit()
                && crate::cpu_fit_control::active(crate::cpu_fit_control::Fault::CrossSession));
        if wrong_session {
            return Err(Error::Admission(if self.cpu_only_fit() {
                "CPU FIT staging belongs to another session"
            } else {
                "selected staging belongs to another session"
            }));
        }
        self.plan.sample_metered(
            authority,
            purpose,
            SampleSource {
                staged,
                cpu_lease: self.cpu_only_fit().then_some(&self.stage_leases[partition]),
            },
            index,
            || self.live_at(authority, purpose, FitBoundary::Sample),
            |sample| {
                #[cfg(test)]
                effects::record(|effects| effects.sample += 1);
                read(sample)
            },
        )
    }

    fn cpu_only_fit(&self) -> bool {
        self.fit_session.as_ref().and_then(FitSession::cpu_lineage).is_some()
    }

    pub(crate) fn stop(&mut self, error: &Error) {
        #[cfg(all(feature = "cuda", not(test)))]
        drop(self.guard.take());
        #[cfg(not(test))]
        drop(self.runtime.take());
        #[cfg(test)]
        self.drop_runtime();
        if let Some(session) = &self.fit_session {
            session.failed(error);
        }
    }

    #[cfg(test)]
    fn drop_runtime(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(guard) = self.guard.take() {
            let _refused = accelerator::before_driver(accelerator::Call::Teardown);
            std::mem::forget(guard);
        }
        if let Some(runtime) = self.runtime.take()
            && accelerator::require_flex(&runtime.device, accelerator::Call::Teardown).is_err()
        {
            std::mem::forget(runtime);
        }
    }

    /// Streams and verifies immutable input after fit approval, charging reads even if refused later.
    pub fn stage<R: Read>(
        &mut self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        open: impl FnMut(&str, usize) -> std::io::Result<R>,
        observe: &mut Observe<'_>,
    ) -> Result<StagedShards> {
        self.live(authority, purpose).inspect_err(|error| self.stop(error))?;
        let index = match purpose.partition() {
            Partition::Train => 0,
            Partition::Development => 1,
        };
        if self.stage_leases[index].strong_count() != 0 {
            return Err(Error::Admission("a staged range set for this partition is still held"));
        }
        let mut staged = self.perform(
            authority,
            purpose,
            Operation::Stage,
            0,
            observe,
            |trainer, pending, observe| {
                trainer.plan.stage_metered(authority, purpose, open, |event| {
                    use crate::admission::StageEvent;
                    match event {
                        StageEvent::Boundary => {
                            pending.poll(observe)?;
                            trainer.live_at(authority, purpose, FitBoundary::Sample)?;
                        }
                        StageEvent::Read(bytes) => {
                            pending.record.cost.input_read_bytes =
                                pending.record.cost.input_read_bytes.saturating_add(bytes as u64);
                        }
                        StageEvent::Retained(bytes) => {
                            pending.record.cost.staged_bytes =
                                pending.record.cost.staged_bytes.saturating_add(bytes as u64);
                        }
                    }
                    Ok(())
                })
            },
        )?;
        let lease = Arc::new(());
        self.stage_leases[index] = Arc::downgrade(&lease);
        staged.retain_for_session(lease, self.cpu_only_fit());
        Ok(staged)
    }

    /// Captures a read-only model and optimizer snapshot through the session's metered operation.
    pub fn checkpoint(
        &mut self,
        authority: &dyn AuthorityProvider,
        observe: &mut Observe<'_>,
    ) -> Result<Checkpoint> {
        self.perform(authority, Purpose::Train, Operation::Capture, 0, observe, |trainer, _, _| {
            let runtime = trainer.runtime()?;
            Checkpoint::capture(
                &trainer.plan,
                trainer.arm,
                trainer.capacity,
                (&runtime.model, &runtime.optimizer, runtime.selected.as_ref()),
                &trainer.state,
            )
            .map(|frame| frame.target)
        })
    }

    /// Exports committed dense or selected weights through a metered no-clobber publication.
    pub fn export_weights(
        &mut self,
        authority: &dyn AuthorityProvider,
        path: &Path,
        observe: &mut Observe<'_>,
    ) -> Result<()> {
        self.live(authority, Purpose::Train).inspect_err(|error| self.stop(error))?;
        if self.state.step == 0 {
            return Err(Error::Admission("only committed trained weights may be exported"));
        }
        let target = storage_path(path)?;
        if target.symlink_metadata().is_ok() {
            return Err(Error::Admission("export destination already exists"));
        }
        let bound = self.ledger.save;
        self.perform(
            authority,
            Purpose::Train,
            Operation::Export,
            bound,
            observe,
            |trainer, pending, observe| {
                pending.before_write(bound.saturating_add(crate::accounting::JOURNAL_LIMIT))?;
                let staged = tempfile::Builder::new()
                    .suffix(".safetensors")
                    .tempfile_in(target.parent().ok_or(Error::Invalid("export parent"))?)?
                    .into_temp_path();
                let staged_path: &Path = staged.as_ref();
                let runtime = trainer.runtime()?;
                match (&trainer.plan.selected, &runtime.selected) {
                    (Some(selected), Some(_)) if selected.draft.is_some() => {
                        runtime.model.save_checkpoint(staged_path)?;
                    }
                    (Some(selected), Some(side)) => {
                        use std::io::Write as _;
                        let file = std::fs::OpenOptions::new().write(true).open(staged_path)?;
                        let mut writer = std::io::BufWriter::new(file);
                        side.export(
                            &mut writer,
                            &runtime.model,
                            selected,
                            trainer.state.step,
                            bound,
                        )?;
                        writer.flush()?;
                    }
                    (None, None) => runtime.model.save_checkpoint(staged_path)?,
                    _ => return Err(Error::Invalid("selected export runtime differs")),
                }
                let actual = std::fs::OpenOptions::new().write(true).open(staged_path)?;
                if actual.metadata()?.len() > bound {
                    return Err(Error::Invalid("export exceeded its reserved size"));
                }
                actual.sync_all()?;
                drop(actual);
                pending.measure_terminal(observe)?;
                pending.debit_tail(crate::accounting::JOURNAL_LIMIT)?;
                let durability = pending.publish(
                    || trainer.live_at(authority, Purpose::Train, FitBoundary::Publication),
                    || Ok(crate::checkpoint::publish_export(staged, &target)?),
                )?;
                if durability == Durability::DirectoryUnconfirmed {
                    return Err(Error::Stop(StopReason::Checkpoint));
                }
                Ok(())
            },
        )
    }

    pub(crate) fn perform<T>(
        &mut self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        kind: Operation,
        payload_bound: u64,
        observe: &mut Observe<'_>,
        work: impl FnOnce(&mut Self, &mut Pending, &mut Observe<'_>) -> Result<T>,
    ) -> Result<T> {
        let mut pending = self.begin(authority, purpose, kind, payload_bound, 0)?;
        let result = guarded(|| {
            pending.poll(observe)?;
            self.live(authority, purpose)?;
            let value = work(self, &mut pending, observe)?;
            if kind != Operation::Export {
                pending.measure_terminal(observe)?;
                pending.publish(
                    || self.live_at(authority, purpose, FitBoundary::Publication),
                    || Ok(()),
                )?;
            }
            Ok(value)
        });
        if let Err(error) = &result {
            self.stop(error);
        }
        let result =
            pending.complete_fit(&self.path, observe, result, None, self.fit_session.as_ref());
        if let Err(error) = &result {
            self.stop(error);
        }
        result
    }

    fn begin(
        &mut self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        kind: Operation,
        payload_bound: u64,
        max_samples: usize,
    ) -> Result<Pending> {
        let result = (|| {
            self.live(authority, purpose)?;
            let session = self.fit_session.as_ref();
            let locked = LockedJournal::open_profile(
                &self.path,
                &self.plan,
                self.arm,
                self.capacity,
                ExpectedFrame::Exact(self.frame.as_deref()),
                session.and_then(FitSession::cpu_lineage),
            )?;
            self.live(authority, purpose)?;
            if let Some(session) = session {
                session.approve_operation(&locked, &self.plan, authority, kind)?;
            }
            Pending::begin(
                locked,
                &self.path,
                operation_budget(&self.plan, self.arm, session),
                self.plan.run().stage,
                kind,
                payload_bound,
                max_samples,
            )
            .map(|pending| pending.with_fit(session))
        })();
        if let Err(error) = &result {
            self.stop(error);
        }
        #[cfg(test)]
        let result = result.map(|mut pending| {
            pending.test_clock = self.test_clock.clone();
            pending
        });
        result
    }

    fn sample(
        &self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        state: &mut State,
        attempt: &mut AttemptRecord,
    ) -> Result<Vec<(usize, Vec<usize>)>> {
        let indices: Vec<_> = self.plan.training_shards().collect();
        if indices.is_empty() {
            return Err(Error::Stop(StopReason::Input));
        }
        let (draw, start) = state.draw_training_batch(indices.len());
        let mut lanes = Vec::new();
        for offset in 0..self.capacity[0].min(indices.len()) {
            self.live(authority, Purpose::Train)?;
            let index = indices[(start + offset) % indices.len()];
            let ids: Vec<usize> =
                self.read_sample(authority, Purpose::Train, staged, index, |bytes| {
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
            lanes.push((index, ids));
        }
        state.cursor = state
            .cursor
            .checked_add(lanes.len() as u64)
            .ok_or(Error::Invalid("data cursor overflow"))?;
        Ok(lanes)
    }
}

#[cfg(test)]
impl Drop for Trainer {
    fn drop(&mut self) {
        self.drop_runtime();
    }
}

fn operation_budget(
    plan: &Plan,
    arm: ArmId,
    session: Option<&FitSession>,
) -> crate::manifest::Budget {
    session.and_then(FitSession::cpu_budget).unwrap_or_else(|| plan.run().budget(arm))
}

struct Launch<'a> {
    plan: &'a Plan,
    authority: &'a dyn AuthorityProvider,
    arm: ArmId,
    capacity: [usize; 2],
    resume: bool,
    fit: AdmittedFit,
}

pub(crate) fn storage_path(path: &Path) -> Result<PathBuf> {
    let name = path.file_name().ok_or(Error::Invalid("storage requires a file name"))?;
    let parent =
        path.parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    Ok(parent.canonicalize()?.join(name))
}

pub(crate) fn cpu_capacity(plan: &Plan) -> [usize; 2] {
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
