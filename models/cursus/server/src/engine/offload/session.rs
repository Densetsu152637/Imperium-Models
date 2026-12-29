//! Fixed-loop chat state. Draft prefixes remain owner-local until the request completes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use burn::tensor::Device;
use cursus_model::looped::LoopError;
use cursus_model::looped::offload::{OffloadError, OffloadLm, OffloadSnapshot, OffloadState};

use super::{
    CacheScope, DeviceGuard, EngineError, GenStats, Observe, Phase, Step, lifecycle_fault,
};
use crate::engine::{DecodePath, Emit, Finish, Run};

struct Prefix {
    ids: Vec<u32>,
    rows: OffloadSnapshot,
    logits: Vec<f32>,
}

impl Prefix {
    fn capture(
        model: &OffloadLm,
        state: &OffloadState,
        ids: &[u32],
        logits: &[f32],
    ) -> Result<Self, OffloadError> {
        if state.position() != ids.len() {
            return Err(LoopError::ForeignState.into());
        }
        let rows = model.snapshot(state)?;
        Ok(Self { ids: ids.to_vec(), rows, logits: logits.to_vec() })
    }
}

struct Lineage {
    state: OffloadState,
    kept: [Option<Prefix>; 2],
    pending: [Option<Prefix>; 2],
}

impl Lineage {
    fn new(state: OffloadState) -> Self {
        Self { state, kept: [None, None], pending: [None, None] }
    }

    fn prefix(&self, prompt: &[u32]) -> Option<usize> {
        self.kept
            .iter()
            .enumerate()
            .filter_map(|(index, prefix)| {
                prefix
                    .as_ref()
                    .filter(|p| {
                        prompt.starts_with(&p.ids)
                            || (p.ids.len() == prompt.len() && lifecycle_fault("prefix-identity"))
                    })
                    .map(|p| (index, p.ids.len()))
            })
            .max_by_key(|&(_, len)| len)
            .map(|(index, _)| index)
    }
}

struct ActualDrop(Arc<dyn Observe>);

impl Drop for ActualDrop {
    fn drop(&mut self) {
        self.0.runtime_dropped();
    }
}

pub(super) struct Runtime {
    model: OffloadLm,
    device: Device,
    guard: DeviceGuard,
    capacity: usize,
    scope: CacheScope,
    last_attempt: u64,
    reusable: Option<Lineage>,
    active: Option<Lineage>,
    restored: bool,
    // This field drops only after the real model, guard and all lineages have dropped.
    _actual_drop: ActualDrop,
}

impl Runtime {
    pub fn new(
        model: OffloadLm,
        device: Device,
        guard: DeviceGuard,
        capacity: usize,
        scope: CacheScope,
        observe: Arc<dyn Observe>,
    ) -> Self {
        Self {
            model,
            device,
            guard,
            capacity,
            scope,
            last_attempt: 0,
            reusable: None,
            active: None,
            restored: false,
            _actual_drop: ActualDrop(observe),
        }
    }

    pub fn sync(&self) -> Result<(), EngineError> {
        self.guard.sync(&self.device)
    }

    pub fn check_pool(&mut self) -> Result<(), EngineError> {
        self.guard.check_pool(&self.device, || {
            self.reusable = None;
        })
    }

    fn begin(&mut self, prompt: &[u32]) -> Result<(usize, Option<Vec<f32>>), OffloadError> {
        self.last_attempt = self.last_attempt.checked_add(1).ok_or(LoopError::Bounds)?;
        let hit = self.reusable.as_ref().and_then(|lineage| lineage.prefix(prompt));
        self.restored = hit.is_some();
        if let Some(index) = hit {
            self.active = self.reusable.take();
            let active = self.active.as_mut().expect("a cache hit has a lineage");
            let prior = active.kept[index].as_ref().expect("the hit has a snapshot");
            self.model.restore(&mut active.state, &prior.rows)?;
            let whole = prompt.len() == prior.ids.len();
            Ok((prior.ids.len(), whole.then(|| prior.logits.clone())))
        } else {
            let state = self.model.new_state(self.last_attempt, self.capacity)?;
            self.active = Some(Lineage::new(state));
            Ok((0, None))
        }
    }

    pub fn chat(
        &mut self,
        prompt: &[u32],
        run: &mut Run<'_>,
        observer: &dyn Observe,
    ) -> Result<GenStats, OffloadError> {
        if run.cancel.load(Ordering::Acquire) {
            return Err(OffloadError::Cancelled);
        }
        let started = Instant::now();
        let (cached, mut row) = self.begin(prompt)?;
        let mut turn = Turn {
            model: &mut self.model,
            active: self.active.as_mut().expect("the request owns a lineage"),
            attempt: self.last_attempt,
            observer,
        };
        let mut history = Vec::with_capacity(self.capacity);
        history.extend_from_slice(prompt);
        for (offset, &token) in prompt[cached..].iter().enumerate() {
            let project = cached + offset + 1 == prompt.len();
            row = turn.step(token, project, Phase::Prefill, run)?;
        }
        let mut row = row.ok_or(OffloadError::Reply("the prompt has no projection row"))?;
        let reuse = self.scope.can_reuse();
        if reuse {
            turn.stage(0, &history, &row)?;
        }
        let prompt_s = started.elapsed().as_secs_f64();
        let decoded = Instant::now();
        let finish = turn.decode(&mut history, &mut row, self.capacity, run)?;
        if reuse && history.len() > prompt.len() {
            turn.stage(1, &history, &row)?;
        }
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            completion_tokens: run.emitted,
            finish,
            prompt_s,
            decode_s: decoded.elapsed().as_secs_f64(),
            decode_tokens: run.emitted.saturating_sub(1),
            cached_tokens: cached,
            capture_s: 0.0,
            path: DecodePath::Eager,
            queue_s: 0.0,
            mean_batch: 1.0,
            forked: false,
        })
    }

    pub fn publish(&mut self, observer: &dyn Observe) {
        let mut active = self.active.take().expect("completed chat has a lineage");
        if self.scope.can_reuse() {
            active.kept = std::mem::take(&mut active.pending);
            self.reusable = Some(active);
            observer.published(self.last_attempt);
        }
    }

    pub fn discard(&mut self) -> Result<(), OffloadError> {
        if let Some(mut active) = self.active.take()
            && self.restored
        {
            // Move the state back to a previously published row. This also bounds the
            // retained payload if the next attempt creates another lineage.
            active.pending = [None, None];
            let prior = active.kept.iter().rev().flatten().next().expect("restored a prefix");
            self.model.restore(&mut active.state, &prior.rows)?;
            self.reusable = Some(active);
        }
        Ok(())
    }
}

struct Turn<'a> {
    model: &'a mut OffloadLm,
    active: &'a mut Lineage,
    attempt: u64,
    observer: &'a dyn Observe,
}

impl Turn<'_> {
    fn step(
        &mut self,
        token: u32,
        project: bool,
        phase: Phase,
        run: &Run<'_>,
    ) -> Result<Option<Vec<f32>>, OffloadError> {
        if run.cancel.load(Ordering::Acquire) {
            return Err(OffloadError::Cancelled);
        }
        let state = &mut self.active.state;
        let step = Step {
            attempt: self.attempt,
            lineage: state.request(),
            position: state.position(),
            token,
            phase,
        };
        let project = project || (phase == Phase::Prefill && lifecycle_fault("extra-projection"));
        let uncancelled = AtomicBool::new(false);
        let result = self.observer.submitted(step, run.cancel).and_then(|()| {
            let cancel = if phase == Phase::Prefill && lifecycle_fault("cancelled-model-step") {
                &uncancelled
            } else {
                run.cancel
            };
            self.model.step(state, token as usize, project, cancel)
        });
        self.observer.completed(
            step,
            result.as_ref().ok().and_then(|row| row.as_deref()),
            self.model.stats(),
        );
        result
    }

    fn stage(&mut self, at: usize, ids: &[u32], logits: &[f32]) -> Result<(), OffloadError> {
        self.active.pending[at] =
            Some(Prefix::capture(self.model, &self.active.state, ids, logits)?);
        Ok(())
    }

    fn decode(
        &mut self,
        history: &mut Vec<u32>,
        row: &mut Vec<f32>,
        capacity: usize,
        run: &mut Run<'_>,
    ) -> Result<Finish, OffloadError> {
        loop {
            if run.cancel.load(Ordering::Acquire) {
                return Err(OffloadError::Cancelled);
            }
            if !row.iter().all(|logit| logit.is_finite()) {
                return Err(OffloadError::Reply("the projection row is nonfinite"));
            }
            self.observer.sampled(self.attempt, history.len() - 1, row);
            let token = run.choose(row, None);
            run.advance(token);
            match run.emit(token) {
                Emit::Stop => return Ok(Finish::Stop),
                Emit::Limit => return Ok(Finish::Length),
                Emit::Go if history.len() >= capacity => return Ok(Finish::Length),
                Emit::Go => {}
            }
            *row = self
                .step(token, true, Phase::Decode, run)?
                .ok_or(OffloadError::Reply("decode did not produce a projection row"))?;
            history.push(token);
        }
    }
}
