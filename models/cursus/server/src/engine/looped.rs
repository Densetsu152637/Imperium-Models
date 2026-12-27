//! The looped decoder on the engine's worker thread: one slot, one token per pass at a fixed
//! [`Schedule`]. One [`LoopState`] serves every request; a new request restores a snapshot of it,
//! the empty one when it extends no kept prompt.

use std::path::PathBuf;

use burn::module::Module;
use burn::tensor::{Device, FloatDType};
use cursus_model::looped::{
    LoopConfig, LoopError, LoopLm, LoopState, Schedule, SequenceLayout, StateSnapshot, WorkLedger,
};

use super::*;

/// What [`Engine::looped`] needs.
pub struct LoopedOptions {
    pub config: LoopConfig,
    pub schedule: Schedule,
    /// Context tokens: the one slot's whole context.
    pub ctx: usize,
    pub device: Device,
    pub device_name: String,
    pub dtype: FloatDType,
    /// A file written by [`LoopLm::save_checkpoint`], or `None` for random weights.
    pub weights: Option<PathBuf>,
    /// Seed for random weights.
    pub seed: u64,
    pub prefix_reuse: bool,
}

/// The work and tensor payloads of a streaming run that fills `ctx` tokens.
pub fn loop_ledger(
    config: &LoopConfig,
    schedule: Schedule,
    ctx: usize,
    dtype: FloatDType,
) -> Result<WorkLedger, LoopError> {
    config.work(&vec![schedule; ctx], SequenceLayout::Streaming, itemsize(dtype))
}

pub(crate) struct Looped {
    model: LoopLm,
    schedule: Schedule,
    state: LoopState,
    /// The state before any token.
    empty: StateSnapshot,
    /// The previous request's state after its prompt and at the end of its reply.
    pub(super) kept: Vec<Kept<StateSnapshot, Vec<f32>>>,
}

impl Engine {
    /// Serves a looped decoder, one request at a time in priority order.
    pub fn looped(
        options: LoopedOptions,
        vocab: Arc<Vocab>,
        guard: DeviceGuard,
    ) -> Result<Self, EngineError> {
        Self::spawn(1, vocab, move |vocab| Core::build_looped(options, vocab, guard))
    }
}

impl Core {
    fn build_looped(
        options: LoopedOptions,
        vocab: Arc<Vocab>,
        guard: DeviceGuard,
    ) -> Result<Self, EngineError> {
        let LoopedOptions {
            config,
            schedule,
            ctx,
            device,
            device_name,
            dtype,
            weights,
            seed,
            prefix_reuse,
        } = options;
        if vocab.len() != config.vocab {
            return Err(EngineError::VocabMismatch { table: vocab.len(), model: config.vocab });
        }
        if ctx < 2 {
            return Err(EngineError::ContextTooSmall { ctx, min: 2 });
        }
        config.check_schedule(schedule)?;
        device.seed(seed);
        let model = match weights {
            Some(path) => LoopLm::load_checkpoint(&path, dtype, &device)?,
            None => LoopLm::new(config.clone(), &device)?.map(&mut Materialise),
        };
        if *model.config() != config {
            return Err(LoopError::WeightDescriptor.into());
        }
        let state = model.new_state(0, ctx)?;
        let empty = state.snapshot();
        let info = ModelInfo {
            arch: "looped",
            params: config.weights()?.unique,
            ctx,
            cache_bytes: usize::try_from(
                loop_ledger(&config, schedule, ctx, dtype)?.retained_kv_bytes,
            )
            .map_err(|_| LoopError::Bounds)?,
            dtype: format!("{dtype:?}").to_lowercase(),
            device: device_name,
            vocab_size: config.vocab,
            unit: 1,
        };
        let looped = Looped { model, schedule, state, empty, kept: Vec::new() };
        let core = Self {
            info,
            vocab,
            device,
            chunk: 1,
            capacity: ctx,
            prefix_reuse,
            speculate: false,
            state: Mutex::new(State::Looped(Box::new(looped))),
            hybrid: None,
            guard,
        };
        core.check_pool(|| core.forget_kept())?;
        Ok(core)
    }

    pub(super) fn generate_looped(
        &self,
        looped: &mut Looped,
        prompt: &[u32],
        run: &mut Run<'_>,
    ) -> Result<GenStats, EngineError> {
        let Looped { model, schedule, state, empty, kept } = looped;
        let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        self.sync()?;
        let started = Instant::now();
        // Taken, not borrowed: the rows this request does not restore are freed now.
        let previous = std::mem::take(kept);
        let (mut row, cached) = match self.pick_kept(&ids, &previous) {
            Some((i, whole)) => {
                state.restore(&previous[i].snapshot)?;
                (previous[i].out.clone().filter(|_| whole), previous[i].tokens.len())
            }
            None => {
                state.restore(empty)?;
                (None, 0)
            }
        };
        drop(previous);
        let mut logits = None;
        for &token in &ids[cached..] {
            if run.cancel.load(Ordering::Relaxed) {
                return Ok(aborted(prompt.len()));
            }
            logits = Some(model.step(state, token as usize, *schedule)?.logits);
        }
        if let Some(logits) = logits {
            row = Some(read_logits(&logits));
        }
        let mut row = row.ok_or(EngineError::EmptyPrompt)?;
        if self.prefix_reuse {
            let snapshot = state.snapshot();
            kept.push(Kept { tokens: ids.clone(), snapshot, out: Some(row.clone()) });
        }
        self.sync()?;
        let prompt_s = started.elapsed().as_secs_f64();
        let decode_started = Instant::now();
        // The tokens in the cache: the prompt, then every token fed back.
        let mut history = ids;
        let finish = loop {
            if run.cancel.load(Ordering::Relaxed) {
                break Finish::Stop;
            }
            let token = run.choose(&row, None);
            run.advance(token);
            match run.emit(token) {
                Emit::Stop => break Finish::Stop,
                Emit::Limit => break Finish::Length,
                Emit::Go => {}
            }
            if history.len() >= self.capacity {
                break Finish::Length;
            }
            row = read_logits(&model.step(state, token as usize, *schedule)?.logits);
            history.push(token as i32);
        };
        let decode_s = decode_started.elapsed().as_secs_f64();
        if self.prefix_reuse && history.len() > prompt.len() {
            kept.push(Kept { tokens: history, snapshot: state.snapshot(), out: Some(row) });
        }
        Ok(GenStats {
            prompt_tokens: prompt.len(),
            completion_tokens: run.emitted,
            finish,
            prompt_s,
            decode_s,
            decode_tokens: run.emitted.saturating_sub(1),
            cached_tokens: cached,
            capture_s: 0.0,
            path: DecodePath::Eager,
            queue_s: 0.0,
            mean_batch: 1.0,
            forked: false,
        })
    }
}
