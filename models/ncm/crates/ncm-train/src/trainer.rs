//! The training loop, generic over the model kind.
//!
//! One optimiser step reads `micro_batch * accum` sequences at the data cursor, runs `accum`
//! forward and backward passes (each micro-batch's loss scaled by `1/accum`, gradients summed),
//! and applies one AdamW update at the schedule's learning rate for the current progress. The
//! logged `loss` is the mean over the step's micro-batches of the loss being optimised (each a
//! per-token mean over equal token counts, so the token-weighted mean over the step); a test
//! checks it against a direct computation.

use std::collections::BTreeMap;
use std::path::PathBuf;

use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, FloatDType, Tensor};
use ncm_model::hybrid::train::training_device;
use serde_json::{Value, json};

use crate::checkpoint::{HostCheckpoint, RunState};
use crate::config::RunConfig;
use crate::data::{Corpus, HeldOut};
use crate::error::{Error, IoContext, Result};
use crate::guard::Guard;
use crate::kind::TrainKind;
use crate::metrics::Metrics;
use crate::mode::{Batch, ModeCx, ModeRegistry, PhaseAction, TrainMode};
use crate::precision::{MasterAdamW, cast_module, grads_to_f32};
use crate::rng::Rng;
use crate::schedule::{Clock, Schedule};

/// How a run is started.
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// Continue from `out_dir/last`.
    pub resume: bool,
    /// Stop (and checkpoint) once this many training tokens are consumed, before the budget is
    /// spent; the schedule still follows the full budget. For interrupted-run tests.
    pub stop_after_tokens: Option<u64>,
}

/// What a run ended with.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub kind: String,
    pub steps: u64,
    pub tokens: u64,
    pub seconds: f64,
    /// The last step's training loss.
    pub final_train_loss: Option<f64>,
    /// The held-out loss (mean next-token cross-entropy, nats per token) of each evaluated slice
    /// at the end; empty when the run stopped early.
    pub eval: BTreeMap<String, f64>,
    pub best_eval: Option<f64>,
    /// Stopped by `stop_after_tokens` with budget left.
    pub stopped_early: bool,
}

/// The float device for the run's dtype: CUDA when built with it, else the CPU backend. The
/// dtype is fixed for the process by the first call.
pub fn base_device(dtype: FloatDType) -> Device {
    #[cfg(feature = "cuda")]
    let mut device = Device::cuda(0);
    #[cfg(not(feature = "cuda"))]
    let mut device = Device::flex();
    // A device's dtype is set once per process; a second run in the same process (tests, a
    // sweep driver) keeps it, so every run of a process uses one dtype.
    if let Err(e) = device.configure(dtype) {
        assert!(format!("{e:?}").contains("AlreadyInitialized"), "the dtype: {e:?}");
    }
    device
}

pub fn build_optim(cfg: &RunConfig) -> ModuleOptimizer {
    let adamw = AdamWConfig::new()
        .with_beta_1(cfg.optim.beta1)
        .with_beta_2(cfg.optim.beta2)
        .with_epsilon(cfg.optim.eps)
        .with_weight_decay(cfg.optim.weight_decay)
        .build();
    // Clipping lives in the optimiser (`precision::clip_by_norm`): Burn's own reads the norm with
    // an atomic whole-tensor sum, which is not reproducible.
    ModuleOptimizer::from(MasterAdamW(adamw, cfg.optim.grad_clip))
}

fn scalar(t: Tensor<1>) -> f64 {
    let v: f32 = t.cast(FloatDType::F32).into_scalar();
    v as f64
}

/// A step's tensors that stay alive until the loss is read.
struct StepLoss {
    sum: Option<Tensor<1>>,
}

impl StepLoss {
    fn add(&mut self, loss: &Tensor<1>) {
        let l = loss.clone().detach().cast(FloatDType::F32);
        self.sum = Some(match self.sum.take() {
            Some(s) => s + l,
            None => l,
        });
    }

    /// The step's mean loss, still on the device.
    fn mean(self, n: usize) -> Tensor<1> {
        self.sum.expect("a step has a micro-batch") / n as f32
    }
}

pub struct Trainer<K: TrainKind> {
    cfg: RunConfig,
    corpus: Corpus,
    heldout: HeldOut,
    device: Device,
    /// The weights the optimiser updates: the f32 master weights under mixed precision, else
    /// the model itself.
    weights: Option<K::Model>,
    /// The bf16 copy the forward and backward passes run on (mixed precision only).
    compute: Option<K::Model>,
    optim: ModuleOptimizer,
    mode: Option<Box<dyn TrainMode<K>>>,
    state: RunState,
    schedule: Schedule,
    rng: Rng,
    metrics: Metrics,
    last_loss: Option<f64>,
    /// The last step's loss, on the device until something needs the number.
    pending_loss: Option<Tensor<1>>,
    guard: Guard,
    /// When the open sync window began (the clock's seconds), and the steps queued in it.
    window_t0: f64,
    unsynced: u64,
}

impl<K: TrainKind> Trainer<K> {
    /// Builds the run: data, held-out windows, model, optimiser and mode, and loads `last` when
    /// resuming.
    pub fn new(cfg: &RunConfig, opts: &RunOptions) -> Result<Self> {
        cfg.validate()?;
        if cfg.kind != K::NAME {
            return Err(Error::Config(format!("config kind `{}` run as `{}`", cfg.kind, K::NAME)));
        }
        std::fs::create_dir_all(&cfg.out_dir).ctx(format!("creating {}", cfg.out_dir.display()))?;
        let corpus = Corpus::open(&cfg.data)?;
        let vocab = K::vocab_size(cfg)?;
        if corpus.vocab_size > vocab {
            return Err(Error::Config(format!(
                "the shards use a vocabulary of {} and the model embeds {vocab}",
                corpus.vocab_size
            )));
        }
        let heldout = HeldOut::build(&corpus, &cfg.data.heldout);
        let base = base_device(cfg.float_dtype()?);
        base.seed(cfg.seed);
        let device = training_device(&base, cfg.precision.checkpointing);
        let mixed = cfg.mixed_precision()?;
        let mut model = K::build(cfg, &device)?;
        if mixed {
            model = cast_module(model, FloatDType::F32);
        }
        let mut optim = build_optim(cfg);
        let mut registry = ModeRegistry::<K>::default();
        K::register_modes(&mut registry);
        let mut mode = registry.create(&cfg.mode.name, &cfg.mode.params)?;
        let mut state = RunState::fresh(
            K::NAME,
            &cfg.mode.name,
            cfg.seed,
            cfg.data.seq,
            cfg.sequences_per_step(),
            Rng::new(cfg.seed).state(),
        );
        let last = cfg.out_dir.join("last");
        if opts.resume {
            let ckpt = HostCheckpoint::read(&last)?;
            let saved = &ckpt.state;
            let same = saved.kind == state.kind
                && saved.mode == state.mode
                && saved.seed == state.seed
                && saved.seq == state.seq
                && saved.sequences_per_step == state.sequences_per_step;
            if !same {
                return Err(Error::Checkpoint(format!(
                    "{} was written by a different run (kind, mode, seed, seq or batch differ)",
                    last.display()
                )));
            }
            let (m, o, s) = ckpt.apply(model, optim)?;
            (model, optim, state) = (m, o, s);
            if let (Some(mode), Some(saved)) = (mode.as_mut(), state.mode_state.as_ref()) {
                mode.restore(saved)?;
            }
        } else {
            let snapshot = serde_json::to_string_pretty(cfg)?;
            std::fs::write(cfg.out_dir.join("config.json"), snapshot).ctx("writing config.json")?;
        }
        let mut schedule = Schedule::new(cfg.schedule);
        schedule.origin = state.schedule_origin;
        let rng = Rng::from_state(state.rng);
        let metrics = Metrics::open(&cfg.out_dir.join("metrics.jsonl"))?;
        Ok(Self {
            cfg: cfg.clone(),
            corpus,
            heldout,
            device,
            compute: mixed.then(|| cast_module(model.clone(), FloatDType::BF16)),
            weights: Some(model),
            optim,
            mode,
            state,
            schedule,
            rng,
            metrics,
            last_loss: None,
            pending_loss: None,
            guard: Guard::from_env(),
            window_t0: 0.0,
            unsynced: 0,
        })
    }

    /// Replaces the mode (for a mode built in code rather than by name).
    pub fn set_mode(&mut self, mode: Box<dyn TrainMode<K>>) {
        self.mode = Some(mode);
    }

    pub fn state(&self) -> &RunState {
        &self.state
    }

    pub fn heldout(&self) -> &HeldOut {
        &self.heldout
    }

    pub fn corpus(&self) -> &Corpus {
        &self.corpus
    }

    /// The model the forward pass runs: the bf16 copy under mixed precision.
    pub fn model(&self) -> &K::Model {
        self.compute.as_ref().or(self.weights.as_ref()).expect("the model is present")
    }

    /// Tensors in the optimiser's state (moments of every parameter that has had a step).
    pub fn optimiser_len(&self) -> usize {
        self.optim.to_record().len()
    }

    /// Every tensor of the optimiser's state, by record name (`"{param id}.{field}"`), as f32
    /// (for tests comparing a reloaded state with the saved one).
    pub fn optimiser_moments(&self) -> std::collections::BTreeMap<String, Vec<f32>> {
        use burn::store::burn_pack::Reader;
        let bytes = self.optim.to_record().into_bytes().expect("serialising the optimiser");
        Reader::from_bytes(bytes)
            .and_then(Reader::into_tensors)
            .expect("reading the optimiser record")
            .into_iter()
            .map(|t| {
                let (name, dtype, shape, _, bytes) = t.into_parts().expect("a record tensor");
                let data = burn::tensor::TensorData::from_bytes(bytes, shape, dtype);
                (name, data.convert::<f32>().try_to_vec::<f32>().expect("f32 values"))
            })
            .collect()
    }

    /// The weights the optimiser updates and checkpoints save.
    pub fn weights(&self) -> &K::Model {
        self.weights.as_ref().expect("the weights are present between steps")
    }

    /// Runs to the budget (or `stop_after_tokens`), checkpointing as configured.
    pub fn run(&mut self, opts: &RunOptions, clock: &dyn Clock) -> Result<Summary> {
        let cfg = self.cfg.clone();
        let resumed = opts.resume;
        self.metrics.write(
            "start",
            json!({
                "kind": K::NAME, "mode": cfg.mode.name, "resumed": resumed, "seed": cfg.seed,
                "step": self.state.step, "tokens": self.state.tokens,
                "seconds": self.state.seconds,
                "params": self.model().num_params(),
                "master_weights": cfg.mixed_precision()?,
                "train_mix": self.corpus.train_mix(),
                "heldout": self.heldout.slices.iter()
                    .map(|s| json!({"name": s.name, "windows": s.len()})).collect::<Vec<_>>(),
            }),
        )?;
        let mut stopped_early = false;
        loop {
            if cfg.budget.exhausted(self.state.tokens, self.state.seconds) {
                break;
            }
            if opts.stop_after_tokens.is_some_and(|stop| self.state.tokens >= stop) {
                stopped_early = true;
                break;
            }
            self.step_inner(clock, false, None)?;
            let step = self.state.step;
            let evaluate = cfg.log.eval_every > 0 && step.is_multiple_of(cfg.log.eval_every);
            let checkpoint = cfg.log.ckpt_every > 0 && step.is_multiple_of(cfg.log.ckpt_every);
            if evaluate || checkpoint {
                self.flush(clock)?;
            }
            if evaluate {
                self.evaluate_and_track()?;
            }
            if checkpoint {
                self.save("last")?;
            }
            if evaluate || checkpoint {
                self.window_t0 = clock.now();
            }
        }
        self.flush(clock)?;
        let mut eval = BTreeMap::new();
        if !stopped_early {
            eval = self.evaluate_and_track()?;
        }
        self.save("last")?;
        let summary = Summary {
            kind: K::NAME.into(),
            steps: self.state.step,
            tokens: self.state.tokens,
            seconds: self.state.seconds,
            final_train_loss: self.last_loss,
            eval,
            best_eval: self.state.best_eval,
            stopped_early,
        };
        self.metrics.write(
            "end",
            json!({
                "step": summary.steps, "tokens": summary.tokens, "seconds": summary.seconds,
                "train_loss": summary.final_train_loss, "eval": summary.eval,
                "stopped_early": stopped_early,
            }),
        )?;
        Ok(summary)
    }

    fn progress(&self) -> f64 {
        self.cfg.budget.progress(self.state.tokens, self.state.seconds)
    }

    /// One optimiser step; returns its mean loss (read from the device, which syncs).
    pub fn step(&mut self, clock: &dyn Clock) -> Result<f64> {
        Ok(self.step_inner(clock, true, None)?.expect("the loss was read"))
    }

    /// One optimiser step on `rows` (windows of `seq + 1` tokens) in every micro-batch instead
    /// of the training stream: a fixed batch, for tests that need a loss to fall on one input.
    pub fn step_fixed(&mut self, clock: &dyn Clock, rows: &[Vec<u16>]) -> Result<f64> {
        Ok(self.step_inner(clock, true, Some(rows))?.expect("the loss was read"))
    }

    /// Replaces the weights through `f` and refreshes the compute copy: for tests that set
    /// state a run would not (a perturbed EMA).
    pub fn edit_weights(&mut self, f: impl FnOnce(K::Model) -> K::Model) {
        let weights = f(self.weights.take().expect("the weights are present between steps"));
        self.compute = self.compute.take().map(|_| cast_module(weights.clone(), FloatDType::BF16));
        self.weights = Some(weights);
    }

    /// Closes the open sync window: one device read of the guard's flags, and the window's wall
    /// time goes into the run's seconds. Run time is counted at sync points only, since a
    /// step's host time is just its enqueue until the device queue backs up.
    fn flush(&mut self, clock: &dyn Clock) -> Result<()> {
        if self.unsynced > 0 {
            self.guard.flush(self.state.step, &self.device)?;
            self.settle(clock);
        }
        if let Some(l) = self.pending_loss.take() {
            self.last_loss = Some(scalar(l));
        }
        Ok(())
    }

    fn settle(&mut self, clock: &dyn Clock) {
        let now = clock.now();
        self.state.seconds += now - self.window_t0;
        self.window_t0 = now;
        self.unsynced = 0;
    }

    fn step_inner(
        &mut self,
        clock: &dyn Clock,
        read: bool,
        fixed: Option<&[Vec<u16>]>,
    ) -> Result<Option<f64>> {
        let cfg = self.cfg.clone();
        let progress = self.progress();
        if let Some(mode) = self.mode.as_mut() {
            let mut cx = ModeCx {
                step: self.state.step,
                progress,
                tokens: self.state.tokens,
                rng: &mut self.rng,
                device: &self.device,
            };
            let action: PhaseAction = mode.on_phase_switch(&mut cx);
            if action.reset_optimiser {
                self.optim = build_optim(&cfg);
            }
            if action.restart_schedule {
                self.schedule.restart(progress);
            }
            if action != PhaseAction::NONE {
                self.metrics.write(
                    "phase",
                    json!({
                        "step": self.state.step, "progress": progress,
                        "reset_optimiser": action.reset_optimiser,
                        "restart_schedule": action.restart_schedule,
                    }),
                )?;
            }
        }
        let lr = self.schedule.lr(progress);
        let micro = cfg.batch.micro_batch;
        let accum = cfg.batch.accum;
        if self.unsynced == 0 {
            self.window_t0 = clock.now();
        }
        self.guard.begin_step(self.state.step + 1)?;
        let mut weights = self.weights.take().expect("the weights are present between steps");
        let compute = self.compute.take();
        let mut grads = GradientsAccumulator::<K::Model>::new();
        let mut total = StepLoss { sum: None };
        for m in 0..accum {
            let first = self.state.cursor + (m * micro) as u64;
            let rows = match fixed {
                Some(rows) => rows.to_vec(),
                None => self.corpus.read_train(cfg.seed, first, micro)?,
            };
            let mut batch = Batch::from_windows(&rows, &self.device, first, self.state.step);
            let loss;
            {
                let mut cx = ModeCx {
                    step: self.state.step,
                    progress,
                    tokens: self.state.tokens,
                    rng: &mut self.rng,
                    device: &self.device,
                };
                let mut mask = None;
                if let Some(mode) = self.mode.as_mut() {
                    batch = mode.transform_inputs(&mut cx, batch);
                    mask = mode.block_mask(&mut cx, &batch);
                }
                let out = K::forward(compute.as_ref().unwrap_or(&weights), &batch, mask.as_ref());
                // The override is asked first: a mode that changes the forward's output shape
                // (patches) has an output the kind's own loss cannot read.
                let over =
                    self.mode.as_mut().and_then(|mode| mode.loss_override(&mut cx, &out, &batch));
                let mut l = over.unwrap_or_else(|| K::loss(&out, &batch));
                if let Some(mode) = self.mode.as_mut()
                    && let Some(extra) = mode.extra_loss(&mut cx, &out, &batch)
                {
                    l = l + extra;
                }
                loss = l;
            }
            total.add(&loss);
            let scaled = loss.mul_scalar(1.0 / accum as f32);
            let g = match &compute {
                Some(c) => grads_to_f32(GradientsParams::from_grads(scaled.backward(), c), c),
                None => GradientsParams::from_grads(scaled.backward(), &weights),
            };
            grads.accumulate(&weights, g);
        }
        weights = self.optim.step(lr, weights, grads.grads());
        self.compute = compute.map(|_| cast_module(weights.clone(), FloatDType::BF16));
        self.weights = Some(weights);
        let loss = total.mean(accum);
        self.guard.record_loss(&loss);
        self.state.tokens += cfg.tokens_per_step();
        self.state.cursor += cfg.sequences_per_step();
        self.state.step += 1;
        self.unsynced += 1;
        let log_now = cfg.log.log_every > 0 && self.state.step.is_multiple_of(cfg.log.log_every);
        // A read of the loss syncs, so the logged steps (and a caller that wants the number)
        // close the window too.
        let sync = read || log_now;
        if self.guard.end_step(self.state.step, sync, &self.device)? {
            self.settle(clock);
        }
        let mut value = None;
        if sync {
            let v = scalar(loss.clone());
            self.last_loss = Some(v);
            self.pending_loss = None;
            value = Some(v);
        } else {
            self.pending_loss = Some(loss);
        }
        if let Some(loss) = value.filter(|_| log_now) {
            let seconds = self.guard.last_window_seconds().max(1e-9);
            let mut fields = json!({
                "step": self.state.step, "tokens": self.state.tokens,
                "seconds": self.state.seconds, "lr": lr, "loss": loss,
                "progress": progress,
                "tok_s": cfg.tokens_per_step() as f64 / seconds,
            });
            if let (Some(extra), Some(map)) =
                (self.mode.as_ref().and_then(|m| m.step_fields()), fields.as_object_mut())
                && let Some(extra) = extra.as_object()
            {
                map.extend(extra.clone());
            }
            self.metrics.write("step", fields)?;
        }
        Ok(value)
    }

    /// The mean next-token loss of up to `limit` windows (all when 0) of a held-out slice, in
    /// micro-batches; `None` for an empty slice. The windows are the slice's fixed ones, in
    /// order, so the figure is comparable across a run.
    pub fn eval_slice(&self, name: &str, limit: usize) -> Result<Option<f64>> {
        let Some(slice) = self.heldout.slice(name) else {
            return Err(Error::Config(format!("no held-out slice `{name}`")));
        };
        let n = if limit == 0 { slice.len() } else { limit.min(slice.len()) };
        if n == 0 {
            return Ok(None);
        }
        let micro = self.cfg.log.eval_batch.max(1);
        // No autograd graph during evaluation: a plain copy of the model on the plain device.
        let model = self.model().valid();
        let device = self.device.clone().without_autodiff();
        let mut sum = 0.0;
        for (c, chunk) in slice.windows[..n].chunks(micro).enumerate() {
            let rows = self.corpus.read_windows(chunk)?;
            let batch = Batch::from_windows(&rows, &device, (c * micro) as u64, 0);
            let out = K::forward(&model, &batch, None);
            let loss = scalar(K::loss(&out, &batch).detach());
            sum += loss * chunk.len() as f64;
        }
        Ok(Some(sum / n as f64))
    }

    /// Evaluates the configured slices, writes an `eval` line, and keeps `best` for the first
    /// slice.
    fn evaluate_and_track(&mut self) -> Result<BTreeMap<String, f64>> {
        let mut scores = BTreeMap::new();
        let names = self.cfg.log.eval_slices.clone();
        for name in &names {
            if let Some(v) = self.eval_slice(name, self.cfg.log.eval_windows)? {
                scores.insert(name.clone(), v);
            }
        }
        self.metrics.write(
            "eval",
            json!({
                "step": self.state.step, "tokens": self.state.tokens,
                "seconds": self.state.seconds, "slices": scores,
            }),
        )?;
        if let Some(first) = names.first().and_then(|n| scores.get(n)).copied()
            && self.state.best_eval.is_none_or(|b| first < b)
        {
            self.state.best_eval = Some(first);
            self.save("best")?;
        }
        Ok(scores)
    }

    /// Writes checkpoint `name` (`last` or `best`) under the run directory.
    pub fn save(&mut self, name: &str) -> Result<PathBuf> {
        let mut state = self.state.clone();
        state.rng = self.rng.state();
        state.schedule_origin = self.schedule.origin;
        state.mode_state = self.mode.as_ref().and_then(|m| m.state());
        let dir = self.cfg.out_dir.join(name);
        HostCheckpoint::capture(self.weights(), &self.optim, state)?.write(&dir)?;
        let fields: Value = json!({
            "name": name, "step": self.state.step, "tokens": self.state.tokens,
        });
        self.metrics.write("checkpoint", fields)?;
        Ok(dir)
    }
}
