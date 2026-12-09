//! The pilot's loop: AdamW steps on the tokenizer's token loss and quantiser terms, EMA codebook
//! updates after each step, nested dropout, then the held-out report and the frozen export.

use std::collections::BTreeMap;

use burn::module::Module;
use burn::optim::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, FloatDType, Tensor};
use ncm_model::hybrid::train::training_device;
use ncm_model::hybrid::{Ema, sample_keep, tokenizer_loss};
use serde::Serialize;
use serde_json::json;

use super::eval::{SliceReport, blocks_of, evaluate_slice};
use super::{EXPORT_FILE, PilotConfig, PilotModel, REPORT_FILE, export};
use crate::data::{Corpus, HeldOut};
use crate::error::{Error, IoContext, Result};
use crate::guard::Guard;
use crate::metrics::Metrics;
use crate::rng::{Rng, hash2};
use crate::schedule::{Clock, Schedule};

/// What a pilot run ends with.
#[derive(Debug, Clone, Serialize)]
pub struct PilotSummary {
    pub steps: u64,
    pub tokens: u64,
    /// GPU seconds spent in training steps.
    pub seconds: f64,
    pub final_train_loss: Option<f64>,
    /// Per reported slice, scored on all its windows.
    pub slices: BTreeMap<String, SliceReport>,
    pub export: std::path::PathBuf,
}

/// The float device for `dtype` (CUDA when built with it): plain, without autodiff.
pub fn float_device(dtype: FloatDType) -> Device {
    #[cfg(feature = "cuda")]
    let mut device = Device::cuda(0);
    #[cfg(not(feature = "cuda"))]
    let mut device = Device::flex();
    // A device's dtype is fixed for the process by its first configuration.
    if let Err(e) = device.configure(dtype) {
        assert!(format!("{e:?}").contains("AlreadyInitialized"), "the dtype: {e:?}");
    }
    device
}

fn scalar(t: Tensor<1>) -> f64 {
    let v: f32 = t.cast(FloatDType::F32).into_scalar();
    v as f64
}

fn build_optim(cfg: &PilotConfig) -> ModuleOptimizer {
    let mut optim = AdamWConfig::new()
        .with_beta_1(cfg.optim.beta1)
        .with_beta_2(cfg.optim.beta2)
        .with_epsilon(cfg.optim.eps)
        .with_weight_decay(cfg.optim.weight_decay);
    if let Some(clip) = cfg.optim.grad_clip {
        optim = optim.with_grad_clipping(Some(GradientClippingConfig::Norm(clip)));
    }
    optim.init()
}

/// Trains to the budget, evaluates the configured slices on every window, writes the report and
/// exports the frozen tokenizer to `out_dir/tokenizer.safetensors`.
pub fn run(cfg: &PilotConfig, clock: &dyn Clock) -> Result<PilotSummary> {
    run_keeping(cfg, clock).map(|(_, summary)| summary)
}

/// [`run`], also returning the trained model (for tests that compare it with its export).
pub fn run_keeping(cfg: &PilotConfig, clock: &dyn Clock) -> Result<(PilotModel, PilotSummary)> {
    cfg.validate()?;
    let arch = cfg.arch()?;
    let hybrid = arch.hybrid.clone().expect("validated");
    std::fs::create_dir_all(&cfg.out_dir).ctx(format!("creating {}", cfg.out_dir.display()))?;
    let corpus = Corpus::open(&cfg.data)?;
    if corpus.vocab_size > arch.vocab_size {
        return Err(Error::Config(format!(
            "the shards use a vocabulary of {} and the model embeds {}",
            corpus.vocab_size, arch.vocab_size
        )));
    }
    let heldout = HeldOut::build(&corpus, &cfg.data.heldout);
    for name in &cfg.log.eval_slices {
        if heldout.slice(name).is_none() {
            return Err(Error::Config(format!("no held-out slice `{name}`")));
        }
    }
    std::fs::write(cfg.out_dir.join("config.json"), serde_json::to_string_pretty(cfg)?)
        .ctx("writing config.json")?;
    let mut metrics = Metrics::open(&cfg.out_dir.join("metrics.jsonl"))?;

    let base = float_device(cfg.float_dtype()?);
    base.seed(cfg.seed);
    let device = training_device(&base, false);
    let mut model = PilotModel::new(&arch, &device);
    let mut ema = Ema::new(model.tokenizer(), hybrid.ema_decay);
    let mut optim = build_optim(cfg);
    let schedule = Schedule::new(cfg.schedule);
    let mut rng = Rng::new(hash2(cfg.seed, 0x70_6b));
    let (seq, block, depth) = (cfg.data.seq, hybrid.block, hybrid.depth());
    let sequences = cfg.batch.sequences;
    let micro = sequences;
    metrics.write(
        "start",
        json!({
            "params": model.num_params(), "tokens_per_step": cfg.tokens_per_step(),
            "train_mix": corpus.train_mix(),
            "heldout": heldout.slices.iter()
                .map(|s| json!({"name": s.name, "windows": s.len()})).collect::<Vec<_>>(),
        }),
    )?;

    let mut guard = Guard::from_env();
    // Run time is taken at sync points only (the guard's checks, the logged steps): a step's
    // host time is just the enqueue until the device queue backs up.
    let mut window_t0 = clock.now();
    let mut unsynced = 0u64;
    let (mut step, mut tokens, mut seconds, mut cursor) = (0u64, 0u64, 0.0f64, 0u64);
    let mut last_loss = None;
    let mut next_export = cfg.log.export_every;
    while !cfg.budget.exhausted(tokens, seconds) {
        let progress = cfg.budget.progress(tokens, seconds);
        let lr = schedule.lr(progress);
        guard.begin_step(step + 1)?;
        let rows = corpus.read_train(cfg.seed, cursor, sequences)?;
        let input = blocks_of(&rows, seq, block, &device);
        let n_blocks = input.dims()[0];
        let keep = sample_keep(n_blocks, depth, hybrid.nested_dropout, &mut || rng.uniform());
        let exact: Option<Vec<bool>> = (cfg.exact_share > 0.0)
            .then(|| (0..n_blocks).map(|_| rng.uniform() < cfg.exact_share).collect());
        let out = model.tokenizer().forward_train_exact(
            input.clone(),
            Some(&keep),
            exact.as_deref(),
            model.embedding(),
        );
        let loss = tokenizer_loss(&out, input.clone());
        guard.record_loss(&loss);
        for (k, level) in out.quantised.levels.iter().enumerate() {
            guard.record_codes(&level.codes, model.tokenizer().codebook(k).dims()[0]);
        }
        let log_now = cfg.log.log_every > 0 && (step + 1).is_multiple_of(cfg.log.log_every);
        let train_stats = log_now.then(|| {
            let hits = out.logits.clone().detach().argmax(2).reshape([n_blocks, block]);
            let acc: f32 =
                hits.equal(input.clone()).float().mean().cast(FloatDType::F32).into_scalar();
            (
                scalar(loss.clone().detach()),
                scalar(out.quantised.loss.clone().detach()),
                acc as f64,
                scalar(out.latent_norm.clone()),
            )
        });
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(lr, model, grads);
        let decay = cfg.ema.at(progress, hybrid.ema_decay);
        ema.set_decay(decay);
        ema.update(&out.quantised);
        let revived = if cfg.revive.every > 0 && (step + 1).is_multiple_of(cfg.revive.every) {
            ema.revive(&out.quantised, cfg.revive.below, &mut || rng.uniform())
        } else {
            0
        };
        model = model.map_tokenizer(|t| t.with_codebooks(&ema));
        tokens += cfg.tokens_per_step();
        cursor += sequences as u64;
        step += 1;
        unsynced += 1;
        // The logged steps read the loss (a sync) anyway, so they close the window too.
        if guard.end_step(step, log_now, &device)? {
            let now = clock.now();
            seconds += now - window_t0;
            window_t0 = now;
            unsynced = 0;
        }
        let dt = if log_now { guard.last_window_seconds().max(1e-9) } else { f64::NAN };
        if let Some((total, quant, acc, z_norm)) = train_stats {
            if !total.is_finite() || !quant.is_finite() {
                return Err(Error::Config(format!(
                    "the loss went non-finite at step {step} (loss {total}, quantiser {quant}); lower the learning rate"
                )));
            }
            last_loss = Some(total);
            metrics.write(
                "step",
                json!({
                    "step": step, "tokens": tokens, "seconds": seconds, "lr": lr,
                    "loss": total, "quantiser_loss": quant, "latent_norm": z_norm, "ema_decay": decay, "train_token_accuracy": acc,
                    "revived_last": revived, "progress": progress, "tok_s": cfg.tokens_per_step() as f64 / dt,
                }),
            )?;
        }
        if cfg.log.eval_every > 0 && step.is_multiple_of(cfg.log.eval_every) {
            if unsynced > 0 {
                guard.flush(step, &device)?;
                seconds += clock.now() - window_t0;
                unsynced = 0;
            }
            let mut scores = BTreeMap::new();
            for name in &cfg.log.eval_slices {
                let slice = heldout.slice(name).expect("checked");
                if let Some(r) =
                    evaluate_slice(&model, &corpus, slice, cfg.log.eval_windows, micro, &device)?
                {
                    scores.insert(name.clone(), json!({
                        "token_accuracy": r.token_accuracy, "exact_block_rate": r.exact_block_rate,
                    }));
                }
            }
            metrics.write("eval", json!({"step": step, "tokens": tokens, "slices": scores}))?;
            window_t0 = clock.now();
        }
        if cfg.log.export_every > 0 && tokens >= next_export {
            let tag = if tokens >= 1_000_000 {
                format!("{}M", tokens / 1_000_000)
            } else {
                tokens.to_string()
            };
            let path = cfg.out_dir.join(format!("tokenizer-{tag}.safetensors"));
            export(&model, &arch, &path)?;
            metrics.write("export", json!({"step": step, "tokens": tokens, "path": path}))?;
            next_export = (tokens / cfg.log.export_every + 1) * cfg.log.export_every;
        }
    }

    if unsynced > 0 {
        guard.flush(step, &device)?;
        seconds += clock.now() - window_t0;
    }
    let mut slices = BTreeMap::new();
    for name in &cfg.log.eval_slices {
        let slice = heldout.slice(name).expect("checked");
        if let Some(r) = evaluate_slice(&model, &corpus, slice, 0, micro, &device)? {
            slices.insert(name.clone(), r);
        }
    }
    let path = cfg.out_dir.join(EXPORT_FILE);
    export(&model, &arch, &path)?;
    let summary = PilotSummary {
        steps: step,
        tokens,
        seconds,
        final_train_loss: last_loss,
        slices,
        export: path,
    };
    std::fs::write(cfg.out_dir.join(REPORT_FILE), serde_json::to_string_pretty(&summary)?)
        .ctx("writing report.json")?;
    metrics.write("end", json!({"steps": step, "tokens": tokens, "seconds": seconds}))?;
    Ok((model, summary))
}
