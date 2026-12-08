//! `ncm-bench train-step`: the NCM hybrid's training step time, measured. Random weights and
//! random tokens, the design's training draws ([`TrainPlan::sample`]), both losses, the
//! backward pass and an AdamW update; warm-up steps first (kernel compilation, autotuning),
//! then timed steps, each ending in a device sync. It reports seconds per step, training tokens
//! per second and the days a token budget takes. No weights are saved: a measurement, not a
//! training run. `--model tok` measures the same-size v2 token baseline (next-token
//! cross-entropy) instead.

use std::time::Instant;

use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
use clap::Parser;
use ncm_model::hybrid::train::training_device;
use ncm_model::hybrid::{HybridLm, TrainPlan};
use ncm_model::{
    Design, TokenLm, ncm_250m_hybrid, ncm_hybrid_1b, next_token_loss, tok_1b, tok_250m_of,
};
use serde_json::{Value, json};

#[derive(Parser, Debug, Clone)]
#[command(name = "ncm-bench train-step", about = "Measured hybrid training step time.")]
pub struct TrainStepCli {
    /// Model: hybrid (the NCM hybrid) or tok (the same-size v2 token baseline, plain next-token
    /// cross-entropy).
    #[arg(long, default_value = "hybrid")]
    pub model: String,
    /// Model size: 250m or 1b.
    #[arg(long, default_value = "250m")]
    pub size: String,
    /// Tokens per training sequence (a multiple of the block length).
    #[arg(long, default_value_t = 4096)]
    pub seq: usize,
    /// Sequences per step.
    #[arg(long, default_value_t = 1)]
    pub micro_batch: usize,
    /// Weight and activation dtype: bf16 or f32.
    #[arg(long, default_value = "bf16")]
    pub dtype: String,
    /// Gradient checkpointing (recompute memory-bound activations in the backward pass).
    #[arg(long)]
    pub checkpointing: bool,
    /// Blocks per memory-attention chunk (overrides the config).
    #[arg(long)]
    pub memory_chunk: Option<usize>,
    /// Recent encoder states in the memory (overrides the config; diagnostic).
    #[arg(long)]
    pub recent: Option<usize>,
    /// Untimed steps first.
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
    /// Timed steps.
    #[arg(long, default_value_t = 10)]
    pub steps: usize,
    /// Token budget for the days estimate, billions.
    #[arg(long, default_value_t = 20.0)]
    pub budget_b: f64,
    /// Time the forward, backward and update separately (each ends in a sync, so the total
    /// is a little slower).
    #[arg(long)]
    pub phases: bool,
    /// Run uncached attention as masked matmul, softmax and matmul instead of the
    /// memory-efficient kernels (A/B runs).
    #[arg(long)]
    pub no_flash: bool,
    /// Keep the delta rule's chunk algebra for the backward instead of recomputing it (A/B).
    #[arg(long)]
    pub no_recompute: bool,
    /// Also write the result as JSON.
    #[arg(long)]
    pub json: Option<std::path::PathBuf>,
}

fn device(dtype: FloatDType) -> Device {
    #[cfg(feature = "cuda")]
    let mut device = Device::cuda(0);
    #[cfg(not(feature = "cuda"))]
    let mut device = Device::flex();
    device.configure(dtype).expect("the dtype");
    device
}

fn random_tokens(vocab: usize, n: usize, seed: u64) -> Vec<i32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % vocab as u64) as i32
        })
        .collect()
}

pub fn run(cli: &TrainStepCli) -> Value {
    ncm_model::fused::set_flash_attention(!cli.no_flash);
    ncm_model::fused::set_delta_recompute(!cli.no_recompute);
    if cli.model == "tok" { run_tok(cli) } else { run_hybrid(cli) }
}

fn dtype_of(cli: &TrainStepCli) -> FloatDType {
    match cli.dtype.as_str() {
        "f32" => FloatDType::F32,
        _ => FloatDType::BF16,
    }
}

fn peak_gib(base: &Device) -> Option<f64> {
    #[cfg(feature = "cuda")]
    {
        base.sync().ok();
        let (_, reserved, _) = ncm_model::kernels::memory_usage(base);
        return Some(reserved as f64 / (1u64 << 30) as f64);
    }
    #[allow(unreachable_code)]
    {
        let _ = base;
        None
    }
}

/// Under `--phases`, prints the CUDA pool's memory in use and reserved after a sync.
fn report_memory(cli: &TrainStepCli, base: &Device, what: &str) {
    #[cfg(feature = "cuda")]
    if cli.phases {
        base.sync().ok();
        let (used, reserved, allocs) = ncm_model::kernels::memory_usage(base);
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        println!(
            "    memory {what}: {:.2} GiB in use, {:.2} GiB reserved, {allocs} allocations",
            gib(used),
            gib(reserved)
        );
    }
    let _ = (cli, base, what);
}

/// The token baseline's step: logits, next-token cross-entropy, backward, AdamW.
fn run_tok(cli: &TrainStepCli) -> Value {
    let dtype = dtype_of(cli);
    let base = device(dtype);
    let cfg = match cli.size.as_str() {
        "1b" => tok_1b(),
        _ => tok_250m_of(Design::V2),
    };
    let vocab = cfg.vocab_size;
    let ad = training_device(&base, cli.checkpointing);
    base.seed(0);
    let mut model = TokenLm::new(&cfg, &ad);
    let params = model.num_params();
    let mut optim = AdamWConfig::new().init();
    let (b, n) = (cli.micro_batch, cli.seq);
    println!(
        "train-step: tok {} ({:.1}M params), {b} x {n} tokens per step, {:?}, checkpointing {}",
        cli.size,
        params as f64 / 1e6,
        dtype,
        cli.checkpointing,
    );
    let mut times = Vec::new();
    let mut phases = Vec::new();
    for step in 0..cli.warmup + cli.steps {
        let toks = random_tokens(vocab, b * (n + 1), step as u64 + 1);
        let toks = Tensor::<2, Int>::from_data(TensorData::new(toks, [b, n + 1]), &ad);
        let input = toks.clone().narrow(1, 0, n);
        let target = toks.narrow(1, 1, n);
        report_memory(cli, &base, "before forward");
        base.sync().ok();
        let t0 = Instant::now();
        let logits = model.forward(input, None);
        #[cfg(feature = "cuda")]
        ncm_model::kernels::probe_memory("logits", &base);
        let loss = next_token_loss(logits, target);
        #[cfg(feature = "cuda")]
        ncm_model::kernels::probe_memory("loss", &base);
        if cli.phases {
            base.sync().ok();
        }
        let t1 = Instant::now();
        report_memory(cli, &base, "after forward + loss");
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        if cli.phases {
            base.sync().ok();
        }
        let t2 = Instant::now();
        report_memory(cli, &base, "after backward");
        model = optim.step(1e-4, model, grads);
        base.sync().ok();
        let t3 = Instant::now();
        let secs = (t3 - t0).as_secs_f64();
        let what = if step < cli.warmup { "warm-up" } else { "timed" };
        println!(
            "  step {step:>3} ({what}): {secs:.3} s (forward + loss {:.3}, backward {:.3}, update {:.3})",
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            (t3 - t2).as_secs_f64(),
        );
        if step >= cli.warmup {
            times.push(secs);
            phases.push([
                (t1 - t0).as_secs_f64(),
                (t2 - t1).as_secs_f64(),
                (t3 - t2).as_secs_f64(),
            ]);
        }
    }
    summarise(cli, params, &base, None, times, phases)
}

fn summarise(
    cli: &TrainStepCli,
    params: usize,
    base: &Device,
    memory_chunk: Option<usize>,
    mut times: Vec<f64>,
    phases: Vec<[f64; 3]>,
) -> Value {
    let (b, n) = (cli.micro_batch, cli.seq);
    let peak = peak_gib(base);
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    let tok_s = (b * n) as f64 / median;
    let days = cli.budget_b * 1e9 / tok_s / 86_400.0;
    println!(
        "train-step: median {median:.3} s per step, {tok_s:.0} training tokens/s;          {:.1}B tokens in {days:.1} days (5B in {:.1} days); {} GiB reserved",
        cli.budget_b,
        5e9 / tok_s / 86_400.0,
        peak.map_or("?".to_string(), |g| format!("{g:.2}")),
    );
    json!({
        "model": cli.model,
        "size": cli.size,
        "params": params,
        "seq": n,
        "micro_batch": b,
        "dtype": cli.dtype,
        "checkpointing": cli.checkpointing,
        "flash": !cli.no_flash,
        "delta_recompute": !cli.no_recompute,
        "memory_chunk": memory_chunk,
        "step_s_median": median,
        "step_s": times,
        "phases_s": phases,
        "train_tok_s": tok_s,
        "reserved_gib": peak,
        "budget_b": cli.budget_b,
        "days": days,
    })
}

fn run_hybrid(cli: &TrainStepCli) -> Value {
    let dtype = match cli.dtype.as_str() {
        "f32" => FloatDType::F32,
        _ => FloatDType::BF16,
    };
    let base = device(dtype);
    let mut cfg = match cli.size.as_str() {
        "1b" => ncm_hybrid_1b(),
        _ => ncm_250m_hybrid(),
    };
    let h = cfg.hybrid.as_mut().expect("a hybrid config");
    h.checkpointing = cli.checkpointing;
    if let Some(c) = cli.memory_chunk {
        h.memory_chunk = c;
    }
    if let Some(r) = cli.recent {
        h.recent = r;
    }
    let h = h.clone();
    let vocab = cfg.vocab_size;
    let l = h.block;
    assert_eq!(cli.seq % l, 0, "--seq must be a multiple of the block length {l}");
    let ad = training_device(&base, cli.checkpointing);
    let mem = |what: &str| report_memory(cli, &base, what);
    base.seed(0);
    let mut model = HybridLm::new(&cfg, &ad);
    let params = model.num_params();
    let mut optim = AdamWConfig::new().init();
    let (b, n) = (cli.micro_batch, cli.seq);
    let mut uniform_state = 0.37f64;
    let mut uniform = move || {
        uniform_state = (uniform_state * 991.0 + 0.13).fract();
        uniform_state
    };
    println!(
        "train-step: hybrid {} ({:.1}M params), {b} x {n} tokens per step, {:?}, checkpointing {}, \
         memory chunk {}",
        cli.size,
        params as f64 / 1e6,
        dtype,
        cli.checkpointing,
        h.memory_chunk,
    );
    let mut times = Vec::new();
    let mut phases = Vec::new();
    for step in 0..cli.warmup + cli.steps {
        let toks = random_tokens(vocab, b * n, step as u64 + 1);
        let toks = Tensor::<2, Int>::from_data(TensorData::new(toks, [b, n]), &ad);
        // The frozen tokenizer's codes: integers, outside the gradient.
        let codes = model.tokenizer().encode(toks.clone().reshape([b * n / l, l]));
        let plan = TrainPlan::sample(&h, codes.clone(), &mut uniform);
        mem("before forward");
        base.sync().ok();
        let t0 = Instant::now();
        let out = model.forward_train_targets(toks.clone(), codes.clone(), &plan);
        let loss = model.loss_targets(&out, toks, codes, &plan);
        let total = loss.code + loss.token;
        if cli.phases {
            base.sync().ok();
        }
        let t1 = Instant::now();
        mem("after forward + loss");
        let grads = total.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        if cli.phases {
            base.sync().ok();
        }
        let t2 = Instant::now();
        mem("after backward");
        model = optim.step(1e-4, model, grads);
        base.sync().ok();
        let t3 = Instant::now();
        let secs = (t3 - t0).as_secs_f64();
        let what = if step < cli.warmup { "warm-up" } else { "timed" };
        println!(
            "  step {step:>3} ({what}): {secs:.3} s (forward + loss {:.3}, backward {:.3}, update {:.3})",
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            (t3 - t2).as_secs_f64(),
        );
        if step >= cli.warmup {
            times.push(secs);
            phases.push([
                (t1 - t0).as_secs_f64(),
                (t2 - t1).as_secs_f64(),
                (t3 - t2).as_secs_f64(),
            ]);
        }
    }
    summarise(cli, params, &base, Some(h.memory_chunk), times, phases)
}
