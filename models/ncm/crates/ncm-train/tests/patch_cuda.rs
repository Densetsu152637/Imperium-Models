//! The 8e patch mode on the GPU with the 20M token baseline: K = 1 reproduces the token-level
//! loss (fused cross-entropy included) within 1e-5, and a short run crosses the switch with the
//! weights carried, the phase event logged and the patch phase's tokens per second in the
//! metrics. bf16 compute with f32 master weights.
//!
//! `cargo test -p ncm-train --features cuda,train --test patch_cuda`
//!
//! Uses the stage 2 shards at `NCM_TOKENS_DIR`, else synthetic shards (see `kinds_cuda`).

#![cfg(all(feature = "cuda", feature = "train"))]

/// The tests of this file run one at a time: a GPU test binary never has two GPU jobs in flight.
fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

use std::path::{Path, PathBuf};

use ncm_train::data::testing::{Source, write};
use ncm_train::kind::TrainKind;
use ncm_train::kinds::tok::TokKind;
use ncm_train::schedule::{Budget, SystemClock};
use ncm_train::{RunConfig, RunOptions, Trainer};

fn tokens_dir(scratch: &Path) -> PathBuf {
    let dir = std::env::var_os("NCM_TOKENS_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("D:/Git Repositories/Imperium-Models/models/ncm/data/tokens")
    });
    if dir.join("index.json").exists() {
        return dir;
    }
    let synthetic = scratch.join("tokens");
    write(
        &synthetic,
        &[
            Source { name: "web", phase: "main", train_tokens: 2_000_000, val_tokens: 200_000 },
            Source { name: "code", phase: "main", train_tokens: 1_000_000, val_tokens: 100_000 },
        ],
        32_000,
        1 << 20,
        true,
    );
    synthetic
}

fn arch_file(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/test-20m").join(name)
}

fn config(scratch: &Path, kind: &str, arch: &str, out: &str, tokens: u64) -> RunConfig {
    let mut cfg = RunConfig::parse(&format!(
        "kind = {kind:?}\nout_dir = {:?}\nseed = 5\n[budget]\n",
        scratch.join(out).to_string_lossy()
    ))
    .unwrap();
    cfg.arch_file = Some(arch_file(arch));
    cfg.budget = Budget { tokens: Some(tokens), seconds: None };
    cfg.data.dir = tokens_dir(scratch);
    cfg.data.seq = 512;
    cfg.batch.micro_batch = 2;
    cfg.batch.accum = 2;
    cfg.precision.dtype = "bf16".into();
    cfg.precision.checkpointing = true;
    cfg.schedule.peak = 1e-3;
    cfg.schedule.warmup = 0.0;
    cfg.schedule.decay = 0.0;
    cfg.log.log_every = 10;
    cfg.log.ckpt_every = 0;
    cfg.log.eval_windows = 64;
    cfg
}

use burn::module::Module;
use burn::tensor::Tensor;
use ncm_model::{next_patch_loss, next_token_loss};
use ncm_train::mode::Batch;

fn scalar(t: Tensor<1>) -> f32 {
    t.cast(burn::tensor::FloatDType::F32).into_scalar()
}

/// K = 1: the patch forward and the next-patch loss are the token-level forward and loss.
#[test]
fn k1_reproduces_the_token_level_loss() {
    let _gpu = gpu_serial();
    let scratch = tempfile::tempdir().unwrap();
    let cfg = config(scratch.path(), "tok", "tok-20m.toml", "k1", 1 << 30);
    let t = Trainer::<TokKind>::new(&cfg, &RunOptions::default()).unwrap();
    let rows = t.corpus().read_train(cfg.seed, 0, 2).unwrap();
    let device = ncm_train::trainer::base_device(cfg.float_dtype().unwrap());
    let batch = Batch::from_windows(&rows, &device, 0, 0);
    let model = t.model().valid();
    let plain = model.forward(batch.input.clone(), None);
    let token = scalar(next_token_loss(plain.clone(), batch.target.clone()));
    let via_kind = scalar(TokKind::loss(&plain, &batch));
    let one = model.forward_patched(batch.input.clone(), 1);
    let patch = scalar(next_patch_loss(one, batch.input.clone(), batch.target.clone(), 1));
    println!("token {token} kind {via_kind} patch(k=1) {patch}");
    assert!((token - via_kind).abs() < 1e-5, "{token} vs {via_kind}");
    assert!((token - patch).abs() < 1e-5, "k = 1 patch loss {patch} vs token loss {token}");
    // A real patch (k = 4) is a different, finite loss.
    let four = model.forward_patched(batch.input.clone(), 4);
    let l4 = scalar(next_patch_loss(four, batch.input.clone(), batch.target.clone(), 4));
    assert!(l4.is_finite() && (l4 - token).abs() > 1e-4, "k = 4 loss {l4}");
}

/// A short run with the patch mode: the patch phase's tokens per second reach the metrics, the
/// switch is logged once with the optimiser and schedule reset, and every loss is finite.
#[test]
fn a_patch_run_logs_the_phases_and_tokens_per_second() {
    let _gpu = gpu_serial();
    let scratch = tempfile::tempdir().unwrap();
    let mut cfg = config(scratch.path(), "tok", "tok-20m.toml", "run", 6 * 2 * 2 * 512);
    cfg.mode.name = "patch".into();
    cfg.mode.params.insert("k".into(), 4.into());
    cfg.mode.params.insert("share".into(), 0.5.into());
    cfg.log.log_every = 1;
    ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new()).unwrap();
    let lines: Vec<serde_json::Value> =
        std::fs::read_to_string(scratch.path().join("run/metrics.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
    let steps: Vec<_> = lines.iter().filter(|l| l["event"] == "step").collect();
    assert_eq!(steps.len(), 6);
    for (i, s) in steps.iter().enumerate() {
        println!("step {i}: phase {} loss {} tok/s {}", s["phase"], s["loss"], s["tok_s"]);
        assert_eq!(s["phase"], if i < 3 { "patch" } else { "token" });
        assert!(s["loss"].as_f64().unwrap().is_finite());
        assert!(s["tok_s"].as_f64().unwrap() > 0.0);
    }
    let phases: Vec<_> = lines.iter().filter(|l| l["event"] == "phase").collect();
    assert_eq!(phases.len(), 1);
    assert_eq!(phases[0]["step"], 3);
    assert_eq!(phases[0]["reset_optimiser"], true);
}
