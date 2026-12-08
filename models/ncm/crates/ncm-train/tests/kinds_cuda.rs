//! The three 20M kinds on the GPU: each trains on a fixed batch with finite, falling loss; the
//! configs are the sizes the plan names; a hybrid-joint run resumed at half (with its codebook
//! EMA state, perturbed so a lost state shows) reaches the uninterrupted run's final loss within
//! 1e-3 relative.
//!
//! `cargo test -p ncm-train --features cuda,train --test kinds_cuda`
//!
//! Uses the stage 2 shards at `NCM_TOKENS_DIR` (default: the Imperium-Models checkout's
//! `models/ncm/data/tokens`), else synthetic shards of the same vocabulary. bf16 compute with
//! f32 master weights, activation checkpointing.

#![cfg(all(feature = "cuda", feature = "train"))]

/// The tests of this file run one at a time: a GPU test binary never has two GPU jobs in flight.
fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

use std::path::{Path, PathBuf};

use ncm_train::data::testing::{Source, write};
use ncm_train::kind::TrainKind;
use ncm_train::kinds::fallback::FallbackKind;
use ncm_train::kinds::hybrid::HybridKind;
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

/// 20 steps on one fixed batch: every loss finite, the last below the first.
fn falls<K: TrainKind>(scratch: &Path, kind: &str, arch: &str) {
    let cfg = config(scratch, kind, arch, &format!("fixed-{kind}"), 1 << 30);
    let mut t = Trainer::<K>::new(&cfg, &RunOptions::default()).unwrap();
    let rows = t.corpus().read_train(cfg.seed, 0, 2).unwrap();
    let clock = SystemClock::new();
    let losses: Vec<f64> = (0..20).map(|_| t.step_fixed(&clock, &rows).unwrap()).collect();
    println!("{kind}: {:.4} -> {:.4}", losses[0], losses[19]);
    assert!(losses.iter().all(|l| l.is_finite()), "{kind}: {losses:?}");
    assert!(losses[19] < losses[0], "{kind}: {losses:?}");
}

#[test]
fn every_kind_trains_on_a_fixed_batch() {
    let _gpu = gpu_serial();
    let scratch = tempfile::tempdir().unwrap();
    falls::<TokKind>(scratch.path(), "tok", "tok-20m.toml");
    falls::<FallbackKind>(scratch.path(), "fallback", "fallback-20m.toml");
    falls::<HybridKind>(scratch.path(), "hybrid", "hybrid-20m.toml");
}

#[test]
fn hybrid_joint_resume_matches_the_uninterrupted_run() {
    let _gpu = gpu_serial();
    let scratch = tempfile::tempdir().unwrap();
    let budget = 163_840; // 40 steps of 2 x 2 x 512 tokens
    let clock = SystemClock::new();
    let perturb = |m: ncm_train::kinds::hybrid::HybridTrain| {
        let mut m = m;
        for k in 0..8 {
            m.ema.scale_sums(k, 1.5);
        }
        m
    };

    let whole = config(scratch.path(), "hybrid", "hybrid-20m.toml", "whole", budget);
    let mut t = Trainer::<HybridKind>::new(&whole, &RunOptions::default()).unwrap();
    t.edit_weights(perturb);
    let a = t.run(&RunOptions::default(), &clock).unwrap();
    let ema_whole = t.weights().ema.flatten();
    drop(t);

    let split = config(scratch.path(), "hybrid", "hybrid-20m.toml", "split", budget);
    let first = RunOptions { resume: false, stop_after_tokens: Some(budget / 2) };
    let mut t = Trainer::<HybridKind>::new(&split, &first).unwrap();
    t.edit_weights(perturb);
    let before = t.weights().ema.flatten();
    let h = t.run(&first, &clock).unwrap();
    assert!(h.stopped_early);
    drop(t);
    let second = RunOptions { resume: true, stop_after_tokens: None };
    let mut t = Trainer::<HybridKind>::new(&split, &second).unwrap();
    assert_eq!(t.weights().ema.flatten(), before, "the codebook EMA state survives the checkpoint");
    let b = t.run(&second, &clock).unwrap();
    assert_eq!(t.weights().ema.flatten(), ema_whole);

    let (x, y) = (a.eval["overall"], b.eval["overall"]);
    println!("hybrid uninterrupted {x:.5}, resumed {y:.5}, relative {:.2e}", ((x - y) / x).abs());
    assert!(x.is_finite());
    assert!(((x - y) / x).abs() < 1e-3, "uninterrupted {x}, resumed {y}");
}
