//! A 1M-token token-baseline smoke run on the GPU, stopped at half and resumed, reaches the
//! uninterrupted run's final held-out loss within 1e-3 relative (not bit-identical: the
//! moments pass through bf16 on reload; GPU training itself is reproducible).
//!
//! Runs on the stage 2 shards when they are at `NCM_TOKENS_DIR` (default: the Imperium-Models
//! checkout's `models/ncm/data/tokens`); otherwise on synthetic shards of the same vocabulary.
//! bf16 weights and activations, activation checkpointing, gradient accumulation.
//!
//! `cargo test -p ncm-train --features cuda,train --test resume_cuda`

#![cfg(all(feature = "cuda", feature = "train"))]

use std::path::{Path, PathBuf};

use ncm_train::data::testing::{Source, write};
use ncm_train::schedule::{Budget, SystemClock};
use ncm_train::{RunConfig, RunOptions};

const SEQ: usize = 512;
const MICRO: usize = 4;
const ACCUM: usize = 2;
const STEP_TOKENS: u64 = (SEQ * MICRO * ACCUM) as u64;
const BUDGET: u64 = 1_000_000;

/// A small v2 token model over the 32k vocabulary (about 9M parameters).
const ARCH: &str = r#"
model = "tok"
attention = "v2"
vocab_size = 32000
d_model = 256
n_layers = 4
ff_dim = 512
norm_eps = 1e-6
rope_base_full = 1000000.0

[v2]
dn_head_dim = 64
dn_conv = 4
dn_chunk = 64
ret_heads = 4
ret_nope_dim = 64
ret_rope_dim = 32
ret_v_dim = 64
ret_latent = 128
idx_heads = 2
idx_dim = 64
ret_block = 64
ret_topk = 4
ret_local = 128
"#;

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
            Source { name: "web", phase: "main", train_tokens: 4_000_000, val_tokens: 200_000 },
            Source { name: "code", phase: "main", train_tokens: 2_000_000, val_tokens: 100_000 },
        ],
        32_000,
        1 << 20,
        true,
    );
    synthetic
}

fn config(scratch: &Path, name: &str) -> RunConfig {
    let mut cfg = RunConfig::parse(&format!(
        "out_dir = {:?}\nseed = 7\n[budget]\n",
        scratch.join(name).to_string_lossy()
    ))
    .unwrap();
    cfg.arch = Some(toml::from_str(ARCH).unwrap());
    cfg.budget = Budget { tokens: Some(BUDGET), seconds: None };
    cfg.data.dir = tokens_dir(scratch);
    cfg.data.seq = SEQ;
    cfg.batch.micro_batch = MICRO;
    cfg.batch.accum = ACCUM;
    cfg.precision.dtype = "bf16".into();
    cfg.precision.checkpointing = true;
    cfg.schedule.peak = 1e-3;
    cfg.log.log_every = 20;
    cfg.log.ckpt_every = 100;
    cfg.log.eval_windows = 64;
    cfg
}

#[test]
fn a_tok_run_resumed_at_half_matches_the_uninterrupted_run() {
    let scratch = tempfile::tempdir().unwrap();
    let clock = SystemClock::new();

    let whole = config(scratch.path(), "whole");
    let a = ncm_train::registry::run(&whole, &RunOptions::default(), &clock).unwrap();
    assert!(a.tokens >= BUDGET && a.tokens < BUDGET + STEP_TOKENS);

    let split = config(scratch.path(), "split");
    let first = RunOptions { resume: false, stop_after_tokens: Some(BUDGET / 2) };
    let h = ncm_train::registry::run(&split, &first, &clock).unwrap();
    assert!(h.stopped_early && h.tokens >= BUDGET / 2 && h.tokens < BUDGET / 2 + STEP_TOKENS);
    let second = RunOptions { resume: true, stop_after_tokens: None };
    let b = ncm_train::registry::run(&split, &second, &clock).unwrap();
    assert_eq!(a.steps, b.steps);
    assert_eq!(a.tokens, b.tokens);

    let (x, y) = (a.eval["overall"], b.eval["overall"]);
    println!("uninterrupted {x:.5}, resumed {y:.5}, relative {:.2e}", ((x - y) / x).abs());
    println!("train loss {:?} / {:?}", a.final_train_loss, b.final_train_loss);
    assert!(x.is_finite() && x < 12.0, "held-out loss {x}");
    assert!(((x - y) / x).abs() < 1e-3, "uninterrupted {x}, resumed {y}");
}
