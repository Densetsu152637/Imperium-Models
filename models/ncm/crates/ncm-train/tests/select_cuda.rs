//! The 8j selection mode on the GPU: 20 steps of the 20M block-AR hybrid with f = 0.6 (the
//! token decoder runs on 60% of blocks chosen by CPU statistics), finite losses, the selected
//! share logged near f, bf16 compute with f32 master weights.
//!
//! `cargo test -p ncm-train --features cuda,train --test select_cuda`
//!
//! Uses the stage 2 shards at `NCM_TOKENS_DIR`, else synthetic shards.

#![cfg(all(feature = "cuda", feature = "train"))]

use std::path::{Path, PathBuf};

use ncm_train::data::testing::{Source, write};
use ncm_train::schedule::{Budget, SystemClock};
use ncm_train::{RunConfig, RunOptions};

const SEQ: usize = 512;
const STEPS: u64 = 20;
const STEP_TOKENS: u64 = (2 * 2 * SEQ) as u64;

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

#[test]
fn twenty_block_ar_steps_with_f_0_6() {
    let scratch = tempfile::tempdir().unwrap();
    let arch_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/test-20m/hybrid-20m.toml");
    let mut arch: toml::Table =
        toml::from_str(&std::fs::read_to_string(arch_path).unwrap()).unwrap();
    // Block-AR: the generator is not run, so the token decoder is the only trained head.
    arch.get_mut("hybrid")
        .and_then(|h| h.as_table_mut())
        .unwrap()
        .insert("block_ar".into(), true.into());
    let mut cfg = RunConfig::parse(&format!(
        "kind = \"hybrid\"\nout_dir = {:?}\nseed = 5\n[budget]\n",
        scratch.path().join("run").to_string_lossy()
    ))
    .unwrap();
    cfg.arch = Some(arch);
    cfg.budget = Budget { tokens: Some(STEPS * STEP_TOKENS), seconds: None };
    cfg.data.dir = tokens_dir(scratch.path());
    cfg.data.seq = SEQ;
    cfg.batch.micro_batch = 2;
    cfg.batch.accum = 2;
    cfg.precision.dtype = "bf16".into();
    cfg.precision.checkpointing = true;
    cfg.schedule.peak = 1e-3;
    cfg.schedule.warmup = 0.0;
    cfg.schedule.decay = 0.0;
    cfg.log.log_every = 1;
    cfg.log.ckpt_every = 0;
    cfg.log.eval_windows = 16;
    cfg.mode.name = "select".into();
    cfg.mode.params.insert("fraction".into(), 0.6.into());
    cfg.mode.params.insert("strategy".into(), "stats".into());
    let summary =
        ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new()).unwrap();
    assert_eq!(summary.steps, STEPS);
    let log = std::fs::read_to_string(scratch.path().join("run/metrics.jsonl")).unwrap();
    let steps: Vec<serde_json::Value> = log
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .filter(|v: &serde_json::Value| v["event"] == "step")
        .collect();
    assert_eq!(steps.len() as u64, STEPS);
    for s in &steps {
        assert!(s["loss"].as_f64().unwrap().is_finite(), "{s}");
    }
    let share = steps.last().unwrap()["select_fraction"].as_f64().expect("the share is logged");
    println!(
        "loss {} -> {}, selected share {share:.4}, {:.0} tok/s",
        steps[0]["loss"],
        steps.last().unwrap()["loss"],
        steps.last().unwrap()["tok_s"].as_f64().unwrap_or(0.0)
    );
    assert!((share - 0.6).abs() < 0.01, "selected share {share}");
}
