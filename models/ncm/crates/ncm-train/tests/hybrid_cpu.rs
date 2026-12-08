//! The hybrid and fallback kinds on the CPU backend with tiny models: loss falls, resume
//! restores the codebook EMA state and matches the uninterrupted run.

use std::path::Path;

use ncm_model::{Config, NcmConfig, tiny_hybrid, tiny_ncm_v2, tiny_v2};
use ncm_train::data::testing::{Source, write};
use ncm_train::kind::TrainKind;
use ncm_train::kinds::fallback::FallbackKind;
use ncm_train::kinds::hybrid::{HybridKind, HybridTrain};
use ncm_train::schedule::{Budget, SystemClock};
use ncm_train::{RunConfig, RunOptions, Trainer};

const SEQ: usize = 32;
const STEP: u64 = 2 * 2 * SEQ as u64;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn config(root: &Path, kind: &str, arch: NcmConfig, name: &str, tokens: u64) -> RunConfig {
    let dir = root.join("tokens");
    if !dir.exists() {
        write(
            &dir,
            &[Source { name: "web", phase: "main", train_tokens: 33 * 400, val_tokens: 33 * 40 }],
            256,
            33 * 400,
            true,
        );
    }
    let table: toml::Table = toml::from_str(&Config::Ncm(arch).to_toml()).unwrap();
    let mut cfg = RunConfig::parse(&format!(
        "kind = {kind:?}\nout_dir = {:?}\nseed = 3\n[budget]\n",
        root.join(name).to_string_lossy()
    ))
    .unwrap();
    cfg.arch = Some(table);
    cfg.budget = Budget { tokens: Some(tokens), seconds: None };
    cfg.data.dir = dir;
    cfg.data.seq = SEQ;
    cfg.batch.micro_batch = 2;
    cfg.batch.accum = 2;
    cfg.precision.dtype = "f32".into();
    cfg.precision.checkpointing = false;
    cfg.schedule.peak = 3e-3;
    cfg.schedule.warmup = 0.0;
    cfg.schedule.decay = 0.0;
    cfg.log.ckpt_every = 0;
    cfg.log.eval_windows = 8;
    cfg.data.heldout.slices.retain(|s| s.name == "overall");
    cfg.data.heldout.slices[0].windows = 8;
    cfg
}

fn hybrid() -> NcmConfig {
    tiny_hybrid(tiny_v2(2, 2, 4))
}

fn falls<K: TrainKind>(cfg: &RunConfig) {
    let mut t = Trainer::<K>::new(cfg, &RunOptions::default()).unwrap();
    let rows = t.corpus().read_train(cfg.seed, 0, 2).unwrap();
    let clock = SystemClock::new();
    let l: Vec<f64> = (0..20).map(|_| t.step_fixed(&clock, &rows).unwrap()).collect();
    assert!(l.iter().all(|x| x.is_finite()), "{l:?}");
    assert!(l[19] < l[0], "{l:?}");
}

#[test]
fn the_hybrid_and_fallback_kinds_train() {
    let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    falls::<HybridKind>(&config(dir.path(), "hybrid", hybrid(), "h", 1 << 30));
    falls::<FallbackKind>(&config(
        dir.path(),
        "fallback",
        tiny_ncm_v2(8, tiny_v2(2, 2, 4)),
        "f",
        1 << 30,
    ));
}

#[test]
fn hybrid_resume_keeps_the_ema_state_and_the_loss() {
    let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let clock = SystemClock::new();
    let perturb = |mut m: HybridTrain| {
        for k in 0..4 {
            m.ema.scale_sums(k, 1.5);
        }
        m
    };
    let whole = config(dir.path(), "hybrid", hybrid(), "whole", STEP * 8);
    let mut t = Trainer::<HybridKind>::new(&whole, &RunOptions::default()).unwrap();
    t.edit_weights(perturb);
    let a = t.run(&RunOptions::default(), &clock).unwrap();
    drop(t);

    let split = config(dir.path(), "hybrid", hybrid(), "split", STEP * 8);
    let first = RunOptions { resume: false, stop_after_tokens: Some(STEP * 4) };
    let mut t = Trainer::<HybridKind>::new(&split, &first).unwrap();
    t.edit_weights(perturb);
    let before = t.weights().ema.flatten();
    t.run(&first, &clock).unwrap();
    drop(t);
    let second = RunOptions { resume: true, stop_after_tokens: None };
    let mut t = Trainer::<HybridKind>::new(&split, &second).unwrap();
    assert_eq!(t.weights().ema.flatten(), before);
    let b = t.run(&second, &clock).unwrap();
    let (x, y) = (a.eval["overall"], b.eval["overall"]);
    assert!(((x - y) / x).abs() < 1e-4, "uninterrupted {x}, resumed {y}");
}
