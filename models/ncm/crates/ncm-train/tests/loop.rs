//! The training loop on the CPU backend with a tiny token model and synthetic shards: budgets,
//! no-op modes, loss accounting across accumulation, phase switches, checkpoints and resume.

use std::path::Path;

use burn::tensor::Tensor;
use ncm_model::{Config, tiny_tok};
use ncm_train::data::testing::{Source, write};
use ncm_train::kind::TrainKind;
use ncm_train::kinds::tok::TokKind;
use ncm_train::mode::{Batch, BlockMask, ModeCx, ModeRegistry, PhaseAction, TrainMode};
use ncm_train::schedule::{Budget, ManualClock, SystemClock};
use ncm_train::{RunConfig, RunOptions, Trainer};

const SEQ: usize = 16;

/// The device's random generator is process-wide, so runs that must start from the same
/// initial weights cannot overlap: tests take this lock.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn shards(dir: &Path) {
    write(
        dir,
        &[
            Source { name: "web", phase: "main", train_tokens: 17 * 600, val_tokens: 17 * 40 },
            Source { name: "code", phase: "main", train_tokens: 17 * 300, val_tokens: 17 * 40 },
        ],
        256,
        17 * 200,
        true,
    );
}

fn config(root: &Path, name: &str, budget: Budget) -> RunConfig {
    let tokens = root.join("tokens");
    if !tokens.exists() {
        shards(&tokens);
    }
    let arch: toml::Table = toml::from_str(&Config::Tok(tiny_tok(8)).to_toml()).unwrap();
    let mut cfg = RunConfig::parse(&format!(
        "out_dir = {:?}\nseed = 11\n[budget]\n",
        root.join(name).to_string_lossy()
    ))
    .unwrap();
    cfg.arch = Some(arch);
    cfg.budget = budget;
    cfg.data.dir = tokens;
    cfg.data.seq = SEQ;
    cfg.precision.dtype = "f32".into();
    cfg.precision.checkpointing = false;
    cfg.batch.micro_batch = 2;
    cfg.batch.accum = 2;
    cfg.schedule.peak = 3e-3;
    cfg.schedule.warmup = 0.1;
    cfg.log.log_every = 1;
    cfg.log.ckpt_every = 0;
    cfg.log.eval_windows = 8;
    cfg.data.heldout.slices.retain(|s| s.name == "overall" || s.name == "code");
    cfg.data.heldout.slices[0].windows = 8;
    cfg.data.heldout.slices[1].windows = 8;
    cfg
}

fn tokens(n: u64) -> Budget {
    Budget { tokens: Some(n), seconds: None }
}

const STEP_TOKENS: u64 = 2 * 2 * SEQ as u64;

fn lines(path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn losses(dir: &Path) -> Vec<f64> {
    lines(&dir.join("metrics.jsonl"))
        .iter()
        .filter(|l| l["event"] == "step")
        .map(|l| l["loss"].as_f64().unwrap())
        .collect()
}

#[test]
fn a_token_budget_stops_after_enough_steps() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path(), "a", tokens(STEP_TOKENS * 5 - 1));
    let s = ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new()).unwrap();
    assert_eq!(s.steps, 5, "the step that crosses the budget is the last");
    assert_eq!(s.tokens, STEP_TOKENS * 5);
    assert!(!s.stopped_early);
    assert!(s.eval["overall"].is_finite());
    let m = lines(&dir.path().join("a/metrics.jsonl"));
    assert_eq!(m.iter().filter(|l| l["event"] == "step").count(), 5);
    assert!(m.iter().any(|l| l["event"] == "eval"));
    assert_eq!(m.first().unwrap()["event"], "start");
    assert_eq!(m.last().unwrap()["event"], "end");
}

#[test]
fn a_seconds_budget_stops_on_the_clock() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path(), "b", Budget { tokens: None, seconds: Some(2.5) });
    // Each step takes half a clock second.
    let clock = ManualClock::new(0.5);
    let s = ncm_train::registry::run(&cfg, &RunOptions::default(), &clock).unwrap();
    assert_eq!(s.steps, 5);
    assert!((s.seconds - 2.5).abs() < 1e-9, "seconds are the step durations: {}", s.seconds);
}

#[test]
fn a_seconds_budget_counts_only_step_time() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path(), "c", Budget { tokens: None, seconds: Some(3.0) });
    let clock = ManualClock::new(1.0);
    let s = ncm_train::registry::run(&cfg, &RunOptions::default(), &clock).unwrap();
    assert_eq!(s.steps, 3);
    assert!((s.seconds - 3.0).abs() < 1e-9);
    // The schedule's progress followed the seconds: the last step ran at progress 2/3.
    let m = lines(&dir.path().join("c/metrics.jsonl"));
    let steps: Vec<_> = m.iter().filter(|l| l["event"] == "step").collect();
    assert!((steps[2]["progress"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-9);
}

/// A mode that implements every hook as a no-op.
struct Recording {
    calls: u32,
}

impl TrainMode<TokKind> for Recording {
    fn name(&self) -> &str {
        "recording"
    }

    fn transform_inputs(&mut self, _: &mut ModeCx<'_>, batch: Batch) -> Batch {
        self.calls += 1;
        batch
    }

    fn extra_loss(&mut self, _: &mut ModeCx<'_>, _: &Tensor<3>, _: &Batch) -> Option<Tensor<1>> {
        self.calls += 1;
        None
    }

    fn block_mask(&mut self, _: &mut ModeCx<'_>, _: &Batch) -> Option<BlockMask> {
        self.calls += 1;
        None
    }

    fn on_phase_switch(&mut self, _: &mut ModeCx<'_>) -> PhaseAction {
        self.calls += 1;
        PhaseAction::NONE
    }

    fn loss_override(&mut self, _: &mut ModeCx<'_>, _: &Tensor<3>, _: &Batch) -> Option<Tensor<1>> {
        self.calls += 1;
        None
    }
}

#[test]
fn a_noop_mode_leaves_the_loss_unchanged() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let plain = config(dir.path(), "plain", tokens(STEP_TOKENS * 4));
    let mut noop = config(dir.path(), "noop", tokens(STEP_TOKENS * 4));
    noop.mode.name = "noop".into();
    let a = ncm_train::registry::run(&plain, &RunOptions::default(), &SystemClock::new()).unwrap();
    let b = ncm_train::registry::run(&noop, &RunOptions::default(), &SystemClock::new()).unwrap();
    assert_eq!(losses(&dir.path().join("plain")), losses(&dir.path().join("noop")));
    assert_eq!(a.eval, b.eval);

    // A mode with every hook present, returning nothing, is called and changes nothing.
    let rec = config(dir.path(), "rec", tokens(STEP_TOKENS * 4));
    let mut t = Trainer::<TokKind>::new(&rec, &RunOptions::default()).unwrap();
    t.set_mode(Box::new(Recording { calls: 0 }));
    let c = t.run(&RunOptions::default(), &SystemClock::new()).unwrap();
    assert_eq!(losses(&dir.path().join("plain")), losses(&dir.path().join("rec")));
    assert_eq!(a.eval, c.eval);
}

#[test]
fn an_unknown_mode_is_refused_with_the_choices() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(dir.path(), "d", tokens(STEP_TOKENS));
    cfg.mode.name = "nosuch".into();
    let err = ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new())
        .unwrap_err()
        .to_string();
    assert!(err.contains("noop"), "{err}");
    let mut reg = ModeRegistry::<TokKind>::default();
    TokKind::register_modes(&mut reg);
    assert!(reg.names().contains(&"noop"));
}

#[test]
fn the_logged_loss_is_the_mean_over_the_micro_batches() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(dir.path(), "e", tokens(STEP_TOKENS * 2));
    cfg.schedule.warmup = 0.5; // learning rate 0 at progress 0: the first step leaves the weights
    let mut t = Trainer::<TokKind>::new(&cfg, &RunOptions::default()).unwrap();
    let logged = t.step(&SystemClock::new()).unwrap();
    let rows = t.corpus().read_train(cfg.seed, 0, 4).unwrap();
    let mut sum = 0.0;
    for pair in rows.chunks(2) {
        let batch = Batch::from_windows(pair, &burn::tensor::Device::flex(), 0, 0);
        let out = TokKind::forward(t.model(), &batch, None);
        let l: f32 = TokKind::loss(&out, &batch).into_scalar();
        sum += l as f64;
    }
    let direct = sum / 2.0;
    assert!((logged - direct).abs() < 1e-5, "logged {logged}, direct {direct}");
}

/// A mode that switches phase once, at its third step.
struct Switch;

impl TrainMode<TokKind> for Switch {
    fn name(&self) -> &str {
        "switch"
    }

    fn on_phase_switch(&mut self, cx: &mut ModeCx<'_>) -> PhaseAction {
        if cx.step == 3 { PhaseAction::RESET_BOTH } else { PhaseAction::NONE }
    }
}

#[test]
fn a_phase_switch_restarts_the_schedule_and_is_logged() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path(), "f", tokens(STEP_TOKENS * 8));
    let mut t = Trainer::<TokKind>::new(&cfg, &RunOptions::default()).unwrap();
    t.set_mode(Box::new(Switch));
    t.run(&RunOptions::default(), &SystemClock::new()).unwrap();
    let m = lines(&dir.path().join("f/metrics.jsonl"));
    let phase: Vec<_> = m.iter().filter(|l| l["event"] == "phase").collect();
    assert_eq!(phase.len(), 1);
    assert_eq!(phase[0]["step"], 3);
    // Warmup begins again: the rate at the switch step is 0.
    let steps: Vec<_> = m.iter().filter(|l| l["event"] == "step").collect();
    assert_eq!(steps[3]["lr"].as_f64().unwrap(), 0.0);
    assert!(steps[2]["lr"].as_f64().unwrap() > 0.0);
}

#[test]
fn loss_falls_on_learnable_data_and_best_is_kept() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(dir.path(), "g", tokens(STEP_TOKENS * 60));
    cfg.log.eval_every = 20;
    let s = ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new()).unwrap();
    let l = losses(&dir.path().join("g"));
    assert!(l.last().unwrap() < &(l[0] * 0.8), "{} -> {}", l[0], l.last().unwrap());
    assert!(dir.path().join("g/best/weights.burnpack").exists());
    assert!(dir.path().join("g/last/state.json").exists());
    assert!(s.best_eval.is_some());
}

#[test]
fn resume_reaches_the_same_final_loss_and_cursor() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let budget = tokens(STEP_TOKENS * 12);
    let whole = config(dir.path(), "whole", budget);
    let a = ncm_train::registry::run(&whole, &RunOptions::default(), &SystemClock::new()).unwrap();

    let split = config(dir.path(), "split", budget);
    let first = RunOptions { resume: false, stop_after_tokens: Some(STEP_TOKENS * 6) };
    let h = ncm_train::registry::run(&split, &first, &SystemClock::new()).unwrap();
    assert!(h.stopped_early);
    assert_eq!(h.steps, 6);
    let state: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("split/last/state.json")).unwrap())
            .unwrap();
    assert_eq!(state["cursor"], 6 * 4);
    assert_eq!(state["step"], 6);
    let b = ncm_train::registry::run(
        &split,
        &RunOptions { resume: true, stop_after_tokens: None },
        &SystemClock::new(),
    )
    .unwrap();
    assert_eq!(b.steps, 12);
    let (x, y) = (a.eval["overall"], b.eval["overall"]);
    assert!(((x - y) / x).abs() < 1e-5, "uninterrupted {x}, resumed {y}");
    // The step losses after the resume equal the uninterrupted run's.
    let whole_l = losses(&dir.path().join("whole"));
    let split_l = losses(&dir.path().join("split"));
    assert_eq!(split_l.len(), 12);
    for (u, v) in whole_l.iter().zip(&split_l) {
        assert!(((u - v) / u).abs() < 1e-5, "{u} vs {v}");
    }
}

#[test]
fn resume_refuses_a_checkpoint_of_another_run() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path(), "h", tokens(STEP_TOKENS * 2));
    ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new()).unwrap();
    let mut other = cfg.clone();
    other.seed += 1;
    let opts = RunOptions { resume: true, stop_after_tokens: None };
    assert!(Trainer::<TokKind>::new(&other, &opts).is_err());
    assert!(Trainer::<TokKind>::new(&cfg, &opts).is_ok());
}
