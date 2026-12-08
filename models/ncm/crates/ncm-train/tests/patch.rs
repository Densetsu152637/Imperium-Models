//! The 8e patch mode on the CPU backend with tiny models: the patch input path and the
//! next-patch loss against hand maths, K = 1 equal to the token level, the phase switch (weights
//! untouched, optimiser fresh, schedule restarted), the metrics fields, and the hybrid's
//! encoder-input path.

use std::path::Path;

use burn::module::Module;
use burn::tensor::{Device, Distribution, Int, Tensor, TensorData};
use ncm_model::{
    Config, NcmConfig, TokenLm, next_patch_loss, next_token_loss, tiny_hybrid, tiny_tok, tiny_v2,
};
use ncm_train::data::testing::{Source, write};
use ncm_train::kind::TrainKind;
use ncm_train::kinds::tok::TokKind;
use ncm_train::mode::{Batch, TrainMode};
use ncm_train::modes::patch::PatchMode;
use ncm_train::precision::flatten_floats;
use ncm_train::schedule::{Budget, SystemClock};
use ncm_train::{RunConfig, RunOptions, Trainer};

/// The device's random generator is process-wide: tests that need the same weights twice run one
/// at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn scalar(t: Tensor<1>) -> f32 {
    t.into_scalar()
}

fn ints(rows: &[Vec<i32>], device: &Device) -> Tensor<2, Int> {
    let (b, n) = (rows.len(), rows[0].len());
    let flat: Vec<i32> = rows.iter().flatten().copied().collect();
    Tensor::from_data(TensorData::new(flat, [b, n]), device)
}

/// The next-patch loss against a loop over the definition.
#[test]
fn the_next_patch_loss_matches_the_definition() {
    let device = Device::flex();
    let (b, n, v) = (2usize, 11usize, 7usize);
    let stream: Vec<Vec<i32>> =
        (0..b).map(|r| (0..=n).map(|i| ((i * 5 + r * 3 + i / 2) % v) as i32).collect()).collect();
    let input = ints(&stream.iter().map(|s| s[..n].to_vec()).collect::<Vec<_>>(), &device);
    let target = ints(&stream.iter().map(|s| s[1..].to_vec()).collect::<Vec<_>>(), &device);
    for k in [1usize, 2, 3] {
        let patches = n / k;
        let logits = Tensor::<3>::random([b, patches, v], Distribution::Normal(0.0, 2.0), &device);
        let got = scalar(next_patch_loss(logits.clone(), input.clone(), target.clone(), k));
        let host: Vec<f32> = logits.into_data().convert::<f32>().try_to_vec().unwrap();
        // Patch p scores tokens (p + 1)k..(p + 2)k of the stream; the last patches without a
        // complete next patch are skipped.
        let (mut sum, mut count) = (0.0f64, 0usize);
        for (r, s) in stream.iter().enumerate() {
            for p in 0..patches {
                if (p + 2) * k > n + 1 {
                    continue;
                }
                let row = &host[(r * patches + p) * v..][..v];
                let lse = row.iter().map(|x| (*x as f64).exp()).sum::<f64>().ln();
                for j in 0..k {
                    let t = s[(p + 1) * k + j] as usize;
                    sum += lse - row[t] as f64;
                    count += 1;
                }
            }
        }
        let want = (sum / count as f64) as f32;
        assert!((got - want).abs() < 1e-5, "k = {k}: {got} vs {want}");
    }
    // K = 1 is the token-level loss.
    let logits = Tensor::<3>::random([b, n, v], Distribution::Normal(0.0, 2.0), &device);
    let a = scalar(next_patch_loss(logits.clone(), input.clone(), target.clone(), 1));
    let t = scalar(next_token_loss(logits, target));
    assert!((a - t).abs() < 1e-6, "k = 1: {a} vs {t}");
}

/// The patch input is the mean of each group; K = 1 is the plain forward.
#[test]
fn the_patch_forward_averages_groups_and_k1_is_the_plain_forward() {
    let _s = serial();
    let device = Device::flex();
    device.seed(1);
    let model = TokenLm::new(&tiny_tok(8), &device);
    let rows: Vec<Vec<i32>> = (0..2).map(|r| (0..12).map(|i| (i * 3 + r) % 50).collect()).collect();
    let tokens = ints(&rows, &device);
    let plain = model.forward(tokens.clone(), None);
    let one = model.forward_patched(tokens.clone(), 1);
    let diff: f32 = (plain - one).abs().max().into_scalar();
    assert!(diff < 1e-6, "k = 1 differs from the plain forward by {diff}");

    let emb = model.patched_embeddings(tokens.clone(), 3);
    assert_eq!(emb.dims()[1], 4);
    let singles = model.patched_embeddings(tokens, 1);
    let want = (singles.clone().narrow(1, 3, 1)
        + singles.clone().narrow(1, 4, 1)
        + singles.narrow(1, 5, 1))
        / 3.0;
    let diff: f32 = (emb.narrow(1, 1, 1) - want).abs().max().into_scalar();
    assert!(diff < 1e-6, "patch 1 is not the mean of tokens 3..6: {diff}");
}

const SEQ: usize = 16;
const STEP_TOKENS: u64 = 2 * 2 * SEQ as u64;

fn shards(dir: &Path) {
    write(
        dir,
        &[Source { name: "web", phase: "main", train_tokens: 17 * 600, val_tokens: 17 * 40 }],
        256,
        17 * 200,
        true,
    );
}

fn tok_config(root: &Path, name: &str, steps: u64) -> RunConfig {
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
    cfg.budget = Budget { tokens: Some(STEP_TOKENS * steps), seconds: None };
    cfg.data.dir = tokens;
    cfg.data.seq = SEQ;
    cfg.precision.dtype = "f32".into();
    cfg.precision.checkpointing = false;
    cfg.batch.micro_batch = 2;
    cfg.batch.accum = 2;
    cfg.schedule.peak = 3e-3;
    cfg.schedule.warmup = 0.25;
    cfg.schedule.decay = 0.0;
    cfg.log.log_every = 1;
    cfg.log.ckpt_every = 0;
    cfg.log.eval_windows = 8;
    cfg.data.heldout.slices.retain(|s| s.name == "overall");
    cfg.data.heldout.slices[0].windows = 8;
    cfg
}

fn events(dir: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(dir.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// The switch at share 0.5 of 8 steps: the phase event resets both; the weights are the ones
/// the patch phase ended with (the switch step's loss is the token-level loss of exactly those
/// weights); the optimiser is fresh (a fresh AdamW's first update moves each weight by about
/// the learning rate); the schedule restarts (warmup begins again); step lines carry the phase
/// and tokens per second.
#[test]
fn the_switch_keeps_the_weights_and_resets_the_optimiser_and_schedule() {
    let _s = serial();
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = tok_config(dir.path(), "switch", 8);
    cfg.schedule.warmup = 0.0;
    cfg.mode.name = "patch".into();
    cfg.mode.params.insert("k".into(), 2.into());
    cfg.mode.params.insert("share".into(), 0.5.into());
    let mut t = Trainer::<TokKind>::new(&cfg, &RunOptions::default()).unwrap();
    let rows = t.corpus().read_train(cfg.seed, 0, 2).unwrap();
    let clock = SystemClock::new();
    let mut losses = Vec::new();
    let (mut before, mut after) = (Vec::new(), Vec::new());
    let mut want = 0.0;
    for step in 0..8 {
        if step == 4 {
            before = flatten_floats(t.weights());
            // The token-level loss of the weights the switch step starts from.
            let batch = Batch::from_windows(&rows, &Device::flex(), 0, 0);
            let out = TokKind::forward(&t.model().valid(), &batch, None);
            want = scalar(TokKind::loss(&out, &batch)) as f64;
        }
        losses.push(t.step_fixed(&clock, &rows).unwrap());
        if step == 4 {
            after = flatten_floats(t.weights());
        }
    }
    assert!((losses[4] - want).abs() < 1e-5, "switch-step loss {} vs {want}", losses[4]);
    // A fresh AdamW's first update moves each weight with a gradient by about lr (m / sqrt(v)
    // is +-1 at step 1); an optimiser that had trained for four steps on the patch loss would
    // not. The learning rate is constant here (no warmup, no decay).
    let m = events(&dir.path().join("switch"));
    let steps: Vec<_> = m.iter().filter(|l| l["event"] == "step").collect();
    let lr = steps[4]["lr"].as_f64().unwrap();
    let mut moves: Vec<f32> =
        before.iter().zip(&after).map(|(a, b)| (a - b).abs()).filter(|d| *d > 0.0).collect();
    moves.sort_by(|a, b| a.total_cmp(b));
    let median = moves[moves.len() / 2] as f64;
    assert!(
        (0.9 * lr..1.1 * lr).contains(&median),
        "a fresh optimiser moves weights by about lr = {lr}, median move {median}"
    );
    let phases: Vec<_> = m.iter().filter(|l| l["event"] == "phase").collect();
    assert_eq!(phases.len(), 1, "one switch");
    assert_eq!(phases[0]["step"], 4);
    assert_eq!(phases[0]["reset_optimiser"], true);
    assert_eq!(phases[0]["restart_schedule"], true);
    for (i, s) in steps.iter().enumerate() {
        assert_eq!(s["phase"], if i < 4 { "patch" } else { "token" });
        assert_eq!(s["patch_k"], if i < 4 { 2 } else { 1 });
        assert!(s["tok_s"].as_f64().unwrap() > 0.0);
    }
}

/// A resumed run knows the switch happened.
#[test]
fn the_mode_state_survives_a_checkpoint() {
    let mut mode = PatchMode::new(4, 0.5).unwrap();
    assert_eq!(mode.current_k(), 4);
    let mut other = PatchMode::new(4, 0.5).unwrap();
    TrainMode::<TokKind>::restore(&mut other, &serde_json::json!({"switched": true})).unwrap();
    assert_eq!(other.current_k(), 1);
    assert!(TrainMode::<TokKind>::restore(&mut mode, &serde_json::json!({})).is_err());
    assert!(PatchMode::new(0, 0.5).is_err());
    assert!(PatchMode::new(4, 1.5).is_err());
}

fn hybrid_config(root: &Path, name: &str, mode: Option<(i64, f64)>) -> RunConfig {
    let mut cfg = tok_config(root, name, 6);
    cfg.kind = "hybrid".into();
    cfg.data.seq = 32;
    cfg.budget = Budget { tokens: Some(2 * 2 * 32 * 6), seconds: None };
    let arch: NcmConfig = tiny_hybrid(tiny_v2(2, 2, 4));
    cfg.arch = Some(toml::from_str(&Config::Ncm(arch).to_toml()).unwrap());
    cfg.data.dir = root.join("tokens-h");
    if !cfg.data.dir.exists() {
        write(
            &cfg.data.dir,
            &[Source { name: "web", phase: "main", train_tokens: 33 * 400, val_tokens: 33 * 40 }],
            256,
            33 * 400,
            true,
        );
    }
    cfg.schedule.warmup = 0.0;
    if let Some((k, share)) = mode {
        cfg.mode.name = "patch".into();
        cfg.mode.params.insert("k".into(), k.into());
        cfg.mode.params.insert("share".into(), share.into());
    }
    cfg
}

/// The hybrid's patch phase: K = 1 reproduces the plain run's losses, K = 2 changes them (the
/// encoder reads averages), every loss is finite, and the run crosses the switch.
#[test]
fn the_hybrid_patch_phase_reaches_the_encoder_input() {
    let _s = serial();
    let dir = tempfile::tempdir().unwrap();
    let losses = |name: &str, mode| {
        let cfg = hybrid_config(dir.path(), name, mode);
        ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new()).unwrap();
        events(&dir.path().join(name))
            .iter()
            .filter(|l| l["event"] == "step")
            .map(|l| l["loss"].as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let plain = losses("plain", None);
    let k1 = losses("k1", Some((1, 0.5)));
    let k2 = losses("k2", Some((2, 0.5)));
    assert!(plain.iter().chain(&k1).chain(&k2).all(|l| l.is_finite()));
    for (a, b) in plain.iter().zip(&k1) {
        assert!((a - b).abs() < 1e-5, "k = 1 differs from the plain hybrid: {a} vs {b}");
    }
    // The first step is in the patch phase and differs; the switch resets the optimiser, so the
    // runs differ afterwards as well.
    assert!((plain[0] - k2[0]).abs() > 1e-6, "patch averaging changed nothing: {plain:?} {k2:?}");
}
