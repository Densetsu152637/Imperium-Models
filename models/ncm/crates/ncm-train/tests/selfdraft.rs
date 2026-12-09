//! Arm 8f's training side on the CPU backend with a tiny hybrid: the rollout file (determinism,
//! content, round trip), the adapter-only training kind (everything else bit-identical), the
//! checkpoint loads that must be refused, and the `self-draft` tool's files.

use std::path::Path;

use ncm_model::hybrid::{DecodeOptions, Hooks, HybridSession};
use ncm_model::{Config, NcmConfig, tiny_hybrid, tiny_v2};
use ncm_train::data::testing::{Source, write};
use ncm_train::drafting::{SelfDraftJob, load_model, rollouts, self_draft};
use ncm_train::eval::decode::SelfDraftConfig;
use ncm_train::kinds::hybrid::HybridTrain;
use ncm_train::kinds::selfdraft::SelfDraftKind;
use ncm_train::precision::flatten_floats;
use ncm_train::rollout::{RolloutReader, known_for};
use ncm_train::schedule::{Budget, SystemClock};
use ncm_train::{RunConfig, RunOptions, Trainer};

const SEQ: usize = 32;
const STEP: u64 = 2 * 2 * SEQ as u64;

/// The CPU device's random stream is process-wide: tests that build models take this lock.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn arch(rank: usize) -> NcmConfig {
    let mut cfg = tiny_hybrid(tiny_v2(2, 2, 4));
    cfg.hybrid.as_mut().unwrap().draft_rank = rank;
    cfg
}

fn config(root: &Path, kind: &str, rank: usize, name: &str, steps: u64) -> RunConfig {
    let dir = root.join("tokens");
    if !dir.exists() {
        write(
            &dir,
            &[Source { name: "web", phase: "main", train_tokens: 33 * 400, val_tokens: 33 * 80 }],
            256,
            33 * 400,
            true,
        );
    }
    let table: toml::Table = toml::from_str(&Config::Ncm(arch(rank)).to_toml()).unwrap();
    let mut cfg = RunConfig::parse(&format!(
        "kind = {kind:?}\nout_dir = {:?}\nseed = 3\n[budget]\n",
        root.join(name).to_string_lossy()
    ))
    .unwrap();
    cfg.arch = Some(table);
    cfg.budget = Budget { tokens: Some(STEP * steps), seconds: None };
    cfg.data.dir = dir;
    cfg.data.seq = SEQ;
    cfg.batch.micro_batch = 2;
    cfg.batch.accum = 2;
    cfg.precision.dtype = "f32".into();
    cfg.precision.checkpointing = false;
    cfg.schedule.peak = 3e-3;
    cfg.schedule.warmup = 0.0;
    cfg.schedule.decay = 0.0;
    cfg.log.log_every = 1;
    cfg.log.ckpt_every = 0;
    cfg.log.eval_every = 0;
    cfg.log.eval_windows = 8;
    cfg.data.heldout.slices.retain(|s| s.name == "overall");
    cfg.data.heldout.slices[0].windows = 8;
    cfg
}

/// A base checkpoint: a few steps of the hybrid kind without an adapter.
fn base_checkpoint(root: &Path) -> std::path::PathBuf {
    let cfg = config(root, "hybrid", 0, "base", 3);
    ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new()).unwrap();
    root.join("base/last")
}

fn bytes(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap()
}

/// The rollout file: deterministic, round-trips, block 0 is the true text, each block starts with
/// its known prefix of true tokens, and the rest is the autoregressive path's greedy decode.
#[test]
fn rollouts_are_deterministic_and_greedy() {
    let _s = serial();
    let dir = tempfile::tempdir().unwrap();
    let base = base_checkpoint(dir.path());
    let cfg = config(dir.path(), "hybrid", 0, "r", 1);
    let (a, b) = (dir.path().join("a.bin"), dir.path().join("b.bin"));
    rollouts(&cfg, &base, 0, 3, 7, &a).unwrap();
    rollouts(&cfg, &base, 0, 3, 7, &b).unwrap();
    assert_eq!(bytes(&a), bytes(&b), "the same inputs give the same file");
    let c = dir.path().join("c.bin");
    rollouts(&cfg, &base, 0, 3, 8, &c).unwrap();
    assert_ne!(bytes(&a), bytes(&c), "another draw seed changes the known prefixes");

    let mut reader = RolloutReader::open(&a).unwrap();
    assert_eq!((reader.header().first, reader.header().sequences), (0, 3));
    assert!(reader.read(3).is_err(), "a sequence outside the file is refused");
    let device = ncm_train::trainer::base_device(cfg.float_dtype().unwrap());
    let model = load_model(&cfg, &base, &device, Some(0)).unwrap();
    let corpus = ncm_train::data::Corpus::open(&cfg.data).unwrap();
    let l = model.config().block;
    for s in 0..3u64 {
        let rec = reader.read(s).unwrap();
        let window = corpus.read_train(cfg.seed, s, 1).unwrap().remove(0);
        let truth: Vec<u16> = window[..SEQ].to_vec();
        assert_eq!(rec.tokens.len(), SEQ);
        assert_eq!(&rec.tokens[..l], &truth[..l], "block 0 is the true text");
        for blk in 0..SEQ / l {
            let p = rec.known[blk] as usize;
            assert_eq!(p, known_for(7, s, blk, l));
            assert_eq!(&rec.tokens[blk * l..blk * l + p], &truth[blk * l..blk * l + p]);
        }
        // Block 2 independently: the AR path's greedy decode from the true text before it and
        // the known prefix.
        let blk = 2;
        let p = rec.known[blk] as usize;
        let mut session = HybridSession::new(&model, 2 * SEQ, &device);
        let prompt: Vec<i32> = truth[..blk * l + p].iter().map(|&t| i32::from(t)).collect();
        session.prefill(&model, &prompt);
        let opts = DecodeOptions { ar_only: true, ..DecodeOptions::default() };
        let (greedy, _) = session.generate_reply(&model, l - p, &opts, &mut Hooks::default());
        let got: Vec<i32> =
            rec.tokens[blk * l + p..(blk + 1) * l].iter().map(|&t| i32::from(t)).collect();
        assert_eq!(got, greedy, "sequence {s}: the rollout is the greedy decode");
    }
    // A truncated file is refused.
    let cut = dir.path().join("cut.bin");
    let all = bytes(&a);
    std::fs::write(&cut, &all[..all.len() - 3]).unwrap();
    assert!(RolloutReader::open(&cut).is_err());
}

/// Adapter-only training: after steps on the rollouts only the adapter's parameters moved
/// (every other weight and the EMA state are bit-identical), the losses are finite, and the
/// run's checkpoint loads where it should and is refused where it should not.
#[test]
fn adapter_training_moves_only_the_adapter_and_checkpoints_load_strictly() {
    let _s = serial();
    let dir = tempfile::tempdir().unwrap();
    let base = base_checkpoint(dir.path());
    let rollout_cfg = config(dir.path(), "hybrid", 0, "r", 1);
    let file = dir.path().join("rollouts.bin");
    rollouts(&rollout_cfg, &base, 0, 12, 1, &file).unwrap();

    let mut cfg = config(dir.path(), "selfdraft", 4, "draft", 6);
    cfg.mode.name = "rollouts".into();
    cfg.mode.params.insert("file".into(), file.to_string_lossy().to_string().into());
    cfg.kind_params.insert("base".into(), base.to_string_lossy().to_string().into());
    let mut t = Trainer::<SelfDraftKind>::new(&cfg, &RunOptions::default()).unwrap();
    let frozen = |m: &HybridTrain| (flatten_floats(&m.lm.clone().without_draft()), m.ema.flatten());
    let (others, ema) = frozen(t.weights());
    let all = flatten_floats(t.weights());
    assert!(t.weights().lm.has_draft() && t.weights().lm.draft_params() > 0);
    let mut losses = Vec::new();
    for _ in 0..6 {
        losses.push(t.step(&SystemClock::new()).unwrap());
    }
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    let (others_after, ema_after) = frozen(t.weights());
    assert!(others == others_after, "a frozen weight moved");
    assert!(ema == ema_after);
    assert!(all != flatten_floats(t.weights()), "the adapter did not move");
    t.save("last").unwrap();
    drop(t);

    // The base's weights are what the draft model's frozen part is (loaded, not re-drawn).
    let device = ncm_train::trainer::base_device(cfg.float_dtype().unwrap());
    let base_lm = load_model(&rollout_cfg, &base, &device, Some(0)).unwrap();
    assert!(flatten_floats(&base_lm) == others_after, "the frozen part is the base checkpoint");

    // Strict loads: rank 0 into rank 0 and rank 4 into rank 4 work; a mismatch is refused.
    let draft = dir.path().join("draft/last");
    assert!(load_model(&cfg, &draft, &device, None).is_ok());
    assert!(load_model(&rollout_cfg, &base, &device, None).is_ok());
    assert!(load_model(&cfg, &draft, &device, Some(0)).is_err(), "adapter checkpoint, plain model");
    assert!(load_model(&cfg, &base, &device, Some(4)).is_err(), "plain checkpoint, adapter model");
    assert!(load_model(&cfg, &draft, &device, Some(3)).is_err(), "another rank");

    // A wrong rollout file (another data seed) stops the run loudly rather than training on it.
    let mut other = cfg.clone();
    other.seed = 99;
    other.out_dir = dir.path().join("wrong");
    let wrong = std::panic::catch_unwind(|| {
        let mut t = Trainer::<SelfDraftKind>::new(&other, &RunOptions::default()).unwrap();
        t.step(&SystemClock::new()).unwrap()
    });
    assert!(wrong.is_err(), "a rollout file built for another data seed must not train");
}

/// The `self-draft` tool: writes the rounds file and the histogram file per slice, which parse
/// and agree with the report.
#[test]
fn self_draft_tool_writes_valid_files() {
    let _s = serial();
    let dir = tempfile::tempdir().unwrap();
    let base = base_checkpoint(dir.path());
    let rollout_cfg = config(dir.path(), "hybrid", 0, "r", 1);
    let file = dir.path().join("rollouts.bin");
    rollouts(&rollout_cfg, &base, 0, 4, 1, &file).unwrap();
    let mut cfg = config(dir.path(), "selfdraft", 4, "draft", 2);
    cfg.mode.name = "rollouts".into();
    cfg.mode.params.insert("file".into(), file.to_string_lossy().to_string().into());
    cfg.kind_params.insert("base".into(), base.to_string_lossy().to_string().into());
    ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new()).unwrap();

    let job = SelfDraftJob {
        slices: vec!["overall".into()],
        windows: 3,
        decode: SelfDraftConfig { prompt_blocks: 1, reply_blocks: 3, temperature: 0.0, seed: 1 },
        out_dir: dir.path().join("sd"),
    };
    let summary = self_draft(&cfg, &dir.path().join("draft/last"), &job).unwrap();
    let s = &summary["overall"];
    assert_eq!(s["blocks"], 9);
    let rounds: serde_json::Value =
        serde_json::from_slice(&bytes(&dir.path().join("sd/self-draft-overall.rounds.json")))
            .unwrap();
    let hist: serde_json::Value =
        serde_json::from_slice(&bytes(&dir.path().join("sd/self-draft-overall.histogram.json")))
            .unwrap();
    assert_eq!(rounds["block"], 8);
    assert_eq!(rounds["draft_rank"], 4);
    assert_eq!(rounds["rounds"].as_array().unwrap().len(), 9);
    assert_eq!(hist["first"].as_array().unwrap().len(), 9);
    assert!(hist.get("rounds").is_none() && hist.get("second").is_none());
    assert_eq!(rounds["first"], hist["first"]);
    // A model without the adapter is refused.
    let plain = config(dir.path(), "hybrid", 0, "r", 1);
    assert!(self_draft(&plain, &base, &job).is_err());
}
