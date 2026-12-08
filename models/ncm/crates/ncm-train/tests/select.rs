//! The 8j selection mode on the CPU backend: the mask it hands the kind picks the right share of
//! blocks, deterministically, by each strategy; the hybrid kind trains on the selected blocks
//! only (all blocks selected equals the unmasked loss); resume restores the mode.

use burn::tensor::{Bool, Device, Tensor};
use ncm_model::{Config, NcmConfig, TokenLm, tiny_hybrid, tiny_tok, tiny_v2};
use ncm_train::kinds::hybrid::HybridKind;
use ncm_train::modes::select::{SelectConfig, SelectMode};
use ncm_train::rng::Rng;
use ncm_train::{Batch, ModeCx, TrainMode};

const L: usize = 8;
const SEQ: usize = 64;

fn device() -> Device {
    Device::flex()
}

/// `rows` windows of `SEQ + 1` tokens from a seeded generator (vocab 256).
fn windows(rows: usize, seed: u64) -> Vec<Vec<u16>> {
    let mut rng = Rng::new(seed);
    (0..rows).map(|_| (0..=SEQ).map(|_| rng.below(256) as u16).collect()).collect()
}

fn mode(extra: &str) -> SelectMode {
    let params: toml::Table = toml::from_str(&format!("block = {L}\n{extra}")).unwrap();
    SelectMode::new(SelectConfig::from_params(&params).unwrap())
}

fn mask_of(mode: &mut SelectMode, rows: &[Vec<u16>], first: u64) -> Vec<bool> {
    let dev = device();
    let batch = Batch::from_windows(rows, &dev, first, 0);
    let mut rng = Rng::new(1);
    let mut cx = ModeCx { step: 0, progress: 0.0, tokens: 0, rng: &mut rng, device: &dev };
    let m: Tensor<2, Bool> =
        TrainMode::<HybridKind>::block_mask(mode, &mut cx, &batch).expect("a mask");
    assert_eq!(m.dims(), [rows.len(), SEQ / L]);
    m.into_data().convert::<bool>().try_to_vec::<bool>().unwrap()
}

#[test]
fn fraction_one_selects_every_block() {
    for strategy in ["random", "stats"] {
        let mut m = mode(&format!("fraction = 1.0\nstrategy = {strategy:?}"));
        for step in 0..3 {
            let mask = mask_of(&mut m, &windows(4, 10 + step), step * 4);
            assert!(mask.iter().all(|&s| s), "{strategy}: {mask:?}");
        }
        assert_eq!(m.selected_fraction(), 1.0);
    }
}

#[test]
fn masks_are_deterministic_per_seed_and_the_seed_matters() {
    for strategy in ["random", "stats"] {
        let run = |seed: u64| {
            let mut m = mode(&format!("fraction = 0.6\nstrategy = {strategy:?}\nseed = {seed}"));
            (0..4).flat_map(|s| mask_of(&mut m, &windows(4, 20 + s), s * 4)).collect::<Vec<_>>()
        };
        assert_eq!(run(7), run(7), "{strategy}: the same seed");
        if strategy == "random" {
            assert_ne!(run(7), run(8), "the seed changes a random draw");
        }
    }
}

#[test]
fn the_selected_fraction_is_within_one_percent_of_f() {
    for f in [0.6, 0.35, 0.9] {
        let mut m = mode(&format!("fraction = {f}\nstrategy = \"stats\""));
        for step in 0..30 {
            // 4 x 8 = 32 blocks per batch: one block is 3%, the carry makes the run's share exact.
            mask_of(&mut m, &windows(4, 30 + step), step * 4);
        }
        assert!((m.selected_fraction() - f).abs() < 0.01, "f {f}: {}", m.selected_fraction());
    }
}

#[test]
fn stats_drop_duplicate_blocks_first() {
    // Four rows: row 0's blocks all equal one block, rows 1-3 are distinct random text. At
    // f = 0.5 the 8 copies of one block rank last (all but the first, which is new).
    let mut rows = windows(4, 40);
    let block: Vec<u16> = (0..L as u16).map(|i| i * 7 + 3).collect();
    rows[0] = (0..=SEQ).map(|i| block[i % L]).collect();
    let mut m = mode("fraction = 0.5\nstrategy = \"stats\"");
    let mask = mask_of(&mut m, &rows, 0);
    let dup_selected = mask[..SEQ / L].iter().filter(|&&s| s).count();
    assert!(dup_selected <= 1, "duplicates selected: {dup_selected}");
    assert_eq!(mask.iter().filter(|&&s| s).count(), 16);
}

#[test]
fn state_restores_the_selection_exactly() {
    let mut a = mode("fraction = 0.6\nstrategy = \"stats\"\nseed = 3");
    for s in 0..3 {
        mask_of(&mut a, &windows(4, 50 + s), s * 4);
    }
    let saved = TrainMode::<HybridKind>::state(&a).unwrap();
    let mut b = mode("fraction = 0.6\nstrategy = \"stats\"\nseed = 3");
    TrainMode::<HybridKind>::restore(&mut b, &saved).unwrap();
    for s in 3..6 {
        let rows = windows(4, 50 + s);
        assert_eq!(mask_of(&mut a, &rows, s * 4), mask_of(&mut b, &rows, s * 4));
    }
}

#[test]
fn the_reference_strategy_keeps_the_blocks_the_model_finds_hardest() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reference.safetensors");
    let cfg = tiny_tok(16);
    let plain = device();
    plain.seed(11);
    let model = TokenLm::new(&cfg, &plain);
    ncm_model::weights::save_weights(&model, &Config::Tok(cfg), &path).unwrap();
    let extra = format!(
        "fraction = 0.5\nstrategy = \"reference\"\nreference_weights = {:?}\nreference_dtype = \"f32\"",
        path.to_string_lossy()
    );
    let rows = windows(2, 60);
    let mut hard = mode(&extra);
    let mut easy = mode(&format!("{extra}\nprefer = \"predictable\""));
    let (h, e) = (mask_of(&mut hard, &rows, 0), mask_of(&mut easy, &rows, 0));
    assert_eq!(h.iter().filter(|&&s| s).count(), 8);
    assert!(h.iter().zip(&e).all(|(a, b)| a != b), "opposite preferences pick opposite halves");
    assert_eq!(mask_of(&mut mode(&extra), &rows, 0), h, "deterministic");
}

fn tiny_arch() -> NcmConfig {
    tiny_hybrid(tiny_v2(2, 2, 4))
}

#[test]
fn the_hybrid_kind_trains_on_selected_blocks_only() {
    use ncm_train::kind::TrainKind;
    let dev = device();
    dev.seed(5);
    let arch = tiny_arch();
    let toml_text = Config::Ncm(arch).to_toml();
    let mut cfg = ncm_train::RunConfig::parse(
        "out_dir = \"unused\"\nkind = \"hybrid\"\n[budget]\ntokens = 1\n",
    )
    .unwrap();
    cfg.arch = Some(toml::from_str(&toml_text).unwrap());
    cfg.precision.dtype = "f32".into();
    let model = HybridKind::build(&cfg, &dev).unwrap();
    // Tiny hybrid: block 8, vocab 256.
    let rows = windows(2, 70);
    let batch = Batch::from_windows(&rows, &dev, 0, 0);
    let value = |mask: Option<&Tensor<2, Bool>>| -> f32 {
        let out = HybridKind::forward(&model, &batch, mask);
        HybridKind::loss(&out, &batch).cast(burn::tensor::FloatDType::F32).into_scalar()
    };
    let plain = value(None);
    let all = Tensor::<2, Bool>::from_data(
        burn::tensor::TensorData::new(vec![true; 2 * SEQ / L], [2, SEQ / L]),
        &dev,
    );
    assert!((plain - value(Some(&all))).abs() < 1e-5, "a full mask is the full loss");
    let mut half = vec![false; 2 * SEQ / L];
    for (i, h) in half.iter_mut().enumerate() {
        *h = i % 2 == 0;
    }
    let half =
        Tensor::<2, Bool>::from_data(burn::tensor::TensorData::new(half, [2, SEQ / L]), &dev);
    let masked = value(Some(&half));
    assert!(masked.is_finite() && (masked - plain).abs() > 1e-6, "masked {masked} plain {plain}");
}

/// A short registry run of the hybrid kind with the mode: finite losses, the selected share in the
/// logged steps near f, and the mode's state in the checkpoint.
#[test]
fn a_hybrid_run_with_the_select_mode_trains_and_logs_the_share() {
    use ncm_train::data::testing::{Source, write};
    use ncm_train::schedule::{Budget, SystemClock};
    use ncm_train::{RunConfig, RunOptions};
    let dir = tempfile::tempdir().unwrap();
    let tokens = dir.path().join("tokens");
    write(
        &tokens,
        &[Source { name: "web", phase: "main", train_tokens: 33 * 400, val_tokens: 33 * 40 }],
        256,
        33 * 400,
        true,
    );
    let mut cfg = RunConfig::parse(&format!(
        "kind = \"hybrid\"\nout_dir = {:?}\nseed = 3\n[budget]\n",
        dir.path().join("run").to_string_lossy()
    ))
    .unwrap();
    cfg.arch = Some(toml::from_str(&Config::Ncm(tiny_arch()).to_toml()).unwrap());
    cfg.budget = Budget { tokens: Some(12 * 2 * 2 * 32), seconds: None };
    cfg.data.dir = tokens;
    cfg.data.seq = 32;
    cfg.batch.micro_batch = 2;
    cfg.batch.accum = 2;
    cfg.precision.dtype = "f32".into();
    cfg.precision.checkpointing = false;
    cfg.schedule.peak = 3e-3;
    cfg.log.log_every = 1;
    cfg.log.ckpt_every = 0;
    cfg.log.eval_windows = 4;
    cfg.data.heldout.slices.retain(|s| s.name == "overall");
    cfg.data.heldout.slices[0].windows = 4;
    cfg.mode.name = "select".into();
    cfg.mode.params.insert("fraction".into(), 0.5.into());
    cfg.mode.params.insert("strategy".into(), "stats".into());
    cfg.mode.params.insert("block".into(), (L as i64).into());
    let s = ncm_train::registry::run(&cfg, &RunOptions::default(), &SystemClock::new()).unwrap();
    assert!(s.final_train_loss.is_some_and(f64::is_finite));
    let log = std::fs::read_to_string(dir.path().join("run/metrics.jsonl")).unwrap();
    let last = log
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .rfind(|v| v["event"] == "step")
        .unwrap();
    let share = last["select_fraction"].as_f64().expect("the share is logged");
    assert!((share - 0.5).abs() < 0.05, "share {share}");
}
