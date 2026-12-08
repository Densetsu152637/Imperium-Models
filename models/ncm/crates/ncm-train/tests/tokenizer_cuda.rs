//! The tokenizer pilot's smoke run (plan node N3): a short run (about 1.5M tokens) of the block
//! VQ-VAE at stage 3a's shape reports every step 7 metric (token accuracy, exact-block rate,
//! codebook use per level; overall and on the code and JSON slices), reaches a modest accuracy
//! floor (0.25: a regression guard for a broken pipeline, not step 7's pass mark), and its
//! frozen export reloads with the same codes and latents, decoder logits within 1e-3 of the
//! row's scale, and the same token wherever the top-2 logit margin is clear (a near-tie flips on
//! float noise). The 10M-token run is the same body behind `#[ignore]` (`-- --ignored`); it reached
//! 0.668 token accuracy, far from step 7's 0.90 mark, so its floor is 0.60.
//!
//! Runs on the stage 2 shards when they are at `NCM_TOKENS_DIR` (default: the Imperium-Models
//! checkout's `models/ncm/data/tokens`); otherwise on synthetic shards of the same vocabulary and
//! source names. `NCM_PILOT_TOKENS` overrides the budget.
//!
//! `cargo test -p ncm-train --features cuda,train --test tokenizer_cuda -- --nocapture`
//! (add `--release` for speed; GPU runs only when the owner has re-enabled them)

#![cfg(all(feature = "cuda", feature = "train"))]

use std::path::{Path, PathBuf};

use burn::module::Module;
use burn::tensor::FloatDType;
use ncm_train::data::testing::{Source, write};
use ncm_train::schedule::{Budget, SystemClock};
use ncm_train::tokpilot::{self, PilotConfig, PilotModel};

const SEQ: usize = 512;
/// The smoke run's token budget; the acceptance run uses `ACCEPTANCE`.
const SMOKE: u64 = 1_500_000;
const ACCEPTANCE: u64 = 10_000_000;
/// Token-accuracy floors: a regression guard at the smoke budget, and what the 10M run reached
/// (0.668) less a margin.
const SMOKE_FLOOR: f64 = 0.25;
const ACCEPTANCE_FLOOR: f64 = 0.60;
const HYBRID: &str = include_str!("../../../configs/ncm-250m-hybrid.toml");

fn tokens_dir(scratch: &Path) -> PathBuf {
    let dir = std::env::var_os("NCM_TOKENS_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("D:/Git Repositories/Imperium-Models/models/ncm/data/tokens")
    });
    if dir.join("index.json").exists() {
        return dir;
    }
    let synthetic = scratch.join("tokens");
    let source =
        |name| Source { name, phase: "main", train_tokens: 4_000_000, val_tokens: 400_000 };
    write(
        &synthetic,
        &[source("fineweb-edu"), source("stack-edu"), source("nemotron-tools")],
        32_000,
        1 << 20,
        true,
    );
    synthetic
}

fn config(scratch: &Path, budget: u64) -> PilotConfig {
    let mut cfg = PilotConfig::parse(&format!(
        "out_dir = {:?}\nseed = 3\n[budget]\n",
        scratch.join("pilot").to_string_lossy()
    ))
    .unwrap();
    let mut arch: toml::Table = toml::from_str(HYBRID).unwrap();
    // The pilot's tuned recipe (docs/tokenizer-pilot.md): a faster EMA and less nested dropout
    // than the design's 0.99 and 0.5, which learn much more slowly per step.
    let hybrid = arch.get_mut("hybrid").and_then(|h| h.as_table_mut()).unwrap();
    hybrid.insert("ema_decay".into(), 0.95.into());
    hybrid.insert("nested_dropout".into(), 0.25.into());
    cfg.arch = Some(arch);
    cfg.budget = Budget {
        tokens: std::env::var("NCM_PILOT_TOKENS").ok().map_or(Some(budget), |v| v.parse().ok()),
        seconds: None,
    };
    if let Some(out) = std::env::var_os("NCM_PILOT_OUT") {
        cfg.out_dir = PathBuf::from(out);
    }
    cfg.data.dir = tokens_dir(scratch);
    cfg.data.seq = SEQ;
    cfg.batch.sequences =
        std::env::var("NCM_PILOT_SEQS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    cfg.schedule.peak =
        std::env::var("NCM_PILOT_LR").ok().and_then(|v| v.parse().ok()).unwrap_or(1e-3);
    cfg.log.log_every = 20;
    // Larger slices than the defaults, so codebook use reads on thousands of blocks.
    for s in &mut cfg.data.heldout.slices {
        s.windows = match s.name.as_str() {
            "overall" => 256,
            "code" | "json" => 128,
            _ => s.windows,
        };
    }
    cfg
}

/// The tests of this file run one at a time, so `cargo test` never has two GPU jobs in flight.
fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn a_short_pilot_reports_every_metric_and_exports_a_faithful_tokenizer() {
    let _gpu = gpu_serial();
    pilot(SMOKE, SMOKE_FLOOR);
}

/// Opt-in (`-- --ignored`): the 10M-token run, which needs 0.60 token accuracy.
#[test]
#[ignore = "the 10M-token acceptance run; opt in with --ignored"]
fn a_10m_token_pilot_reaches_its_accuracy_floor() {
    let _gpu = gpu_serial();
    pilot(ACCEPTANCE, ACCEPTANCE_FLOOR);
}

fn pilot(budget: u64, floor: f64) {
    let scratch = tempfile::tempdir().unwrap();
    let cfg = config(scratch.path(), budget);
    let (trained, summary) = tokpilot::run_keeping(&cfg, &SystemClock::new()).unwrap();
    assert!(summary.tokens >= cfg.budget.tokens.unwrap());

    for name in ["overall", "code", "json"] {
        let r = summary.slices.get(name).unwrap_or_else(|| panic!("no report for {name}"));
        println!(
            "{name}: {} blocks, token accuracy {:.4}, exact blocks {:.4}",
            r.blocks, r.token_accuracy, r.exact_block_rate
        );
        for c in &r.codebooks {
            println!(
                "  level {} ({} codes/block): used {}/{} ({:.3}), perplexity {:.3}",
                c.level,
                c.codes_per_block,
                c.used,
                c.entries,
                c.use_fraction,
                c.perplexity_fraction
            );
        }
        assert_eq!(r.codebooks.len(), 8, "one codebook report per level");
        assert!(r.blocks > 0 && (0.0..=1.0).contains(&r.exact_block_rate));
        assert!(r.codebooks.iter().all(|c| c.used > 0 && c.perplexity_fraction > 0.0));
    }
    let overall = &summary.slices["overall"];
    assert!(
        overall.token_accuracy >= floor,
        "token accuracy {} under {floor}",
        overall.token_accuracy
    );

    // The report file is what step 7 reads.
    let report = std::fs::read_to_string(cfg.out_dir.join(tokpilot::REPORT_FILE)).unwrap();
    assert!(report.contains("exact_block_rate") && report.contains("perplexity_fraction"));

    // The export reloads with identical reconstructions on blocks of the code slice.
    let device = burn::tensor::Device::cuda(0);
    let (reloaded, arch) = tokpilot::load_pilot(&summary.export, &device, FloatDType::F32).unwrap();
    assert_eq!(arch.hybrid.as_ref().unwrap().levels, vec![1, 2, 4, 8, 12, 16, 24, 32]);
    let corpus = ncm_train::data::Corpus::open(&cfg.data).unwrap();
    let held = ncm_train::data::HeldOut::build(&corpus, &cfg.data.heldout);
    let slice = held.slice("code").unwrap();
    let rows = corpus.read_windows(&slice.windows[..4]).unwrap();
    let ints = |t: burn::tensor::Tensor<2, burn::tensor::Int>| {
        t.into_data().convert::<i64>().try_to_vec::<i64>().unwrap()
    };
    let floats =
        |t: burn::tensor::Tensor<3>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    // Both sides run on the plain backend (the trained model is autodiff), so the kernels match.
    let trained = trained.valid();
    let plain = device.clone().without_autodiff();
    let blocks = tokpilot::eval::blocks_of(&rows, SEQ, 32, &plain);
    // Codes and latents are exact; the decoder's logits agree within a small relative tolerance;
    // the drafted tokens are identical wherever the top-2 logit margin exceeds that noise (a
    // barely trained decoder has near-tied logits, so argmax may flip on float noise).
    let run = |m: &PilotModel| {
        let tok = m.tokenizer();
        let codes = tok.encode(blocks.clone());
        let zhat = tok.reconstruct(codes.clone());
        let logits = tok.decode(zhat.clone(), m.embedding());
        (ints(codes), floats(zhat), floats(logits))
    };
    let (codes_a, za, la) = run(&trained);
    let (codes_b, zb, lb) = run(&reloaded);
    assert_eq!(codes_a, codes_b, "the same codes");
    assert!(za.iter().zip(&zb).all(|(a, b)| a == b), "bit-identical reconstructed latents");
    let vocab = arch.vocab_size;
    let (mut compared, mut skipped) = (0usize, 0usize);
    for (ra, rb) in la.chunks(vocab).zip(lb.chunks(vocab)) {
        let scale = ra.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
        assert!(
            ra.iter().zip(rb).all(|(a, b)| (a - b).abs() <= 1e-3 * scale),
            "decoder logits differ beyond tolerance"
        );
        let top = |r: &[f32]| {
            let (mut i1, mut v1, mut v2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for (i, &v) in r.iter().enumerate() {
                if v > v1 {
                    (i1, v2, v1) = (i, v1, v);
                } else if v > v2 {
                    v2 = v;
                }
            }
            (i1, v1 - v2)
        };
        let ((ia, margin), (ib, _)) = (top(ra), top(rb));
        if margin > 4e-3 * scale {
            assert_eq!(ia, ib, "the same reconstructed token where the margin is clear");
            compared += 1;
        } else {
            skipped += 1;
        }
    }
    println!("faithfulness: {compared} positions compared by token, {skipped} near-tied skipped");

    // The scores recomputed from the file equal the report's.
    let again =
        tokpilot::evaluate_slice(&reloaded, &corpus, slice, 0, 32, &device).unwrap().unwrap();
    assert_eq!(&again, &summary.slices["code"]);
}
