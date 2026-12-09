//! The tokenizer pilot end to end on the CPU backend, on a tiny model and synthetic shards: it
//! trains, reports every metric per slice, exports, and the export reloads with bit-identical
//! codes, reconstructed latents and tokens. (The 250M-shape smoke run is `tokenizer_cuda`.)
//!
//! `cargo test -p ncm-train --test tokpilot_cpu`

#![cfg(not(feature = "cuda"))]

use burn::tensor::{Device, FloatDType};
use ncm_model::{Config, tiny_hybrid, tiny_v2};
use ncm_train::data::testing::{Source, write};
use ncm_train::data::{Corpus, HeldOut};
use ncm_train::schedule::{Budget, ManualClock};
use ncm_train::tokpilot::{self, PilotConfig};

fn config(scratch: &std::path::Path) -> PilotConfig {
    let arch = tiny_hybrid(tiny_v2(2, 2, 4));
    let source = |name| Source { name, phase: "main", train_tokens: 40_000, val_tokens: 8_000 };
    write(
        &scratch.join("tokens"),
        &[source("fineweb-edu"), source("stack-edu"), source("nemotron-tools")],
        arch.vocab_size as u64,
        1 << 16,
        true,
    );
    let mut cfg = PilotConfig::parse(&format!(
        "out_dir = {:?}\nseed = 5\n[budget]\n",
        scratch.join("pilot").to_string_lossy()
    ))
    .unwrap();
    cfg.arch = Some(toml::from_str(&Config::Ncm(arch).to_toml()).unwrap());
    cfg.budget = Budget { tokens: Some(16 * 8 * 30), seconds: None };
    cfg.data.dir = scratch.join("tokens");
    cfg.data.seq = 16;
    cfg.batch.sequences = 8;
    cfg.schedule.peak = 3e-3;
    cfg.revive.every = 5;
    cfg.revive.below = 0.5;
    cfg.log.log_every = 5;
    for s in &mut cfg.data.heldout.slices {
        s.windows = 12;
    }
    cfg
}

#[test]
fn a_tiny_pilot_trains_reports_and_exports_a_faithful_tokenizer() {
    let scratch = tempfile::tempdir().unwrap();
    let cfg = config(scratch.path());
    let (trained, summary) = tokpilot::run_keeping(&cfg, &ManualClock::new(0.01)).unwrap();
    assert_eq!(summary.steps, 30);
    assert!(summary.final_train_loss.is_some_and(f64::is_finite));
    for name in ["overall", "code", "json"] {
        let r = &summary.slices[name];
        assert_eq!(r.codebooks.len(), 4, "a report per level");
        assert!((0.0..=1.0).contains(&r.token_accuracy));
        assert!((0.0..=1.0).contains(&r.exact_block_rate));
        assert!(r.codebooks.iter().all(|c| c.used > 0 && c.entries == 16));
        assert_eq!(r.tokens, r.blocks * 8);
    }
    assert!(cfg.out_dir.join(tokpilot::REPORT_FILE).exists());

    let device = Device::flex();
    let (reloaded, arch) = tokpilot::load_pilot(&summary.export, &device, FloatDType::F32).unwrap();
    assert_eq!(arch.hybrid.as_ref().unwrap().levels, vec![1, 2, 4, 8]);
    let corpus = Corpus::open(&cfg.data).unwrap();
    let held = HeldOut::build(&corpus, &cfg.data.heldout);
    let slice = held.slice("code").unwrap();
    let rows = corpus.read_windows(&slice.windows[..6]).unwrap();
    let blocks = tokpilot::eval::blocks_of(&rows, 16, 8, &device);
    let ints = |t: burn::tensor::Tensor<2, burn::tensor::Int>| {
        t.into_data().convert::<i64>().try_to_vec::<i64>().unwrap()
    };
    let (codes_a, tokens_a) = trained.reconstruct_tokens(blocks.clone());
    let (codes_b, tokens_b) = reloaded.reconstruct_tokens(blocks);
    assert_eq!(ints(codes_a.clone()), ints(codes_b.clone()));
    assert_eq!(ints(tokens_a), ints(tokens_b));
    let latents = |m: &tokpilot::PilotModel, c| {
        m.tokenizer().reconstruct(c).into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
    };
    assert_eq!(latents(&trained, codes_a), latents(&reloaded, codes_b));
    let again =
        tokpilot::evaluate_slice(&reloaded, &corpus, slice, 0, 4, &device).unwrap().unwrap();
    assert_eq!(&again, &summary.slices["code"]);
}

/// Diagnostic (opt-in): does the step time grow over a long run? Prints seconds per 250 steps.
/// `NCM_SCALE_REVIVE=0` turns revival off.
#[test]
#[ignore = "diagnostic; opt in with --ignored --nocapture"]
fn step_time_stays_flat_over_a_long_run() {
    let scratch = tempfile::tempdir().unwrap();
    let mut cfg = config(scratch.path());
    cfg.budget = Budget { tokens: Some(16 * 8 * 1500), seconds: None };
    cfg.revive.every = std::env::var("NCM_SCALE_REVIVE").ok().map_or(5, |v| v.parse().unwrap());
    cfg.log.log_every = 250;
    let t = std::time::Instant::now();
    let mut last = 0.0;
    let _ = tokpilot::run_keeping(&cfg, &ncm_train::schedule::SystemClock::new()).unwrap();
    println!("total {:.1}s", t.elapsed().as_secs_f64());
    for l in std::fs::read_to_string(cfg.out_dir.join("metrics.jsonl")).unwrap().lines() {
        let v: serde_json::Value = serde_json::from_str(l).unwrap();
        if v["event"] == "step" {
            let s = v["seconds"].as_f64().unwrap();
            println!("step {} window {:.2}s", v["step"], s - last);
            last = s;
        }
    }
}

/// The EMA swaps the codebooks every step, but each codebook parameter keeps its id: the
/// optimiser's state is keyed by id, so a fresh id per step would add a state entry per step
/// (VRAM growing with the step count). Over several steps the ids are unchanged and the
/// optimiser holds a constant number of state tensors.
#[test]
fn codebook_param_ids_survive_the_ema_swap_and_optimiser_state_stays_constant() {
    use burn::module::{Module, ModuleVisitor, Param};
    use burn::optim::{AdamWConfig, GradientsParams};
    use burn::tensor::{Int, Tensor, TensorData};
    use ncm_model::hybrid::{Ema, tokenizer_loss};
    use ncm_train::tokpilot::PilotModel;

    struct Ids(Vec<String>);
    impl ModuleVisitor for Ids {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0.push(format!("{:?}", param.id));
        }
    }
    let ids = |m: &PilotModel| {
        let mut v = Ids(Vec::new());
        m.visit(&mut v);
        v.0
    };

    let arch = tiny_hybrid(tiny_v2(2, 2, 4));
    let h = arch.hybrid.clone().unwrap();
    let device = ncm_model::hybrid::train::training_device(&Device::flex(), false);
    device.seed(3);
    let mut model = PilotModel::new(&arch, &device);
    let mut ema = Ema::new(model.tokenizer(), h.ema_decay);
    let mut optim = AdamWConfig::new().init();
    let before = ids(&model);
    let mut counts = Vec::new();
    for step in 0..4u32 {
        let data: Vec<i32> = (0..4 * h.block)
            .map(|i| ((i as u32 * 7 + step * 5) % arch.vocab_size as u32) as i32)
            .collect();
        let tokens = Tensor::<2, Int>::from_data(TensorData::new(data, [4, h.block]), &device);
        let out = model.tokenizer().forward_train(tokens.clone(), None, model.embedding());
        let loss = tokenizer_loss(&out, tokens);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(1e-3, model, grads);
        ema.update(&out.quantised);
        model = model.map_tokenizer(|t| t.with_codebooks(&ema));
        assert_eq!(ids(&model), before, "ids unchanged after step {step}");
        counts.push(optim.to_record().len());
    }
    assert!(counts[0] > 0);
    assert!(counts.iter().all(|&c| c == counts[0]), "optimiser state grew: {counts:?}");
}

/// The EMA anneal, the intermediate exports and the per-level diagnostic on the tiny model.
#[test]
fn the_ema_anneals_exports_land_and_the_diagnostic_reads_them() {
    let scratch = tempfile::tempdir().unwrap();
    let mut cfg = config(scratch.path());
    cfg.ema.decay_start = Some(0.9);
    cfg.ema.decay_end = Some(0.99);
    cfg.schedule.decay = 0.5;
    cfg.log.export_every = 16 * 8 * 10;
    cfg.log.log_every = 1;
    let summary = tokpilot::run(&cfg, &ManualClock::new(0.01)).unwrap();
    let log = std::fs::read_to_string(cfg.out_dir.join("metrics.jsonl")).unwrap();
    let decays: Vec<f64> = log
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["event"] == "step")
        .map(|v| v["ema_decay"].as_f64().unwrap())
        .collect();
    assert!(decays.windows(2).all(|w| w[1] > w[0]), "the decay rises: {decays:?}");
    assert!((decays[0] - 0.9).abs() < 0.01 && decays.last().unwrap() > &0.98, "{decays:?}");
    let exports: Vec<_> = std::fs::read_dir(&cfg.out_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("tokenizer-"))
        .collect();
    assert!(!exports.is_empty(), "an intermediate export was written");

    let device = Device::flex();
    let (model, _) = tokpilot::load_pilot(&summary.export, &device, FloatDType::F32).unwrap();
    let corpus = Corpus::open(&cfg.data).unwrap();
    let held = HeldOut::build(&corpus, &cfg.data.heldout);
    let table =
        tokpilot::diag::level_table(&model, &corpus, held.slice("code").unwrap(), 6, 4, &device)
            .unwrap();
    assert_eq!(table.len(), 5, "unquantised plus four levels");
    assert_eq!(table[0].after, "unquantised");
    assert!(table.iter().all(|r| (0.0..=1.0).contains(&r.token_accuracy)));
    assert!(table[4].residual <= table[1].residual + 1e-9, "finer levels leave less: {table:?}");
}

/// The latent normalisation, the encoder block and the exact-latent share together: the run is
/// finite, logs the latent norm, and its export reloads (the header config carries the flags).
#[test]
fn the_new_switches_train_and_export() {
    let scratch = tempfile::tempdir().unwrap();
    let mut cfg = config(scratch.path());
    let mut arch = cfg.arch.take().unwrap();
    let hybrid = arch.get_mut("hybrid").and_then(|h| h.as_table_mut()).unwrap();
    hybrid.insert("latent_norm".into(), true.into());
    hybrid.insert("encoder_block".into(), true.into());
    cfg.arch = Some(arch);
    cfg.exact_share = 0.25;
    cfg.log.log_every = 5;
    let (trained, summary) = tokpilot::run_keeping(&cfg, &ManualClock::new(0.01)).unwrap();
    assert!(summary.final_train_loss.is_some_and(f64::is_finite));
    let log = std::fs::read_to_string(cfg.out_dir.join("metrics.jsonl")).unwrap();
    let norms: Vec<f64> = log
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["event"] == "step")
        .map(|v| v["latent_norm"].as_f64().unwrap())
        .collect();
    assert!(!norms.is_empty());
    // Unit RMS over 16 latent channels: norm 4 at every step.
    assert!(norms.iter().all(|n| (n - 4.0).abs() < 0.05), "{norms:?}");
    let device = Device::flex();
    let (reloaded, arch) = tokpilot::load_pilot(&summary.export, &device, FloatDType::F32).unwrap();
    let h = arch.hybrid.unwrap();
    assert!(h.latent_norm && h.encoder_block);
    let blocks = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
        burn::tensor::TensorData::new(
            (0..16).map(|i| (i * 5 % 200) as i32).collect::<Vec<_>>(),
            [2, 8],
        ),
        &device,
    );
    let (ca, ta) = trained.reconstruct_tokens(blocks.clone());
    let (cb, tb) = reloaded.reconstruct_tokens(blocks);
    let ints = |t: burn::tensor::Tensor<2, burn::tensor::Int>| {
        t.into_data().convert::<i64>().try_to_vec::<i64>().unwrap()
    };
    assert_eq!((ints(ca), ints(ta)), (ints(cb), ints(tb)));
}
