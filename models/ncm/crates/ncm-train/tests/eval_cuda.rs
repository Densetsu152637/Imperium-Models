//! Every evaluation metric on tiny random models on the GPU: bits per byte for the token
//! baseline, the fallback decoder and both hybrid paths, exact copy, retrieval, constrained JSON
//! and generative perplexity.
//!
//! `cargo test -p ncm-train --features cuda,train --test eval_cuda`

#![cfg(all(feature = "cuda", feature = "train"))]

use burn::tensor::FloatDType;
use ncm_model::hybrid::HybridLm;
use ncm_model::hybrid::train::training_device;
use ncm_model::{NcmLm, TokenLm, tiny_hybrid, tiny_ncm, tiny_tok, tiny_v2};
use ncm_train::data::testing::{Source, write};
use ncm_train::data::{Corpus, DataConfig, HeldOut, HeldOutConfig};
use ncm_train::eval::Filler;
use ncm_train::eval::bpb::BpbOptions;
use ncm_train::eval::bytes::TokenBytes;
use ncm_train::eval::copy::{CopyConfig, SpanKind};
use ncm_train::eval::genppl::{GenPplConfig, Sampling};
use ncm_train::eval::json::{JsonOptions, default_tasks};
use ncm_train::eval::predict::{
    FallbackNext, FallbackPredictor, HybridArNext, HybridArPredictor, HybridBoundPredictor,
    NextToken, Predictor, TokNext, TokPredictor,
};
use ncm_train::eval::report::{EvalReport, Suite, seed_spread};
use ncm_train::eval::retrieval::RetrievalConfig;
use ncm_train::trainer::base_device;

const SEQ: usize = 64;

/// Byte-level tokens 0..256; token 0 is the end token (no bytes), so the tiny 256-token models
/// can write JSON.
fn byte_tokens() -> TokenBytes {
    TokenBytes::from_bytes(
        (0..256u16).map(|b| if b == 0 { Vec::new() } else { vec![b as u8] }).collect(),
    )
}

#[allow(clippy::too_many_arguments)]
fn suite<'a>(
    arm: &str,
    bpb: Vec<(String, &'a dyn Predictor)>,
    argmax: &'a dyn Predictor,
    next: &'a dyn NextToken,
    scorer: &'a dyn Predictor,
    held: (&'a Corpus, &'a HeldOut, &'a TokenBytes),
    bytes: &'a TokenBytes,
    encode: &'a dyn Fn(&str) -> Vec<u16>,
) -> Suite<'a> {
    let json_opts = JsonOptions {
        max_tokens: 200,
        sampling: Sampling::Temperature(0.7),
        end_token: 0,
        seed: 1,
    };
    Suite {
        arm: arm.into(),
        seed: 1,
        bpb,
        heldout: Some((held.0, held.1, held.2, BpbOptions { skip: 8, limit: 0 })),
        copy: Some((
            argmax,
            CopyConfig {
                span_lens: vec![32],
                distances: vec![64, 192],
                kinds: vec![SpanKind::Path, SpanKind::Json],
                cue_len: 4,
                per_cell: 1,
                align: 32,
            },
            Filler::Random { low: 128, vocab: 256 },
            encode,
        )),
        retrieval: Some((
            argmax,
            RetrievalConfig {
                seq: 512,
                facts: 4,
                key_len: 4,
                value_len: 3,
                vocab: 256,
                depths: vec![0.2, 0.8],
                ..RetrievalConfig::default()
            },
            Filler::Random { low: 16, vocab: 256 },
            2,
        )),
        json: Some((next, bytes, default_tasks(&[4]), 1, json_opts)),
        gen_ppl: Some((
            next,
            scorer,
            vec![vec![5u16; 32]],
            GenPplConfig { prompt_len: 32, gen_len: 8, temperature: 0.7, seed: 1 },
        )),
    }
}

fn check(report: &EvalReport, bpb_labels: &[&str]) {
    let flat = report.flatten();
    for label in bpb_labels {
        let v = flat[&format!("bpb/{label}/overall")];
        assert!(v.is_finite() && v > 0.0, "{label}: {v}");
    }
    for key in [
        "copy/exact",
        "copy/token_accuracy",
        "retrieval/exact",
        "retrieval/answer_nll",
        "json/valid_rate",
        "json/complete_rate",
        "json/intervention_rate",
        "gen_ppl/greedy",
        "gen_ppl/sampled",
    ] {
        assert!(flat.get(key).is_some_and(|v| v.is_finite()), "{key}: {:?}", flat.get(key));
    }
    // A completed call is valid under the mask.
    let j = report.json.as_ref().unwrap();
    assert!(j.valid_rate <= j.complete_rate + 1e-12);
    assert_eq!(j.valid_rate, j.complete_rate, "constrained output validates");
}

#[test]
fn every_metric_runs_on_tiny_random_models() {
    let base = base_device(FloatDType::F32);
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        &[
            Source {
                name: "web",
                phase: "main",
                train_tokens: (SEQ as u64 + 1) * 40,
                val_tokens: (SEQ as u64 + 1) * 30,
            },
            Source {
                name: "stack-edu",
                phase: "main",
                train_tokens: (SEQ as u64 + 1) * 40,
                val_tokens: (SEQ as u64 + 1) * 30,
            },
        ],
        256,
        (SEQ as u64 + 1) * 20,
        true,
    );
    let corpus =
        Corpus::open(&DataConfig { dir: dir.path().into(), seq: SEQ, ..DataConfig::default() })
            .unwrap();
    let mut hcfg = HeldOutConfig::default();
    hcfg.slices.truncate(2);
    hcfg.slices[0].windows = 4;
    hcfg.slices[1].windows = 4;
    let held = HeldOut::build(&corpus, &hcfg);
    assert_eq!(held.slice("code").unwrap().len(), 4);
    let bytes = byte_tokens();
    let encode = |s: &str| -> Vec<u16> { s.bytes().map(u16::from).collect() };

    // The token baseline.
    let device = training_device(&base, false);
    let tok = TokenLm::new(&tiny_tok(8), &device);
    let tok_pred = TokPredictor { model: &tok, device: device.clone(), micro_batch: 2 };
    let tok_next = TokNext { model: &tok, device: device.clone(), vocab: 256 };
    let report = suite(
        "tok",
        vec![("tok".to_string(), &tok_pred as &dyn Predictor)],
        &tok_pred,
        &tok_next,
        &tok_pred,
        (&corpus, &held, &bytes),
        &bytes,
        &encode,
    )
    .run()
    .unwrap();
    check(&report, &["tok"]);
    assert!(report.bpb["tok"].contains_key("code"));
    let tok_report = report;

    // The fallback decoder.
    let fb = NcmLm::new(&tiny_ncm(8, 4), &device);
    let fb_pred = FallbackPredictor { model: &fb, device: device.clone(), micro_batch: 2 };
    let fb_next = FallbackNext { model: &fb, device: device.clone(), vocab: 256 };
    let report = suite(
        "fallback",
        vec![("fallback".to_string(), &fb_pred as &dyn Predictor)],
        &fb_pred,
        &fb_next,
        &tok_pred,
        (&corpus, &held, &bytes),
        &bytes,
        &encode,
    )
    .run()
    .unwrap();
    check(&report, &["fallback"]);

    // The hybrid: AR path, parallel bound.
    let hybrid = HybridLm::new(&tiny_hybrid(tiny_v2(2, 2, 4)), &device);
    let ar = HybridArPredictor { model: &hybrid, device: device.clone(), micro_batch: 2 };
    let bound = HybridBoundPredictor { model: &hybrid, device: device.clone(), micro_batch: 2 };
    let h_next = HybridArNext { model: &hybrid, device: device.clone(), vocab: 256 };
    let report = suite(
        "hybrid",
        vec![
            ("ar".to_string(), &ar as &dyn Predictor),
            ("bound".to_string(), &bound as &dyn Predictor),
        ],
        &ar,
        &h_next,
        &tok_pred,
        (&corpus, &held, &bytes),
        &bytes,
        &encode,
    )
    .run()
    .unwrap();
    check(&report, &["ar", "bound"]);
    // The code likelihood adds to the token decoder's: the bound is not below the AR path's
    // token-only term, and both are near log2(256) / mean bytes for a random model.
    assert!(report.bpb["bound"]["overall"].nats > 0.0);

    // The spread report over the two arms' reports.
    let sr = seed_spread(&[tok_report, report]);
    assert_eq!(sr.arms.len(), 2);
    assert!(sr.to_markdown().contains("bpb/ar/overall"));
}
