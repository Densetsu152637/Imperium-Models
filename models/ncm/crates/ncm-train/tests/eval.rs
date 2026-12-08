//! The evaluation metrics on the CPU backend: bits per byte against a hand computation, the
//! task generators, the JSON automaton and constrained decoding, every kind's predictor.
//!
//! Tolerances actually used (the plan asked for 1e-6): bits per byte against the hand figure
//! 1e-6; the fallback's summed nats against the hand sum, and batched against single-window
//! scoring, 1e-3 (f32 sums over about 60 positions); the hybrid's per-position nll against the
//! hand value and the bound's decomposition 1e-4.

use burn::tensor::{Device, Int, Tensor, TensorData};
use ncm_model::hybrid::{HybridLm, TrainPlan};
use ncm_model::{NcmLm, TokenLm, tiny_hybrid, tiny_ncm, tiny_tok, tiny_v2};
use ncm_train::data::testing::{Source, write};
use ncm_train::data::{Corpus, DataConfig, HeldOut};
use ncm_train::eval::Filler;
use ncm_train::eval::bpb::{BpbOptions, heldout_bpb, windows_bpb};
use ncm_train::eval::bytes::TokenBytes;
use ncm_train::eval::copy::{self, CopyConfig, SpanKind};
use ncm_train::eval::genppl::{GenPplConfig, Sampling, gen_ppl};
use ncm_train::eval::json::{self, JsonOptions, Schema, constrained_generate, default_schemas};
use ncm_train::eval::predict::{
    FallbackNext, FallbackPredictor, HybridArNext, HybridArPredictor, HybridBoundPredictor,
    NextToken, Predictor, TokNext, TokPredictor,
};
use ncm_train::eval::report::{Suite, seed_spread};
use ncm_train::eval::retrieval::{self, RetrievalConfig};

/// The CPU device's random stream is process-wide: tests that build models take this lock.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn device(seed: u64) -> Device {
    let d = Device::flex();
    d.seed(seed);
    d
}

/// Deterministic tokens below `vocab`.
fn stream(n: usize, vocab: u64, seed: u64) -> Vec<u16> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % vocab) as u16
        })
        .collect()
}

fn ints(rows: &[Vec<u16>], n: usize, device: &Device) -> Tensor<2, Int> {
    let flat: Vec<i32> = rows.iter().flat_map(|r| r[..n].iter().map(|&t| t as i32)).collect();
    Tensor::from_data(TensorData::new(flat, [rows.len(), n]), device)
}

fn host(t: Tensor<3>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

/// `-log softmax(row)[target]` in f64.
fn hand_nll(row: &[f32], target: usize) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = row.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln() + max;
    lse - row[target] as f64
}

fn bytes_table(vocab: usize) -> TokenBytes {
    TokenBytes::from_bytes((0..vocab).map(|i| vec![b'x'; i % 3 + 1]).collect())
}

// ------------------------------------------------------------------------------------- bpb

#[test]
fn token_baseline_bpb_equals_a_hand_computation() {
    let _s = serial();
    let device = device(7);
    let model = TokenLm::new(&tiny_tok(8), &device);
    let windows: Vec<Vec<u16>> = (0..3).map(|i| stream(17, 256, 10 + i)).collect();
    let pred = TokPredictor { model: &model, device: device.clone(), micro_batch: 2 };
    let bytes = bytes_table(256);
    let got = windows_bpb(&pred, &windows, &bytes, &BpbOptions { skip: 0, limit: 0 }).unwrap();

    let logits = host(model.forward(ints(&windows, 16, &device), None));
    let (mut nats, mut nbytes) = (0.0, 0u64);
    for (b, w) in windows.iter().enumerate() {
        for p in 1..16 {
            let row = &logits[(b * 16 + p - 1) * 256..(b * 16 + p) * 256];
            nats += hand_nll(row, w[p] as usize);
            nbytes += u64::from(bytes.bytes_of(w[p]));
        }
    }
    let want = nats / std::f64::consts::LN_2 / nbytes as f64;
    assert_eq!(got.tokens, 3 * 15);
    assert_eq!(got.bytes, nbytes);
    assert!((got.bits_per_byte() - want).abs() < 1e-6, "got {}, hand {want}", got.bits_per_byte());
    // Skipping the first positions scores fewer tokens.
    let skipped = windows_bpb(&pred, &windows, &bytes, &BpbOptions { skip: 8, limit: 0 }).unwrap();
    assert_eq!(skipped.tokens, 3 * 8);
    // Micro-batching does not change the sum.
    let single = TokPredictor { model: &model, device: device.clone(), micro_batch: 1 };
    let one = windows_bpb(&single, &windows, &bytes, &BpbOptions { skip: 0, limit: 0 }).unwrap();
    assert!((one.nats - got.nats).abs() < 1e-3);
}

#[test]
fn fallback_bpb_equals_a_hand_computation() {
    let _s = serial();
    let device = device(8);
    let model = NcmLm::new(&tiny_ncm(8, 4), &device);
    let k = model.concept_size();
    let windows: Vec<Vec<u16>> = (0..2).map(|i| stream(33, 256, 20 + i)).collect();
    let pred = FallbackPredictor { model: &model, device: device.clone(), micro_batch: 2 };
    let bytes = bytes_table(256);
    let skip = 8;
    let got = windows_bpb(&pred, &windows, &bytes, &BpbOptions { skip, limit: 0 }).unwrap();
    let logits = host(model.forward(ints(&windows, 32, &device)));
    let rows = 32 - k;
    let mut nats = 0.0;
    for (b, w) in windows.iter().enumerate() {
        for (p, &t) in w.iter().enumerate().take(32).skip(skip) {
            let at = b * rows + p - k;
            nats += hand_nll(&logits[at * 256..(at + 1) * 256], t as usize);
        }
    }
    assert_eq!(got.tokens, 2 * (32 - skip) as u64);
    assert!((got.nats - nats).abs() < 1e-3, "got {}, hand {nats}", got.nats);
}

fn tiny_hybrid_model(seed: u64) -> (HybridLm, Device) {
    let device = device(seed);
    let cfg = tiny_hybrid(tiny_v2(2, 2, 4));
    (HybridLm::new(&cfg, &device), device)
}

#[test]
fn hybrid_ar_path_scores_the_exact_likelihood_and_the_bound_adds_the_codes() {
    let _s = serial();
    let (model, device) = tiny_hybrid_model(9);
    let l = model.config().block;
    let n = 6 * l;
    let windows: Vec<Vec<u16>> = (0..2).map(|i| stream(n + 1, 256, 30 + i)).collect();
    let ar = HybridArPredictor { model: &model, device: device.clone(), micro_batch: 2 };
    let bound = HybridBoundPredictor { model: &model, device: device.clone(), micro_batch: 2 };

    let with_argmax = ar.score(&windows, 0, true).unwrap();
    let without = ar.score(&windows, 0, false).unwrap();
    for (a, b) in with_argmax.iter().zip(&without) {
        assert_eq!(a.nll.len(), n);
        assert_eq!(a.argmax.len(), n);
        assert!(b.argmax.is_empty());
        for (x, y) in a.nll.iter().zip(&b.nll) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }
    // Hand: the AR path's nll is the zero-ẑ plan's log-probability of the true token.
    let tokens = ints(&windows, n, &device);
    let codes = model.tokenizer().encode(tokens.clone().reshape([2 * n / l, l]));
    let nb = n / l;
    let plan = TrainPlan {
        known: vec![0; 2 * nb],
        zero: vec![true; 2 * nb],
        cond_codes: codes.clone(),
        select: None,
    };
    let out = model.forward_train(tokens.clone(), codes.clone(), &plan);
    let logp = host(out.token_logp);
    for (r, w) in windows.iter().enumerate() {
        for p in 0..n {
            let row = &logp[(r * n + p) * 256..(r * n + p + 1) * 256];
            assert!((without[r].nll[p] as f64 + row[w[p] as usize] as f64).abs() < 1e-4);
        }
    }
    // The bound: per token, the exact-ẑ token nll plus its block's code nll over L.
    let exact = TrainPlan::exact(codes.clone());
    let targets = model.forward_train_targets(tokens, codes.clone(), &exact);
    let tok_nll: Vec<f32> = targets
        .token_target_logp
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|x| -x)
        .collect();
    let mut code_nll = vec![0f64; 2 * nb];
    let h = model.config().clone();
    for (k, logits) in targets.code_logits.iter().enumerate() {
        let lg = host(logits.clone());
        let codes_host: Vec<i64> =
            codes.clone().into_data().convert::<i64>().try_to_vec::<i64>().unwrap();
        let per = codes_host.len() / (2 * nb);
        let (lk, cb) = (h.levels[k], h.codebook);
        for blk in 0..2 * nb {
            for j in 0..lk {
                let row = &lg[(blk * lk + j) * cb..(blk * lk + j + 1) * cb];
                code_nll[blk] +=
                    hand_nll(row, codes_host[blk * per + h.level_offset(k) + j] as usize);
            }
        }
    }
    let scored = bound.score(&windows, 0, false).unwrap();
    for r in 0..2 {
        for p in 0..n {
            let want = tok_nll[r * n + p] as f64 + code_nll[r * nb + p / l] / l as f64;
            assert!(
                (scored[r].nll[p] as f64 - want).abs() < 1e-4,
                "r{r} p{p}: {} vs {want}",
                scored[r].nll[p]
            );
        }
    }
    // Windows that are not whole blocks are an error, and `from` skips positions.
    assert!(ar.score(&[stream(n + 2, 256, 1)], 0, false).is_err());
    assert_eq!(ar.score(&windows, l, false).unwrap()[0].nll.len(), n - l);
}

#[test]
fn next_token_logits_see_only_the_prefix() {
    let _s = serial();
    let device = device(11);
    let tok = TokenLm::new(&tiny_tok(8), &device);
    let fallback = NcmLm::new(&tiny_ncm(8, 4), &device);
    let (hyb, hdev) = tiny_hybrid_model(12);
    let prefix = stream(10, 256, 5);
    let nexts: Vec<Box<dyn NextToken + '_>> = vec![
        Box::new(TokNext { model: &tok, device: device.clone(), vocab: 256 }),
        Box::new(FallbackNext { model: &fallback, device: device.clone(), vocab: 256 }),
        Box::new(HybridArNext { model: &hyb, device: hdev, vocab: 256 }),
    ];
    for n in nexts {
        let a = n.next_logits(&prefix).unwrap();
        assert_eq!(a.len(), 256);
        assert!(a.iter().all(|x| x.is_finite()));
        // Deterministic.
        assert_eq!(a, n.next_logits(&prefix).unwrap());
    }
    // The token baseline's next-token logits are the forward pass's last row.
    let want = host(tok.forward(ints(std::slice::from_ref(&prefix), 10, &device), None));
    let got = TokNext { model: &tok, device, vocab: 256 }.next_logits(&prefix).unwrap();
    assert_eq!(got, want[9 * 256..10 * 256]);
}

#[test]
fn heldout_bpb_reports_every_nonempty_slice() {
    let _s = serial();
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        &[
            Source { name: "web", phase: "main", train_tokens: 17 * 100, val_tokens: 17 * 30 },
            Source { name: "code", phase: "main", train_tokens: 17 * 100, val_tokens: 17 * 30 },
        ],
        256,
        17 * 50,
        true,
    );
    let corpus =
        Corpus::open(&DataConfig { dir: dir.path().into(), seq: 16, ..DataConfig::default() })
            .unwrap();
    let mut cfg = ncm_train::data::HeldOutConfig::default();
    cfg.slices.truncate(2);
    cfg.slices[0].windows = 6;
    cfg.slices[1].windows = 4; // "code" source is named stack-edu: absent here, so empty.
    let held = HeldOut::build(&corpus, &cfg);
    let device = device(13);
    let model = TokenLm::new(&tiny_tok(8), &device);
    let pred = TokPredictor { model: &model, device, micro_batch: 4 };
    let out =
        heldout_bpb(&pred, &corpus, &held, &bytes_table(256), &BpbOptions { skip: 0, limit: 0 })
            .unwrap();
    assert_eq!(out.keys().collect::<Vec<_>>(), ["overall"]);
    assert_eq!(out["overall"].windows, 6);
    assert_eq!(out["overall"].tokens, 6 * 15);
    // A limit scores fewer windows.
    let lim =
        heldout_bpb(&pred, &corpus, &held, &bytes_table(256), &BpbOptions { skip: 0, limit: 2 })
            .unwrap();
    assert_eq!(lim["overall"].windows, 2);
}

// ------------------------------------------------------------------------------- generators

fn small_retrieval() -> RetrievalConfig {
    RetrievalConfig {
        seq: 512,
        facts: 5,
        key_len: 4,
        value_len: 3,
        vocab: 256,
        depths: vec![0.1, 0.5, 0.9],
        ..RetrievalConfig::default()
    }
}

#[test]
fn the_retrieval_generator_is_deterministic_per_seed_and_well_formed() {
    let cfg = small_retrieval();
    let filler = Filler::Random { low: 16, vocab: 256 };
    let a = retrieval::generate(&cfg, 7, 6, &filler).unwrap();
    let b = retrieval::generate(&cfg, 7, 6, &filler).unwrap();
    let c = retrieval::generate(&cfg, 8, 6, &filler).unwrap();
    assert_eq!(a, b);
    assert_ne!(a, c);
    for case in &a {
        assert_eq!(case.tokens.len(), 513);
        assert_eq!(case.answer, 512 - 3..512);
        assert_eq!(case.facts, 5);
        let [m0, m1, m2] = cfg.markers;
        // The query names a key, and the fact planted with that key holds the answer value.
        let q = 512 - (4 + 3 + 2);
        assert_eq!(case.tokens[q], m0);
        assert_eq!(case.tokens[q + 5], m1);
        let key = &case.tokens[q + 1..q + 5];
        let value = &case.tokens[case.answer.clone()];
        let hay = &case.tokens[..q];
        let mut found = Vec::new();
        for i in 0..hay.len().saturating_sub(4 + 3 + 3) {
            if hay[i] == m0
                && &hay[i + 1..i + 5] == key
                && hay[i + 5] == m1
                && hay[i + 5 + 1 + 3] == m2
            {
                found.push(&hay[i + 6..i + 9]);
            }
        }
        assert_eq!(found, vec![value], "the key is planted once, with the answer");
        // Exactly the planted facts carry markers: 5 facts of 3 markers each, plus the query's.
        let markers = case.tokens.iter().filter(|t| cfg.markers.contains(t)).count();
        assert_eq!(markers, 5 * 3 + 2);
    }
    let depth = |i: usize| a[i].depth;
    assert!(depth(0) < depth(1) && depth(1) < depth(2));
    assert!(retrieval::generate(&RetrievalConfig { seq: 64, ..cfg }, 1, 1, &filler).is_err());
}

#[test]
fn the_copy_generator_places_the_span_at_its_distance() {
    let encode = |s: &str| -> Vec<u16> { s.bytes().map(u16::from).collect() };
    let cfg = CopyConfig {
        span_lens: vec![32, 64],
        distances: vec![100, 300],
        kinds: vec![SpanKind::Path, SpanKind::Json],
        cue_len: 6,
        per_cell: 2,
        align: 32,
    };
    let filler = Filler::Random { low: 128, vocab: 256 };
    let a = copy::generate(&cfg, 3, &filler, &encode).unwrap();
    assert_eq!(a.len(), 2 * 2 * 2 * 2);
    assert_eq!(a, copy::generate(&cfg, 3, &filler, &encode).unwrap());
    for c in &a {
        let seq = c.tokens.len() - 1;
        assert_eq!(seq % 32, 0);
        assert_eq!(c.answer.end, seq);
        let copy_start = seq - c.span_len;
        let span_start = copy_start - c.distance;
        assert_eq!(
            c.tokens[span_start..span_start + c.span_len],
            c.tokens[copy_start..copy_start + c.span_len]
        );
        assert_eq!(c.answer.start, copy_start + 6);
        // The span is text of its kind (bytes below 128 are the generated text).
        let text = String::from_utf8(
            c.tokens[copy_start..copy_start + c.span_len].iter().map(|&t| t as u8).collect(),
        )
        .unwrap();
        match c.kind {
            SpanKind::Path => assert!(text.starts_with('/'), "{text}"),
            SpanKind::Json => assert!(text.starts_with('{'), "{text}"),
        }
    }
    assert!(
        copy::generate(&CopyConfig { distances: vec![10], ..cfg }, 1, &filler, &encode).is_err()
    );
}

#[test]
fn a_predictor_that_knows_the_answer_scores_full_marks() {
    use ncm_train::eval::predict::Scored;
    // A predictor that "predicts" the true token everywhere except it cannot see position 0.
    struct Oracle(bool);
    impl Predictor for Oracle {
        fn first(&self) -> usize {
            1
        }
        fn score_batch(
            &self,
            w: &[&[u16]],
            from: usize,
            _: bool,
        ) -> ncm_train::Result<Vec<Scored>> {
            Ok(w.iter()
                .map(|w| {
                    let first = from.max(1);
                    let range = first..w.len();
                    Scored {
                        first,
                        nll: vec![0.5; range.len()],
                        argmax: range
                            .map(|p| if self.0 { w[p] } else { w[p].wrapping_add(1) })
                            .collect(),
                    }
                })
                .collect())
        }
    }
    let cfg = small_retrieval();
    let cases = retrieval::generate(&cfg, 1, 6, &Filler::Random { low: 16, vocab: 255 }).unwrap();
    let hit = retrieval::score(&Oracle(true), &cases).unwrap();
    let miss = retrieval::score(&Oracle(false), &cases).unwrap();
    assert_eq!((hit.exact, hit.token_accuracy), (1.0, 1.0));
    assert_eq!((miss.exact, miss.token_accuracy), (0.0, 0.0));
    assert!((hit.answer_nll - 0.5).abs() < 1e-9);
    assert_eq!(hit.by_depth.iter().map(|d| d.2).sum::<usize>(), 6);

    let encode = |s: &str| -> Vec<u16> { s.bytes().map(u16::from).collect() };
    let ccfg = CopyConfig {
        span_lens: vec![32],
        distances: vec![64],
        kinds: vec![SpanKind::Json],
        cue_len: 4,
        per_cell: 3,
        align: 32,
    };
    let cc = copy::generate(&ccfg, 1, &Filler::Random { low: 128, vocab: 255 }, &encode).unwrap();
    let s = copy::score(&Oracle(true), &cc).unwrap();
    assert_eq!(s.overall.exact, 1.0);
    assert_eq!(s.groups["dist=64"].cases, 3);
    assert_eq!(copy::score(&Oracle(false), &cc).unwrap().overall.exact, 0.0);
}

// ------------------------------------------------------------------------------------- JSON

/// One token per byte (ids 0..256), the end token at 256.
fn byte_tokens() -> TokenBytes {
    let mut t: Vec<Vec<u8>> = (0..256u16).map(|b| vec![b as u8]).collect();
    t.push(Vec::new());
    TokenBytes::from_bytes(t)
}

/// A model with fixed logits per step, from a function of the prefix length.
struct Scripted<F: Fn(usize) -> Vec<f32>>(F);

impl<F: Fn(usize) -> Vec<f32>> NextToken for Scripted<F> {
    fn vocab(&self) -> usize {
        257
    }
    fn next_logits(&self, prefix: &[u16]) -> ncm_train::Result<Vec<f32>> {
        Ok((self.0)(prefix.len()))
    }
}

#[test]
fn constrained_decoding_always_writes_valid_json_and_counts_interventions() {
    let bytes = byte_tokens();
    // A model that prefers "z" everywhere: the mask must overrule it nearly every step.
    let stubborn = Scripted(|_| {
        let mut l = vec![0.0; 257];
        l[b'z' as usize] = 5.0;
        l
    });
    for (name, schema) in default_schemas() {
        for sampling in [Sampling::Greedy, Sampling::Temperature(0.8)] {
            let opts = JsonOptions { max_tokens: 400, sampling, end_token: 256, seed: 3 };
            let s = constrained_generate(&stubborn, &bytes, &schema, &[4], &opts).unwrap();
            assert!(s.complete && s.valid && !s.dead_end, "{name} {sampling:?}: {s:?}");
            json::validate(&s.text, &schema).unwrap();
            assert!(s.interventions > 0);
            assert_eq!(*s.tokens.last().unwrap(), 256, "ends with the end token");
        }
    }
    // A model that writes a fixed valid call needs no intervention.
    let target = r#"{"name":"search","arguments":{"query":"hi","regex":true,"max_results":5}}"#;
    let (_, schema) = default_schemas().into_iter().find(|(n, _)| n == "search").unwrap();
    let writer = Scripted(|n| {
        let mut l = vec![0.0; 257];
        // The prompt is one token long.
        match target.as_bytes().get(n - 1) {
            Some(&b) => l[b as usize] = 9.0,
            None => l[256] = 9.0,
        }
        l
    });
    let opts = JsonOptions { max_tokens: 200, sampling: Sampling::Greedy, end_token: 256, seed: 1 };
    let s = constrained_generate(&writer, &bytes, &schema, &[4], &opts).unwrap();
    assert_eq!(s.text, target);
    assert_eq!(s.interventions, 0);
    assert!(s.valid);
    // A budget too small to finish is incomplete, not invalid by construction.
    let short = JsonOptions { max_tokens: 5, ..opts };
    let cut = constrained_generate(&writer, &bytes, &schema, &[4], &short).unwrap();
    assert!(!cut.complete && !cut.valid);

    let report = json::run_tasks(
        &stubborn,
        &bytes,
        &json::default_tasks(&[4]),
        2,
        &JsonOptions { max_tokens: 400, sampling: Sampling::Greedy, end_token: 256, seed: 5 },
    )
    .unwrap();
    assert_eq!(report.samples, 6);
    assert_eq!(report.valid_rate, 1.0);
    assert!(report.intervention_rate > 0.3, "{report:?}");
}

#[test]
fn the_json_check_accepts_and_rejects_fixed_cases() {
    let schema = Schema::Object(vec![
        ("name".into(), Schema::Enum(vec!["read_file".into()])),
        (
            "arguments".into(),
            Schema::Object(vec![
                ("path".into(), Schema::Str { max_len: 16 }),
                ("limit".into(), Schema::Integer),
            ]),
        ),
    ]);
    for good in [
        r#"{"name":"read_file","arguments":{"path":"a/b.rs","limit":10}}"#,
        r#"{ "arguments": {"limit": -3, "path": ""}, "name": "read_file" }"#,
    ] {
        json::validate(good, &schema).unwrap_or_else(|e| panic!("{good}: {e}"));
    }
    for bad in [
        r#"{"name":"read_file","arguments":{"path":"a","limit":1.5}}"#,
        r#"{"name":"read_file","arguments":{"path":"a"}}"#,
        r#"{"name":"write_file","arguments":{"path":"a","limit":1}}"#,
        r#"{"name":"read_file","arguments":{"path":"a","limit":1}"#,
        r#"{"name":"read_file","arguments":{"path":"a","limit":1},"extra":0}"#,
        "not json",
    ] {
        assert!(json::validate(bad, &schema).is_err(), "{bad}");
    }
}

// --------------------------------------------------------------------- generative perplexity

#[test]
fn generative_perplexity_scores_generated_tokens_with_the_scorer() {
    let _s = serial();
    let device = device(15);
    let model = TokenLm::new(&tiny_tok(8), &device);
    let next = TokNext { model: &model, device: device.clone(), vocab: 256 };
    let scorer = TokPredictor { model: &model, device, micro_batch: 1 };
    let prompts: Vec<Vec<u16>> = (0..2).map(|i| stream(8, 256, 40 + i)).collect();
    let cfg = GenPplConfig { prompt_len: 8, gen_len: 6, temperature: 0.7, seed: 2 };
    let a = gen_ppl(&next, &scorer, &prompts, &cfg).unwrap();
    assert_eq!(a, gen_ppl(&next, &scorer, &prompts, &cfg).unwrap());
    assert_eq!(a.tokens, 12);
    // A random model scores near the vocabulary size; greedy output is more likely than
    // sampled output under its own model.
    assert!(a.greedy.is_finite() && a.greedy > 1.0 && a.greedy <= 256.0 * 2.0, "{a:?}");
    assert!(a.greedy <= a.sampled * 1.05, "{a:?}");
}

// ---------------------------------------------------------------------------- the whole suite

#[test]
fn the_suite_runs_every_metric_and_the_spread_report_groups_seeds() {
    let _s = serial();
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        &[Source { name: "web", phase: "main", train_tokens: 17 * 100, val_tokens: 17 * 40 }],
        256,
        17 * 50,
        true,
    );
    let corpus =
        Corpus::open(&DataConfig { dir: dir.path().into(), seq: 16, ..DataConfig::default() })
            .unwrap();
    let mut hcfg = ncm_train::data::HeldOutConfig::default();
    hcfg.slices.truncate(1);
    hcfg.slices[0].windows = 4;
    let held = HeldOut::build(&corpus, &hcfg);
    let device = device(16);
    let model = TokenLm::new(&tiny_tok(8), &device);
    let pred = TokPredictor { model: &model, device: device.clone(), micro_batch: 2 };
    let next = TokNext { model: &model, device: device.clone(), vocab: 256 };
    let bytes = bytes_table(256);
    let tbytes = byte_tokens();
    let encode = |s: &str| -> Vec<u16> { s.bytes().map(u16::from).collect() };
    // Byte-level next tokens over a 257-token vocabulary are not what the tiny model has, so the
    // JSON part uses a scripted model.
    let scripted = Scripted(|_| vec![0.0; 257]);
    let mut reports = Vec::new();
    for seed in [1, 2] {
        let suite = Suite {
            arm: "tok".into(),
            seed,
            bpb: vec![("tok".to_string(), &pred as &dyn Predictor)],
            heldout: Some((&corpus, &held, &bytes, BpbOptions { skip: 0, limit: 0 })),
            copy: Some((
                &pred,
                CopyConfig {
                    span_lens: vec![32],
                    distances: vec![64],
                    kinds: vec![SpanKind::Path],
                    cue_len: 4,
                    per_cell: 1,
                    align: 32,
                },
                Filler::Random { low: 128, vocab: 256 },
                &encode,
            )),
            retrieval: Some((&pred, small_retrieval(), Filler::Random { low: 16, vocab: 256 }, 2)),
            json: Some((
                &scripted,
                &tbytes,
                json::default_tasks(&[4]),
                1,
                JsonOptions {
                    max_tokens: 300,
                    sampling: Sampling::Greedy,
                    end_token: 256,
                    seed: 1,
                },
            )),
            gen_ppl: Some((
                &next,
                &pred,
                vec![stream(8, 256, 3)],
                GenPplConfig { prompt_len: 8, gen_len: 4, temperature: 0.7, seed: 1 },
            )),
        };
        reports.push(suite.run().unwrap());
    }
    let flat = reports[0].flatten();
    for key in [
        "bpb/tok/overall",
        "copy/exact",
        "retrieval/exact",
        "json/valid_rate",
        "json/intervention_rate",
        "gen_ppl/greedy",
        "gen_ppl/sampled",
        "copy/dist=64/exact",
    ] {
        assert!(flat.get(key).is_some_and(|v| v.is_finite()), "{key} in {flat:?}");
    }
    // The held-out bpb does not depend on the seed (the windows and model are fixed).
    assert_eq!(flat["bpb/tok/overall"], reports[1].flatten()["bpb/tok/overall"]);
    let spread = seed_spread(&reports);
    assert_eq!(spread.seeds["tok"], vec![1, 2]);
    assert_eq!(spread.arms["tok"]["bpb/tok/overall"].range, 0.0);
    // The report round-trips through JSON.
    let text = serde_json::to_string(&reports[0]).unwrap();
    let back = serde_json::from_str::<ncm_train::eval::report::EvalReport>(&text).unwrap();
    let (a, b) = (back.flatten(), reports[0].flatten());
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    for (k, v) in &b {
        assert!((a[k] - v).abs() <= 1e-12 * v.abs().max(1.0), "{k}");
    }
}

/// Self-drafting metrics on a tiny hybrid: every block records at least one round, the rounds are
/// consistent, a model without the adapter is refused, and the histogram feeds the replay.
#[test]
fn self_draft_metrics_run_on_a_tiny_hybrid() {
    use ncm_train::eval::decode::{SelfDraftConfig, run_self_draft};
    let _s = serial();
    let device = device(31);
    let mut cfg = tiny_hybrid(tiny_v2(2, 2, 4));
    cfg.hybrid.as_mut().unwrap().draft_rank = 4;
    let model = HybridLm::new(&cfg, &device);
    let l = model.config().block;
    let windows: Vec<Vec<u16>> = (0..2).map(|i| stream(6 * l, 256, 40 + i)).collect();
    let dc = SelfDraftConfig { prompt_blocks: 3, reply_blocks: 3, temperature: 0.0, seed: 2 };
    let report = run_self_draft(&model, &device, &windows, &dc).unwrap();
    assert_eq!(report.blocks, 6);
    assert_eq!(report.first.iter().sum::<u64>(), 6);
    assert_eq!(report.first.len(), l + 1);
    for rounds in &report.rounds {
        assert_eq!(rounds[0].0, 0);
        for w in rounds.windows(2) {
            assert_eq!(w[1].0, (w[0].1 + 1).min(l), "a round starts after the previous one");
        }
    }
    assert!(report.mean_accepted >= 1.0, "the draft pass's own token is the path's at T = 0");
    let json = report.histogram_json();
    assert_eq!(json["block"], l);
    let bare = HybridLm::new(&tiny_hybrid(tiny_v2(2, 2, 4)), &device);
    assert!(run_self_draft(&bare, &device, &windows, &dc).is_err());
}
