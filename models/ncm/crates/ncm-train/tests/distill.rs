//! Arm 8i on the CPU backend with tiny models: the cache file round-trips exactly, the entry
//! selection against a host reference, the sparse KL against a dense reference, and the mode and
//! the cache pass end to end.

use std::path::Path;

use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Distribution, Int, Tensor, TensorData};
use ncm_model::hybrid::{HybridLm, TrainHooks, TrainPlan};
use ncm_model::weights::save_weights;
use ncm_model::{Config, NcmConfig, TokenLm, tiny_hybrid, tiny_tok, tiny_v2};
use ncm_train::data::Corpus;
use ncm_train::data::testing::{Source, write};
use ncm_train::distill::cache::{
    CacheHeader, CacheReader, CacheWriter, Record, Selection, fingerprint,
};
use ncm_train::distill::teacher::{CacheJob, build_cache, entries_from_logp, load_teacher};
use ncm_train::distill::{DistillMode, sparse_kl};
use ncm_train::kind::TrainKind;
use ncm_train::kinds::hybrid::HybridKind;
use ncm_train::mode::{Batch, ModeCx, TrainMode};
use ncm_train::rng::{Rng, hash2};
use ncm_train::schedule::{Budget, SystemClock};
use ncm_train::{RunConfig, RunOptions, Trainer};

const SEQ: usize = 32;

/// The device's random generator is process-wide: tests that seed it run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec().expect("f32")
}

// ------------------------------------------------------------------------------- the file

fn header(first: u64, sequences: u64) -> CacheHeader {
    CacheHeader {
        vocab: 300,
        seq: 3,
        k: 2,
        selection: Selection::Sampled,
        first,
        sequences,
        data_seed: 9,
        draw_seed: 4,
    }
}

fn record(s: u64) -> Record {
    Record {
        fingerprint: hash2(5, s),
        ids: (0..6).map(|i| (s * 7 + i * 41) as u16 % 300).collect(),
        // Values that are not short decimals, a subnormal and a negative zero's neighbour.
        weights: vec![1.0 / 3.0, 2.0 / 3.0, f32::MIN_POSITIVE / 4.0, 0.0, 0.1 + s as f32, 1e-30],
    }
}

#[test]
fn the_cache_round_trips_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sub").join("c.bin");
    let mut w = CacheWriter::create(&path, header(10, 4)).unwrap();
    for s in 10..14 {
        w.push(&record(s)).unwrap();
    }
    w.finish().unwrap();
    let mut r = CacheReader::open(&path).unwrap();
    assert_eq!(r.header(), &header(10, 4));
    // Out of order, twice: random access by sequence number, bit-identical floats.
    for s in [13u64, 10, 12, 11, 13] {
        let got = r.read(s).unwrap();
        let want = record(s);
        assert_eq!(got.ids, want.ids);
        assert_eq!(got.fingerprint, want.fingerprint);
        let (a, b): (Vec<u32>, Vec<u32>) = (
            got.weights.iter().map(|x| x.to_bits()).collect(),
            want.weights.iter().map(|x| x.to_bits()).collect(),
        );
        assert_eq!(a, b);
    }
    assert!(r.read(9).is_err() && r.read(14).is_err());
}

#[test]
fn a_damaged_cache_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.bin");
    let mut w = CacheWriter::create(&path, header(0, 2)).unwrap();
    w.push(&record(0)).unwrap();
    // One record short.
    assert!(w.finish().is_err());
    let mut w = CacheWriter::create(&path, header(0, 2)).unwrap();
    assert!(w.push(&Record { ids: vec![1], ..record(0) }).is_err());
    w.push(&record(0)).unwrap();
    w.push(&record(1)).unwrap();
    assert!(w.push(&record(2)).is_err());
    w.finish().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
    assert!(CacheReader::open(&path).is_err());
    std::fs::write(&path, b"not a cache at all").unwrap();
    assert!(CacheReader::open(&path).is_err());
}

// --------------------------------------------------------------------------- the selection

#[test]
fn top_k_entries_match_a_host_reference() {
    let device = Device::flex();
    let (rows, v, k) = (5usize, 40usize, 6usize);
    let logits = Tensor::<2>::random([rows, v], Distribution::Normal(0.0, 2.0), &device);
    let logp = log_softmax(logits, 1);
    let flat = host(logp.clone());
    let (ids, q) = entries_from_logp(logp, k, Selection::TopK, 0);
    for r in 0..rows {
        let row = &flat[r * v..(r + 1) * v];
        let mut order: Vec<usize> = (0..v).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        let mass: f32 = order[..k].iter().map(|&i| row[i].exp()).sum();
        for j in 0..k {
            assert_eq!(usize::from(ids[r * k + j]), order[j], "row {r} rank {j}");
            let want = row[order[j]].exp() / mass;
            assert!((q[r * k + j] - want).abs() < 1e-6);
        }
        assert!((q[r * k..(r + 1) * k].iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
}

#[test]
fn sampled_entries_are_draw_frequencies() {
    let _serial = serial();
    let device = Device::flex();
    let (rows, v, k) = (4usize, 30usize, 8usize);
    let logits = Tensor::<2>::random([rows, v], Distribution::Normal(0.0, 1.0), &device);
    let logp = log_softmax(logits, 1);
    let (ids, q) = entries_from_logp(logp.clone(), k, Selection::Sampled, 7);
    for r in 0..rows {
        let w = &q[r * k..(r + 1) * k];
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6, "weights sum to 1");
        for x in w {
            assert!((x * k as f32 - (x * k as f32).round()).abs() < 1e-6, "multiples of 1/k");
        }
        // A token appears once among the weighted entries.
        let mut seen: Vec<u16> = (0..k).filter(|&j| w[j] > 0.0).map(|j| ids[r * k + j]).collect();
        let n = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), n);
    }
    // The same seed draws the same tokens.
    let (ids2, q2) = entries_from_logp(logp, k, Selection::Sampled, 7);
    assert_eq!((ids, q), (ids2, q2));
    // A point mass is drawn every time.
    let mut peaked = vec![-30.0f32; v];
    peaked[11] = 0.0;
    let peaked = Tensor::<2>::from_data(TensorData::new(peaked, [1, v]), &device);
    let (ids, q) = entries_from_logp(log_softmax(peaked, 1), k, Selection::Sampled, 1);
    assert_eq!((ids[0], q[0]), (11, 1.0));
    assert!(q[1..].iter().all(|&w| w == 0.0));
}

// ------------------------------------------------------------------------ KL against dense

fn arch() -> NcmConfig {
    tiny_hybrid(tiny_v2(2, 2, 4))
}

fn tokens(device: &Device, vocab: usize, b: usize, n: usize) -> Tensor<2, Int> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let data: Vec<i32> = (0..b * n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % vocab as u64) as i32
        })
        .collect();
    Tensor::from_data(TensorData::new(data, [b, n]), device)
}

/// `Σ_v q (ln q - logp)` averaged over positions, over the whole vocabulary.
fn dense_kl(logp: &[f32], ids: &[u16], q: &[f32], positions: usize, v: usize, k: usize) -> f64 {
    let mut total = 0.0f64;
    for p in 0..positions {
        let mut dense = vec![0.0f64; v];
        for j in 0..k {
            dense[usize::from(ids[p * k + j])] += f64::from(q[p * k + j]);
        }
        for t in 0..v {
            if dense[t] > 0.0 {
                total += dense[t] * (dense[t].ln() - f64::from(logp[p * v + t]));
            }
        }
    }
    total / positions as f64
}

/// The sparse KL over the model's gathered log-probabilities equals the dense one over its full
/// `[B, N, V]` log-probabilities, for top-k and sampled entries.
#[test]
fn the_sparse_kl_equals_the_dense_kl() {
    let _serial = serial();
    let device = Device::flex();
    device.seed(5);
    let cfg = arch();
    let h = cfg.hybrid.clone().unwrap();
    let (b, n, v, k) = (2usize, 4 * h.block, cfg.vocab_size, 7usize);
    let lm = HybridLm::new(&cfg, &device);
    let toks = tokens(&device, v, b, n);
    let codes = lm.tokenizer().encode(toks.clone().reshape([b * n / h.block, h.block]));
    let plan = TrainPlan::exact(codes.clone());
    // A teacher's distribution, as random logits.
    let teacher =
        log_softmax(Tensor::<3>::random([b, n, v], Distribution::Normal(0.0, 3.0), &device), 2);
    let dense = lm.forward_train(toks.clone(), codes.clone(), &plan).token_logp;
    let dense_host: Vec<f32> = dense.into_data().convert::<f32>().try_into_vec().unwrap();
    for selection in [Selection::TopK, Selection::Sampled] {
        let (ids, q) = entries_from_logp(teacher.clone().reshape([b * n, v]), k, selection, 3);
        let id_t = Tensor::<3, Int>::from_data(
            TensorData::new(ids.iter().map(|&i| i32::from(i)).collect::<Vec<_>>(), [b, n, k]),
            &device,
        );
        let q_t = Tensor::<3>::from_data(TensorData::new(q.clone(), [b, n, k]), &device);
        let hooks = TrainHooks { sparse_ids: Some(id_t), ..TrainHooks::default() };
        let out = lm.forward_train_hooked(toks.clone(), codes.clone(), &plan, &hooks);
        let got = sparse_kl(out.sparse_logp.expect("gathered"), q_t, None).into_scalar::<f32>();
        let want = dense_kl(&dense_host, &ids, &q, b * n, v, k);
        assert!((f64::from(got) - want).abs() < 1e-5, "{selection:?}: sparse {got}, dense {want}");
    }
}

// ----------------------------------------------------------------------- mode, end to end

fn run_config(root: &Path, name: &str, tokens: u64) -> RunConfig {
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
    let table: toml::Table = toml::from_str(&Config::Ncm(arch()).to_toml()).unwrap();
    let mut cfg = RunConfig::parse(&format!(
        "kind = \"hybrid\"\nout_dir = {:?}\nseed = 3\n[budget]\n",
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

/// A teacher saved to disk, loaded back, and a cache built from it over the run's sequences.
fn cache_for(
    cfg: &RunConfig,
    root: &Path,
    selection: Selection,
    sequences: u64,
) -> std::path::PathBuf {
    cache_with(cfg, root, selection, sequences, 256)
}

/// [`cache_for`] with a teacher of `vocab` entries.
fn cache_with(
    cfg: &RunConfig,
    root: &Path,
    selection: Selection,
    sequences: u64,
    vocab: usize,
) -> std::path::PathBuf {
    let device = ncm_train::trainer::base_device(cfg.float_dtype().unwrap());
    device.seed(11);
    let tok = ncm_model::TokConfig { vocab_size: vocab, ..tiny_tok(8) };
    let teacher_path = root.join("teacher.safetensors");
    let model = TokenLm::new(&tok, &device);
    save_weights(&model, &Config::Tok(tok), &teacher_path).unwrap();
    let (teacher, vocab) =
        load_teacher(&teacher_path, &device, cfg.float_dtype().unwrap()).unwrap();
    let corpus = Corpus::open(&cfg.data).unwrap();
    let out = root.join("cache.bin");
    let job = CacheJob {
        teacher: &teacher,
        vocab,
        corpus: &corpus,
        data_seed: cfg.seed,
        first: 0,
        sequences,
        seq: SEQ,
        micro_batch: 2,
        k: 8,
        selection,
        draw_seed: 1,
        chunk_positions: 10,
    };
    let header = build_cache(&job, &device, &out).unwrap();
    assert_eq!((header.sequences, header.seq, header.k), (sequences, SEQ, 8));
    out
}

/// The mode's loss on the kind's forward equals the dense KL over the same plan's full
/// log-probabilities, scaled by the weight.
#[test]
fn the_mode_adds_the_weighted_kl() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let cfg = run_config(dir.path(), "m", 1 << 30);
    for selection in [Selection::TopK, Selection::Sampled] {
        let cache = cache_for(&cfg, dir.path(), selection, 8);
        let device = ncm_train::trainer::base_device(cfg.float_dtype().unwrap());
        device.seed(21);
        let model = HybridKind::build(&cfg, &device).unwrap();
        let rows = Corpus::open(&cfg.data).unwrap().read_train(cfg.seed, 2, 2).unwrap();
        let batch = Batch::from_windows(&rows, &device, 2, 0);

        let mut mode = DistillMode::open(&cache, 0.5).unwrap();
        assert_eq!(mode.selection(), selection);
        let mut rng = Rng::new(0);
        let mut cx = ModeCx { step: 0, progress: 0.0, tokens: 0, rng: &mut rng, device: &device };
        let batch = TrainMode::<HybridKind>::transform_inputs(&mut mode, &mut cx, batch);
        let ids = batch.sparse_ids.clone().expect("the mode set the ids");
        assert_eq!(ids.dims(), [2, SEQ, 8]);
        let out = HybridKind::forward(&model, &batch, None);
        let extra =
            TrainMode::<HybridKind>::extra_loss(&mut mode, &mut cx, &out, &batch).expect("a loss");

        // The dense reference: the same plan (the kind seeds it by the first sequence), the full
        // log-probabilities, and the cache's entries read back.
        let lm = &model.lm;
        let h = lm.config().clone();
        let n = SEQ;
        let codes = lm.tokenizer().encode(batch.input.clone().reshape([2 * n / h.block, h.block]));
        let mut r = Rng::from_state(hash2(0x9E37_79B9, batch.first_sequence));
        let plan = TrainPlan::sample(&h, codes.clone(), &mut || r.uniform());
        let full = lm.forward_train(batch.input.clone(), codes, &plan).token_logp;
        let full: Vec<f32> = full.into_data().convert::<f32>().try_into_vec().unwrap();
        let mut reader = CacheReader::open(&cache).unwrap();
        let (mut ids, mut q) = (Vec::new(), Vec::new());
        for s in 2..4 {
            let rec = reader.read(s).unwrap();
            ids.extend(rec.ids);
            q.extend(rec.weights);
        }
        let want = 0.5 * dense_kl(&full, &ids, &q, 2 * n, 256, 8);
        let got = f64::from(extra.into_scalar::<f32>());
        assert!((got - want).abs() < 1e-5, "{selection:?}: mode {got}, dense {want}");
    }
}

#[test]
fn the_mode_trains_and_logs_its_fields() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = run_config(dir.path(), "t", 3 * 4 * SEQ as u64);
    let cache = cache_for(&cfg, dir.path(), Selection::TopK, 16);
    cfg.mode.name = "distill".into();
    cfg.mode.params.insert("cache".into(), cache.to_string_lossy().to_string().into());
    cfg.mode.params.insert("weight".into(), 0.7.into());
    // The run is 3 steps: log every step so the mode's fields reach a step line.
    cfg.log.log_every = 1;
    let summary = Trainer::<HybridKind>::new(&cfg, &RunOptions::default())
        .unwrap()
        .run(&RunOptions::default(), &SystemClock::new())
        .unwrap();
    assert!(summary.final_train_loss.is_some_and(f64::is_finite));
    let log = std::fs::read_to_string(cfg.out_dir.join("metrics.jsonl")).unwrap();
    assert!(log.contains("distill_weight"), "{log}");
    // A sequence the cache does not hold stops the run rather than training on nothing.
    let mut short = cfg.clone();
    short.out_dir = dir.path().join("short");
    short.budget.tokens = Some(8 * 4 * SEQ as u64);
    let result = std::panic::catch_unwind(|| {
        Trainer::<HybridKind>::new(&short, &RunOptions::default())
            .unwrap()
            .run(&RunOptions::default(), &SystemClock::new())
    });
    assert!(result.is_err(), "a run past the cache must stop");
}

#[test]
fn a_cache_scored_on_other_windows_is_refused() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let cfg = run_config(dir.path(), "w", 1 << 30);
    let cache = cache_for(&cfg, dir.path(), Selection::TopK, 4);
    let device = Device::flex();
    let mut other = cfg.clone();
    other.seed += 1;
    let rows = Corpus::open(&other.data).unwrap().read_train(other.seed, 0, 2).unwrap();
    let batch = Batch::from_windows(&rows, &device, 0, 0);
    let mut mode = DistillMode::open(&cache, 1.0).unwrap();
    let mut rng = Rng::new(0);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut cx = ModeCx { step: 0, progress: 0.0, tokens: 0, rng: &mut rng, device: &device };
        TrainMode::<HybridKind>::transform_inputs(&mut mode, &mut cx, batch)
    }));
    assert!(result.is_err());
    let _ = fingerprint(&[1, 2, 3]);
}

#[test]
fn the_mode_is_registered_for_the_hybrid_only() {
    let kinds = ncm_train::registry::KINDS;
    let modes = |name: &str| (kinds.iter().find(|k| k.name == name).unwrap().modes)();
    assert!(modes("hybrid").contains(&"distill"));
    assert!(!modes("tok").contains(&"distill"));
}

/// The cache is aligned with the student: the hybrid's token decoder at position i predicts
/// token i from tokens before it, which is the teacher's distribution after `input[..i]` (the
/// teacher's output at position i - 1). Position 0 has no context and carries no weight.
#[test]
fn the_cache_is_aligned_with_the_students_positions() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let cfg = run_config(dir.path(), "a", 1 << 30);
    let cache = cache_for(&cfg, dir.path(), Selection::TopK, 3);
    let device = ncm_train::trainer::base_device(cfg.float_dtype().unwrap());
    let (teacher, _) =
        load_teacher(&dir.path().join("teacher.safetensors"), &device, cfg.float_dtype().unwrap())
            .unwrap();
    let corpus = Corpus::open(&cfg.data).unwrap();
    let rows = corpus.read_train(cfg.seed, 0, 3).unwrap();
    let mut reader = CacheReader::open(&cache).unwrap();
    for (s, row) in rows.iter().enumerate() {
        let rec = reader.read(s as u64).unwrap();
        let k = reader.header().k;
        assert!(rec.weights[..k].iter().all(|&w| w == 0.0), "position 0 carries no weight");
        for i in 1..12 {
            // The teacher run on input[..i]: its last position predicts token i.
            let prefix: Vec<i32> = row[..i].iter().map(|&t| t as i32).collect();
            let prefix = Tensor::<2, Int>::from_data(TensorData::new(prefix, [1, i]), &device);
            let logits = teacher.forward(prefix, None);
            let last = logits.narrow(1, i - 1, 1).reshape([1, 256]);
            let argmax = last.argmax(1).into_data().convert::<i32>().try_into_vec::<i32>().unwrap();
            assert_eq!(i32::from(rec.ids[i * k]), argmax[0], "sequence {s}, position {i}");
            // The top-1 entry is the heaviest.
            let top = rec.weights[i * k..(i + 1) * k].iter().cloned().fold(0.0f32, f32::max);
            assert_eq!(rec.weights[i * k], top);
        }
        // Where the student's distribution is the cached one, the KL is zero.
        let q = Tensor::<3>::from_data(TensorData::new(rec.weights.clone(), [1, SEQ, k]), &device);
        let logp = q.clone().clamp_min(1e-30).log();
        assert!(sparse_kl(logp, q, None).into_scalar::<f32>().abs() < 1e-6);
    }
}

/// With a selection mask only the selected positions count, and the mean is over them.
#[test]
fn the_selected_positions_average_only_themselves() {
    let device = Device::flex();
    let (b, n, k) = (2usize, 6usize, 3usize);
    let logp = Tensor::<3>::random([b, n, k], Distribution::Normal(-2.0, 0.5), &device);
    let q = log_softmax(Tensor::<3>::random([b, n, k], Distribution::Normal(0.0, 1.0), &device), 2)
        .exp();
    let flags: Vec<f32> = (0..b * n).map(|i| f32::from(u8::from(i % 3 == 0))).collect();
    let sel = Tensor::<3>::from_data(TensorData::new(flags.clone(), [b, n, 1]), &device);
    let got = sparse_kl(logp.clone(), q.clone(), Some(sel)).into_scalar::<f32>();
    let (lp, qq): (Vec<f32>, Vec<f32>) = (
        logp.into_data().convert::<f32>().try_into_vec().unwrap(),
        q.into_data().convert::<f32>().try_into_vec().unwrap(),
    );
    let (mut sum, mut count) = (0.0f64, 0.0f64);
    for (p, f) in flags.iter().enumerate() {
        if *f > 0.0 {
            count += 1.0;
            for j in 0..k {
                let (qv, lv) = (f64::from(qq[p * k + j]), f64::from(lp[p * k + j]));
                sum += qv * (qv.ln() - lv);
            }
        }
    }
    assert!((f64::from(got) - sum / count).abs() < 1e-5);
}

/// A cache from a teacher of another vocabulary stops the run (its ids may be out of range for
/// the student; the forward clamps them so the gather stays in bounds, and the mode refuses).
#[test]
fn a_cache_of_another_vocabulary_is_refused() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let cfg = run_config(dir.path(), "v", 1 << 30);
    let cache = cache_with(&cfg, dir.path(), Selection::TopK, 4, 300);
    let device = ncm_train::trainer::base_device(cfg.float_dtype().unwrap());
    let model = HybridKind::build(&cfg, &device).unwrap();
    let rows = Corpus::open(&cfg.data).unwrap().read_train(cfg.seed, 0, 2).unwrap();
    let batch = Batch::from_windows(&rows, &device, 0, 0);
    let mut mode = DistillMode::open(&cache, 1.0).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut rng = Rng::new(0);
        let mut cx = ModeCx { step: 0, progress: 0.0, tokens: 0, rng: &mut rng, device: &device };
        let batch = TrainMode::<HybridKind>::transform_inputs(&mut mode, &mut cx, batch);
        let out = HybridKind::forward(&model, &batch, None);
        TrainMode::<HybridKind>::extra_loss(&mut mode, &mut cx, &out, &batch)
    }));
    let message = result.err().map(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
    });
    assert!(
        message.flatten().is_some_and(|m| m.contains("vocabulary")),
        "the forward must survive and the mode must name the vocabulary"
    );
}
