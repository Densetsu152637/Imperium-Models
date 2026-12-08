//! The hybrid's experiment hooks on CUDA ([`ncm_model::hybrid::HybridLm::forward_train_hooked`]):
//! block-AR mode, the block-subset mask, the encoder input transform, and the sparse and
//! chunked logits outputs, each against the plain training forward or dense maths.
//!
//! Runs on CUDA with `--features cuda,train`, and on the CPU backend without features. The
//! tests share the device's random stream (weight init), so they run one at a time: a test
//! seeding and building a model while another does would change the other's weights.

use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Distribution, Int, Tensor, TensorData};
use ncm_model::hybrid::{HybridLm, TrainHooks, TrainPlan, chunked_logsumexp};
use ncm_model::{NcmConfig, tiny_hybrid, tiny_v2};

const TOL: f32 = 1e-5;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(all(feature = "cuda", feature = "train"))]
fn test_device() -> Device {
    Device::cuda(0).autodiff()
}

#[cfg(not(all(feature = "cuda", feature = "train")))]
fn test_device() -> Device {
    Device::flex()
}
const B: usize = 2;
const NB: usize = 6;

struct Setup {
    cfg: NcmConfig,
    device: Device,
    model: HybridLm,
    toks: Tensor<2, Int>,
    codes: Tensor<2, Int>,
    l: usize,
}

fn setup(block_ar: bool) -> Setup {
    let mut cfg = tiny_hybrid(tiny_v2(2, 2, 4));
    cfg.hybrid.as_mut().expect("hybrid").block_ar = block_ar;
    let device = test_device();
    device.seed(3);
    let model = HybridLm::new(&cfg, &device);
    let l = cfg.hybrid.as_ref().expect("hybrid").block;
    let n = NB * l;
    let toks: Vec<i32> = (0..B * n).map(|i| ((i * 7919 + i / 5) % cfg.vocab_size) as i32).collect();
    let toks = Tensor::<2, Int>::from_data(TensorData::new(toks, [B, n]), &device);
    let codes = model.tokenizer().encode(toks.clone().reshape([B * NB, l]));
    Setup { cfg, device, model, toks, codes, l }
}

fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().expect("floats")
}

fn scalar(t: Tensor<1>) -> f32 {
    host(t)[0]
}

fn assert_close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(worst < TOL, "{what}: largest difference {worst}");
}

/// A plan with known prefixes of varied length and a mix of zero-ẑ blocks.
fn mixed_plan(s: &Setup) -> TrainPlan {
    let mut plan = TrainPlan::exact(s.codes.clone());
    plan.known = (0..B * NB).map(|i| [0, 3, 1, 0, 5, 2][i % 6]).collect();
    plan.zero = (0..B * NB).map(|i| i % 3 == 0).collect();
    plan
}

/// Block-AR training equals the joint model's token-decoder loss with ẑ forced to 0, and has
/// no code loss.
#[test]
fn block_ar_loss_equals_the_joint_loss_with_zero_reconstruction() {
    let _serial = serial();
    // The same weights in both modes (a second seeded build would not reproduce them).
    let joint = setup(false);
    let ar_model = joint.model.clone().with_block_ar(true);
    let mut plan = mixed_plan(&joint);
    plan.zero = vec![true; B * NB];
    let out = joint.model.forward_train_targets(joint.toks.clone(), joint.codes.clone(), &plan);
    let reference = joint.model.loss_targets(&out, joint.toks.clone(), joint.codes.clone(), &plan);

    // The AR model ignores the plan's zero flags.
    let mut ar_plan = mixed_plan(&joint);
    ar_plan.zero = vec![false; B * NB];
    let (toks, codes) = (joint.toks.clone(), joint.codes.clone());
    let out = ar_model.forward_train_targets(toks.clone(), codes.clone(), &ar_plan);
    assert!(out.code_logits.is_empty(), "no generator in block-AR mode");
    let loss = ar_model.loss_targets(&out, toks.clone(), codes.clone(), &ar_plan);
    let (a, r) = (scalar(loss.token), scalar(reference.token));
    assert!((a - r).abs() < TOL, "block-AR token loss {a} joint (z = 0) {r}");
    assert_eq!(scalar(loss.code), 0.0);

    // The full forward agrees as well.
    let out = ar_model.forward_train(toks.clone(), codes.clone(), &ar_plan);
    let loss = ar_model.loss(&out, toks, codes, &ar_plan);
    assert!((scalar(loss.token) - r).abs() < TOL, "block-AR full forward");
}

/// A mask selecting every block reproduces the full loss; a partial mask gives, at the selected
/// blocks, the full run's values, and zero elsewhere.
#[test]
fn the_block_mask_matches_the_full_forward() {
    let _serial = serial();
    let s = setup(false);
    let plan = mixed_plan(&s);
    let full = s.model.forward_train_targets(s.toks.clone(), s.codes.clone(), &plan);
    let reference = s.model.loss_targets(&full, s.toks.clone(), s.codes.clone(), &plan);
    let full_logp = host(full.token_target_logp.clone());

    let all = plan_with(&s, vec![true; B * NB]);
    let out =
        s.model.forward_train_hooked(s.toks.clone(), s.codes.clone(), &all, &TrainHooks::default());
    let masked = s.model.loss_hooked(&out, s.toks.clone(), s.codes.clone(), &all);
    let (a, r) = (scalar(masked.token), scalar(reference.token));
    assert!((a - r).abs() < TOL, "full mask loss {a} full {r}");
    assert!((scalar(masked.code) - scalar(reference.code)).abs() < TOL, "code loss");
    assert_close(&host(out.token_target_logp), &full_logp, "full mask log-probabilities");

    // Rows with different selections (two groups), one block run of each kind.
    let select: Vec<bool> =
        [[true, false, true, true, false, true], [false, true, true, false, true, false]].concat();
    let part = plan_with(&s, select.clone());
    let out = s.model.forward_train_hooked(
        s.toks.clone(),
        s.codes.clone(),
        &part,
        &TrainHooks::default(),
    );
    let (n, l) = (NB * s.l, s.l);
    let got = host(out.token_target_logp.clone());
    for row in 0..B {
        for t in 0..n {
            let (g, f) = (got[row * n + t], full_logp[row * n + t]);
            let expect = if select[row * NB + t / l] { f } else { 0.0 };
            assert!((g - expect).abs() < TOL, "row {row} token {t}: {g} vs {expect}");
        }
    }
    // The masked loss is the full run's log-probabilities averaged over the selected, supervised
    // positions.
    let (mut sum, mut count) = (0.0f32, 0.0f32);
    for row in 0..B {
        for t in 0..n {
            let blk = t / l;
            if select[row * NB + blk] && t % l >= plan.known[row * NB + blk] {
                sum -= full_logp[row * n + t];
                count += 1.0;
            }
        }
    }
    let loss = s.model.loss_hooked(&out, s.toks.clone(), s.codes.clone(), &part);
    assert!((scalar(loss.token) - sum / count).abs() < TOL, "masked loss");

    // Nothing selected: zero loss, no failure.
    let none = plan_with(&s, vec![false; B * NB]);
    let out = s.model.forward_train_hooked(
        s.toks.clone(),
        s.codes.clone(),
        &none,
        &TrainHooks::default(),
    );
    let loss = s.model.loss_hooked(&out, s.toks.clone(), s.codes.clone(), &none);
    assert_eq!(scalar(loss.token), 0.0);
}

fn plan_with(s: &Setup, select: Vec<bool>) -> TrainPlan {
    mixed_plan(s).with_select(select)
}

/// The encoder input transform: the identity changes nothing, scaling does.
#[test]
fn the_input_transform_reaches_the_encoder_only() {
    let _serial = serial();
    let s = setup(false);
    let plan = mixed_plan(&s);
    let base = s.model.forward_train_targets(s.toks.clone(), s.codes.clone(), &plan);
    let base = host(base.token_target_logp);
    let identity = |x: Tensor<3>| x;
    let hooks = TrainHooks { input_transform: Some(&identity), ..TrainHooks::default() };
    let out = s.model.forward_train_hooked(s.toks.clone(), s.codes.clone(), &plan, &hooks);
    assert_close(&host(out.token_target_logp), &base, "identity transform");

    let scale = |x: Tensor<3>| x * 0.3;
    let hooks = TrainHooks { input_transform: Some(&scale), ..TrainHooks::default() };
    let out = s.model.forward_train_hooked(s.toks.clone(), s.codes.clone(), &plan, &hooks);
    let moved = host(out.token_target_logp);
    let worst = moved.iter().zip(&base).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst > 1e-4, "a scaled encoder input must change the log-probabilities");
}

/// The chunked logsumexp and the sparse gather equal dense log-softmax.
#[test]
fn chunked_logsumexp_and_sparse_gather_match_dense_log_softmax() {
    let _serial = serial();
    let s = setup(false);
    let device = &s.device;
    let logits = Tensor::<3>::random([2, 5, 50], Distribution::Normal(0.0, 4.0), device);
    let lse = host(chunked_logsumexp(logits.clone(), 7));
    let lse_dense: Vec<f32> = {
        let lp = log_softmax(logits.clone(), 2);
        host((logits.clone() - lp).narrow(2, 0, 1).reshape([2, 5]))
    };
    assert_close(&lse, &lse_dense, "chunked logsumexp");

    // Through the model: hidden states of the decoder, vocabulary-head logits in chunks.
    let plan = mixed_plan(&s);
    let n = NB * s.l;
    let k = 4;
    let ids: Vec<i32> = (0..B * n * k).map(|i| ((i * 31 + 7) % s.cfg.vocab_size) as i32).collect();
    let ids = Tensor::<3, Int>::from_data(TensorData::new(ids, [B, n, k]), device);
    let hooks = TrainHooks { hidden: true, sparse_ids: Some(ids.clone()), ..TrainHooks::default() };
    let out = s.model.forward_train_hooked(s.toks.clone(), s.codes.clone(), &plan, &hooks);
    let hidden = out.hidden.expect("hidden state");
    let (logp, norm) = s.model.vocab_sparse_logp(&hidden, &ids, 9, 11);
    let full = s.model.vocab_logits_chunk(&hidden, 0, n);
    let dense = log_softmax(full.clone(), 2).gather(2, ids.clone());
    assert_close(&host(logp), &host(dense), "sparse vocab log-probabilities");
    let norm_dense = host((full.clone() - log_softmax(full, 2)).narrow(2, 0, 1).reshape([B, n]));
    assert_close(&host(norm), &norm_dense, "sparse normalisers");

    // The mixture's sparse log-probabilities equal the full forward's, gathered.
    let full = s.model.forward_train(s.toks.clone(), s.codes.clone(), &plan);
    let dense = full.token_logp.gather(2, ids);
    assert_close(&host(out.sparse_logp.expect("sparse")), &host(dense), "mixture at ids");
}

/// A masked run's hidden states are zero at unselected blocks.
#[test]
fn unselected_blocks_have_zero_outputs() {
    let _serial = serial();
    let s = setup(false);
    let mut select = vec![true; B * NB];
    select[1] = false;
    let plan = plan_with(&s, select);
    let hooks = TrainHooks { hidden: true, ..TrainHooks::default() };
    let out = s.model.forward_train_hooked(s.toks.clone(), s.codes.clone(), &plan, &hooks);
    let hidden = out.hidden.expect("hidden");
    let block = hidden.narrow(1, s.l, s.l).narrow(0, 0, 1);
    assert!(host(block.abs()).iter().all(|&v| v == 0.0));
}
