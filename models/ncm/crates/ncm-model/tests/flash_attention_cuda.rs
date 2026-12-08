//! The memory-efficient training attention ([`ncm_model::kernels::flash_attention`]) against
//! dense reference maths on CUDA: the output and the gradients of the queries, keys and values,
//! for causal, sliding-window and sparse-retrieval (per-query block selection) masks, grouped
//! query heads, unequal key and value widths, in f32 and on bf16 inputs; and the token
//! baseline's training loss and gradients with the fused path against the reference path.
#![cfg(all(feature = "cuda", feature = "train"))]

use burn::module::Module;
use burn::tensor::activation::{log_softmax, softmax};
use burn::tensor::{Bool, Device, Distribution, FloatDType, Int, Tensor, TensorData};
use ncm_model::kernels::{FlashMask, flash_attention};

fn max_abs<const D: usize>(t: Tensor<D>) -> f32 {
    t.abs().max().into_scalar()
}

/// The fused-kernel switch is process-wide and some tests flip it, so the tests of this file run
/// one at a time; the guard also turns the kernels back on if a test panics with them off.
fn serial() -> Serial {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    Serial(LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

struct Serial(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl Drop for Serial {
    fn drop(&mut self) {
        ncm_model::fused::set_fused_kernels(true);
    }
}

fn assert_close<const D: usize>(name: &str, got: Tensor<D>, want: Tensor<D>, tol: f32) {
    let err = max_abs(got - want.clone());
    let scale = max_abs(want).max(1.0);
    eprintln!("{name}: max error {err} (scale {scale})");
    assert!(err < tol * scale, "{name}: max error {err} (scale {scale})");
}

struct Case {
    b: usize,
    h: usize,
    kvh: usize,
    t: usize,
    dq: usize,
    dv: usize,
    window: usize,
    /// Sparse retrieval: (local, block), with a pseudo-random selection.
    retrieval: Option<(usize, usize)>,
}

/// The selection `[B, T, nb]` (1: selected) a case's queries use: a pseudo-random third of the
/// blocks (the mask only reads blocks at least `local` old).
fn selection(c: &Case) -> Option<Vec<i32>> {
    let (_, block) = c.retrieval?;
    let nb = c.t.div_ceil(block);
    Some(
        (0..c.b * c.t * nb)
            .map(|i| i32::from((i.wrapping_mul(2_654_435_761) >> 7) % 3 == 0))
            .collect(),
    )
}

/// `[B, 1, T, S]` mask, `true` where the key is hidden, built on the host.
fn hidden(c: &Case, sel: Option<&[i32]>, device: &Device) -> Tensor<4, Bool> {
    let mut out = vec![false; c.b * c.t * c.t];
    for b in 0..c.b {
        for i in 0..c.t {
            for j in 0..c.t {
                let mut vis = j <= i;
                if vis {
                    let age = i - j;
                    if c.window > 0 && age >= c.window {
                        vis = false;
                    }
                    if let (Some((local, block)), Some(sel)) = (c.retrieval, sel)
                        && age >= local
                    {
                        let nb = c.t.div_ceil(block);
                        vis = sel[(b * c.t + i) * nb + j / block] != 0;
                    }
                }
                out[(b * c.t + i) * c.t + j] = !vis;
            }
        }
    }
    Tensor::<4, Bool>::from_data(TensorData::new(out, [c.b, 1, c.t, c.t]), device)
}

/// Dense reference: grouped heads expanded, scores masked at -inf, softmax, values.
fn reference(
    c: &Case,
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    mask: Tensor<4, Bool>,
    scale: f64,
) -> Tensor<4> {
    let g = c.h / c.kvh;
    let expand = |x: Tensor<4>| {
        let [b, kvh, s, d] = x.dims();
        x.unsqueeze_dim::<5>(2).expand([b, kvh, g, s, d]).reshape([b, kvh * g, s, d])
    };
    let scores = q.matmul(expand(k).swap_dims(2, 3)) * scale;
    let mask = mask.expand([c.b, c.h, c.t, c.t]);
    softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 3).matmul(expand(v))
}

/// Output and gradients of the fused op against the reference. `bf16`: the op runs on bf16
/// casts of the inputs, the reference in f32 on the same rounded values.
fn check(c: Case, bf16: bool) {
    let device = Device::cuda(0).autodiff();
    device.seed((c.t * 31 + c.dq + c.dv) as u64);
    let rand = |s: [usize; 4]| {
        Tensor::<4>::random(s, Distribution::Normal(0.0, 1.0), &device).require_grad()
    };
    let q = rand([c.b, c.h, c.t, c.dq]);
    let k = rand([c.b, c.kvh, c.t, c.dq]);
    let v = rand([c.b, c.kvh, c.t, c.dv]);
    let scale = 1.0 / (c.dq as f64).sqrt();
    let sel_host = selection(&c);
    let sel = sel_host.as_ref().map(|s| {
        let nb = c.t.div_ceil(c.retrieval.expect("retrieval").1);
        Tensor::<3, Int>::from_data(TensorData::new(s.clone(), [c.b, c.t, nb]), &device)
    });
    let (local, block) = c.retrieval.unwrap_or((0, 1));
    let mask = FlashMask { start: 0, window: c.window, local, block };

    let round = |x: &Tensor<4>| {
        if bf16 { x.clone().cast(FloatDType::BF16) } else { x.clone() }
    };
    let f32_ = |x: Tensor<4>| x.cast(FloatDType::F32);
    let got = f32_(flash_attention(round(&q), round(&k), round(&v), sel, mask, scale));
    let r = |x: &Tensor<4>| f32_(round(x));
    let hid = hidden(&c, sel_host.as_deref(), &device);
    let want = reference(&c, r(&q), r(&k), r(&v), hid, scale);
    // f32: the reference's CUDA f32 matmuls run on TF32 (10-bit mantissas), so agreement is to
    // about 1e-3. bf16: one rounding of the output, plus the reference's TF32.
    let (out_tol, grad_tol) = if bf16 { (1.5e-2, 3e-2) } else { (5e-3, 1e-2) };
    assert_close("out", got.clone(), want.clone(), out_tol);

    let w = Tensor::<4>::random([c.b, c.h, c.t, c.dv], Distribution::Normal(0.0, 1.0), &device);
    let g_got = (got * w.clone()).sum().backward();
    let g_want = (want * w).sum().backward();
    for (name, x) in [("q", &q), ("k", &k), ("v", &v)] {
        let a = x.grad(&g_got).unwrap_or_else(|| panic!("no {name} gradient"));
        let b = x.grad(&g_want).expect("reference gradient");
        assert_close(name, a.cast(FloatDType::F32), b, grad_tol);
    }
}

#[test]
fn causal_matches_dense() {
    let _s = serial();
    // Partial row and key tiles (37 = 2 x 16 + 5).
    let c = Case { b: 2, h: 2, kvh: 2, t: 37, dq: 64, dv: 64, window: 0, retrieval: None };
    check(c, false);
}

#[test]
fn sliding_window_grouped_heads_match_dense() {
    let _s = serial();
    // The hybrid encoder's shape in small: two query heads per KV head, a window shorter than a
    // tile and one spanning tiles.
    for window in [9, 40] {
        let c = Case { b: 2, h: 4, kvh: 2, t: 75, dq: 64, dv: 64, window, retrieval: None };
        check(c, false);
    }
}

#[test]
fn retrieval_selection_matches_dense() {
    let _s = serial();
    // Blocks narrower than a key tile (8) and wider (24); unequal key and value widths.
    for block in [8, 24] {
        let retrieval = Some((16, block));
        let c = Case { b: 2, h: 3, kvh: 3, t: 70, dq: 48, dv: 32, window: 0, retrieval };
        check(c, false);
    }
}

#[test]
fn retrieval_at_token_baseline_widths() {
    let _s = serial();
    // The token baseline's heads: 128 + 64 query/key, 128 value; blocks of 16, 32 recent.
    let retrieval = Some((32, 16));
    let c = Case { b: 1, h: 2, kvh: 2, t: 150, dq: 192, dv: 128, window: 0, retrieval };
    check(c, false);
}

#[test]
fn bf16_inputs_match_f32_reference() {
    let _s = serial();
    let retrieval = Some((32, 16));
    let c = Case { b: 1, h: 2, kvh: 2, t: 150, dq: 192, dv: 128, window: 0, retrieval };
    check(c, true);
    let c = Case { b: 1, h: 4, kvh: 2, t: 90, dq: 64, dv: 64, window: 33, retrieval: None };
    check(c, true);
}

/// The token baseline (v2: DeltaNet and sparse retrieval, heads widened to multiples of 16 so the
/// fused path applies) trains to the same loss and gradients with the memory-efficient attention
/// as on the reference path, with a selection active (more candidate blocks than `ret_topk`).
/// CUDA f32 matmuls run on TF32, so both CUDA paths are measured against the same model on the
/// CPU (exact f32): the fused path must be about as close to it as the CUDA reference path is.
#[test]
fn token_baseline_loss_and_gradients_match_reference_path() {
    use ncm_model::{TokenLm, tiny_tok_v2, tiny_v2};
    let _s = serial();
    let device = Device::cuda(0).autodiff();
    let mut v2 = tiny_v2(4, 2, 8);
    v2.ret_nope_dim = 16;
    v2.ret_rope_dim = 16;
    v2.ret_v_dim = 16;
    let cfg = tiny_tok_v2(v2);
    device.seed(5);
    let model = TokenLm::new(&cfg, &device);
    let (b, n) = (2, 64);
    let toks: Vec<i32> = (0..b * (n + 1)).map(|i| ((i * 7919) % cfg.vocab_size) as i32).collect();
    let run = |model: &TokenLm, device: &Device, fused: bool| {
        ncm_model::fused::set_fused_kernels(fused);
        let toks = Tensor::<2, Int>::from_data(TensorData::new(toks.clone(), [b, n + 1]), device);
        let logits = model.forward(toks.clone().narrow(1, 0, n), None);
        let target = toks.narrow(1, 1, n).unsqueeze_dim::<3>(2);
        let loss = log_softmax(logits, 2).gather(2, target).neg().mean();
        let value: f32 = loss.clone().into_scalar();
        let grads = loss.backward();
        let mut out = Vec::new();
        model.visit(&mut Collect { grads: &grads, out: &mut out });
        ncm_model::fused::set_fused_kernels(true);
        (value, out)
    };
    let (a, ga) = run(&model, &device, true);
    let (r, gr) = run(&model, &device, false);
    let cpu = Device::flex().autodiff();
    let (c, gc) = run(&model.clone().fork(&cpu), &cpu, false);
    eprintln!("loss fused {a} reference {r} cpu {c}");
    assert!((a - c).abs() < 2e-3 * c.abs().max(1.0), "fused {a} cpu {c}");
    assert_eq!(ga.len(), gc.len());
    let mut checked = 0;
    for (i, ((a, r), c)) in ga.iter().zip(&gr).zip(&gc).enumerate() {
        if c.is_empty() {
            assert!(a.is_empty() && r.is_empty(), "parameter {i}: gradient on one path only");
            continue;
        }
        let diff = |x: &[f32]| x.iter().zip(c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let scale = c.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-6);
        let (ea, er) = (diff(a), diff(r));
        eprintln!("parameter {i}: fused {ea:.3e}, CUDA reference {er:.3e} (scale {scale:.3e})");
        // As close as the CUDA reference, within a factor for noise; or close outright.
        assert!(ea <= 3.0 * er + 1e-3 * scale, "parameter {i}: fused {ea}, reference {er}");
        checked += 1;
    }
    assert!(checked > 0, "no parameter gradients compared");
}

/// Collects every float parameter's gradient (flattened f32; empty when it has none).
struct Collect<'a> {
    grads: &'a burn::tensor::Gradients,
    out: &'a mut Vec<Vec<f32>>,
}

impl burn::module::ModuleVisitor for Collect<'_> {
    fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<D>>) {
        let g = param.val().grad(self.grads);
        let flat = g.map_or_else(Vec::new, |g| {
            g.cast(FloatDType::F32).into_data().try_to_vec::<f32>().expect("f32 gradient")
        });
        self.out.push(flat);
    }
}

/// Timing at the token baseline's training shape (1 x 8 heads x 4,096, 192/128 wide, blocks of
/// 64, 1,024 recent, two thirds of the blocks selected): forward, and forward plus backward, in
/// bf16. `cargo test --release --features cuda,train --test flash_attention_cuda -- --ignored
/// --nocapture`.
#[test]
#[ignore]
fn time_token_baseline_shape() {
    let _s = serial();
    let mut base = Device::cuda(0);
    base.configure(FloatDType::BF16).ok();
    let device = base.clone().autodiff();
    let (b, h, t, dq, dv, local, block) = (1, 8, 4096, 192, 128, 1024, 64);
    let nb = t / block;
    // Two thirds of the blocks selected: about what top-32 of up to 48 candidates picks.
    let sel: Vec<i32> = (0..b * t * nb)
        .map(|i: usize| i32::from(!(i.wrapping_mul(2_654_435_761) >> 7).is_multiple_of(3)))
        .collect();
    let sel = Tensor::<3, Int>::from_data(TensorData::new(sel, [b, t, nb]), &device);
    let rand = |s: [usize; 4]| {
        Tensor::<4>::random(s, Distribution::Normal(0.0, 1.0), &device).require_grad()
    };
    let (q, k, v) = (rand([b, h, t, dq]), rand([b, h, t, dq]), rand([b, h, t, dv]));
    let mask = FlashMask { start: 0, window: 0, local, block };
    let scale = 1.0 / (dq as f64).sqrt();
    for round in 0..4 {
        base.sync().ok();
        let t0 = std::time::Instant::now();
        let out = flash_attention(q.clone(), k.clone(), v.clone(), Some(sel.clone()), mask, scale);
        base.sync().ok();
        let t1 = std::time::Instant::now();
        let grads = out.sum().backward();
        let _ = q.grad(&grads);
        base.sync().ok();
        let t2 = std::time::Instant::now();
        eprintln!(
            "round {round}: forward {:.1} ms, backward {:.1} ms",
            (t1 - t0).as_secs_f64() * 1e3,
            (t2 - t1).as_secs_f64() * 1e3
        );
    }
}
