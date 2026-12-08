//! The trainable chunk scan of the gated delta rule ([`ncm_model::kernels::delta_states`], used
//! by [`ncm_model::delta::delta_chunk_scan`] on CUDA) against the eager per-chunk loop: the
//! outputs, the final state and the gradients of every input; and the whole
//! [`ncm_model::delta::delta_rule_chunked`] on bf16 inputs against the f32 reference.
#![cfg(all(feature = "cuda", feature = "train"))]

use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Distribution, FloatDType, Tensor};
use ncm_model::delta::{delta_chunk_scan, delta_chunk_scan_eager, delta_rule_chunked};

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

fn device() -> Device {
    Device::cuda(0).autodiff()
}

/// `got` against `want`, relative to the larger of `want`'s largest entry and 1. The CUDA f32
/// matmuls (of the reference, and the chunk-parallel products) run on TF32 tensor cores, so
/// agreement is to about 1e-3.
fn assert_close<const D: usize>(name: &str, got: Tensor<D>, want: Tensor<D>, tol: f32) {
    let err = max_abs(got - want.clone());
    let scale = max_abs(want).max(1.0);
    eprintln!("{name}: max error {err} (scale {scale})");
    assert!(err < tol * scale, "{name}: max error {err} (scale {scale})");
}

/// Chunk tensors shaped as `delta_rule_chunked` makes them: `b, h, n` chunks of `c` rows.
fn check_scan(b: usize, h: usize, n: usize, c: usize, dk: usize, dv: usize) {
    let device = device();
    device.seed((b * 1000 + n * 100 + c * 10 + dk + dv) as u64);
    let rand = |s: [usize; 5], std: f64| {
        Tensor::<5>::random(s, Distribution::Normal(0.0, std), &device).require_grad()
    };
    let scale = 1.0 / (dk as f64).sqrt();
    let values = rand([b, h, n, c, dv], 1.0);
    let w = rand([b, h, n, c, dk], scale);
    let qk = rand([b, h, n, c, c], scale);
    let qg = rand([b, h, n, c, dk], scale);
    let k_out = rand([b, h, n, c, dk], scale);
    let carry =
        Tensor::<4>::random([b, h, n, 1], Distribution::Uniform(0.3, 1.0), &device).require_grad();
    let state =
        Tensor::<4>::random([b, h, dk, dv], Distribution::Normal(0.0, 1.0), &device).require_grad();
    let inputs = || {
        (
            values.clone(),
            w.clone(),
            qk.clone(),
            qg.clone(),
            k_out.clone(),
            carry.clone(),
            state.clone(),
        )
    };
    let (v, w_, a, g, k, cy, s) = inputs();
    let (out, last) = delta_chunk_scan(v, w_, a, g, k, cy, s);
    let (v, w_, a, g, k, cy, s) = inputs();
    let (want_out, want_last) = delta_chunk_scan_eager(v, w_, a, g, k, cy, s);
    assert_eq!(out.dims(), [b, h, n * c, dv]);
    assert_close("out", out.clone(), want_out.clone(), 5e-3);
    assert_close("state", last.clone(), want_last.clone(), 5e-3);

    let wo = Tensor::<4>::random([b, h, n * c, dv], Distribution::Normal(0.0, 1.0), &device);
    let ws = Tensor::<4>::random([b, h, dk, dv], Distribution::Normal(0.0, 1.0), &device);
    let loss = |o: Tensor<4>, s: Tensor<4>| (o * wo.clone()).sum() + (s * ws.clone()).sum();
    let g_got = loss(out, last).backward();
    let g_want = loss(want_out, want_last).backward();
    for (name, t) in [("values", &values), ("w", &w), ("qk", &qk), ("qg", &qg), ("k_out", &k_out)] {
        let a = t.grad(&g_got).unwrap_or_else(|| panic!("no {name} gradient"));
        let r = t.grad(&g_want).expect("reference gradient");
        assert_close(name, a, r, 1e-2);
    }
    let a = carry.grad(&g_got).expect("no carry gradient");
    let r = carry.grad(&g_want).expect("reference gradient");
    assert_close("carry", a, r, 1e-2);
    let a = state.grad(&g_got).expect("no state gradient");
    let r = state.grad(&g_want).expect("reference gradient");
    assert_close("initial state", a, r, 1e-2);
}

#[test]
fn trainable_scan_matches_the_eager_loop() {
    let _serial = serial();
    check_scan(2, 3, 4, 16, 32, 32);
}

#[test]
fn trainable_scan_one_chunk() {
    let _serial = serial();
    check_scan(1, 2, 1, 8, 16, 16);
}

#[test]
fn trainable_scan_keys_wider_than_values() {
    let _serial = serial();
    // dv = 12: column groups of 4.
    check_scan(1, 2, 5, 8, 24, 12);
}

#[test]
fn trainable_scan_values_wider_than_keys() {
    let _serial = serial();
    check_scan(1, 1, 3, 16, 16, 40);
}

#[test]
fn trainable_scan_at_model_shapes() {
    let _serial = serial();
    // The 250M hybrid's heads: dk = dv = 64, 64-token chunks, 4k tokens.
    check_scan(1, 2, 64, 64, 64, 64);
}

/// The whole chunked rule on bf16 inputs (cast from f32 leaves, so the gradients reach them
/// through the casts) against the same rule in f32 with the eager loop
/// (`set_fused_kernels(false)`): outputs, final state and every input's gradient.
fn check_rule(b: usize, h: usize, t: usize, dk: usize, dv: usize, chunk: usize) {
    let device = device();
    device.seed((t * 10 + dk) as u64);
    let normal = Distribution::Normal(0.0, 1.0);
    let unit = |x: Tensor<4>| {
        let n = x.clone().square().sum_dim(3).sqrt();
        x / n
    };
    let q = unit(Tensor::random([b, h, t, dk], normal, &device)).detach().require_grad();
    let k = unit(Tensor::random([b, h, t, dk], normal, &device)).detach().require_grad();
    let v = Tensor::<4>::random([b, h, t, dv], normal, &device).require_grad();
    let g =
        Tensor::<3>::random([b, h, t], Distribution::Uniform(-1.0, 0.0), &device).require_grad();
    let beta = sigmoid(Tensor::<3>::random([b, h, t], normal, &device)).detach().require_grad();
    let s0 = Tensor::<4>::random([b, h, dk, dv], normal, &device).require_grad();
    let bf = |x: &Tensor<4>| x.clone().cast(FloatDType::BF16);
    let bf3 = |x: &Tensor<3>| x.clone().cast(FloatDType::BF16);
    let f = |x: Tensor<4>| x.cast(FloatDType::F32);
    // The f32 reference sees the same bf16-rounded inputs.
    let r4 = |x: &Tensor<4>| f(bf(x));
    let r3 = |x: &Tensor<3>| bf3(x).cast(FloatDType::F32);

    let (out, state) =
        delta_rule_chunked(bf(&q), bf(&k), bf(&v), bf3(&g), bf3(&beta), bf(&s0), chunk);
    assert_eq!(out.dims(), [b, h, t, dv]);
    ncm_model::fused::set_fused_kernels(false);
    let (want_out, want_state) =
        delta_rule_chunked(r4(&q), r4(&k), r4(&v), r3(&g), r3(&beta), r4(&s0), chunk);
    ncm_model::fused::set_fused_kernels(true);
    let (out, state) = (f(out), f(state));
    // One bf16 rounding of the results.
    assert_close("out", out.clone(), want_out.clone(), 1e-2);
    assert_close("state", state.clone(), want_state.clone(), 1e-2);

    let wo = Tensor::<4>::random([b, h, t, dv], normal, &device);
    let ws = Tensor::<4>::random([b, h, dk, dv], normal, &device);
    let loss = |o: Tensor<4>, s: Tensor<4>| (o * wo.clone()).sum() + (s * ws.clone()).sum();
    let g_got = loss(out, state).backward();
    let g_want = loss(want_out, want_state).backward();
    for (name, x) in [("q", &q), ("k", &k), ("v", &v), ("s0", &s0)] {
        let a = x.grad(&g_got).unwrap_or_else(|| panic!("no {name} gradient"));
        let r = x.grad(&g_want).expect("reference gradient");
        // bf16 gradients at the casts: a few roundings.
        assert_close(name, f(a), r, 3e-2);
    }
    for (name, x) in [("g", &g), ("beta", &beta)] {
        let a = x.grad(&g_got).unwrap_or_else(|| panic!("no {name} gradient"));
        let r = x.grad(&g_want).expect("reference gradient");
        assert_close(name, a.cast(FloatDType::F32), r, 3e-2);
    }
}

#[test]
fn bf16_rule_matches_f32_reference() {
    let _serial = serial();
    check_rule(2, 2, 96, 32, 32, 32);
}

#[test]
fn bf16_rule_padded_tail() {
    let _serial = serial();
    // 70 tokens in chunks of 32: the third chunk is 6 tokens and 26 padding rows; dk != dv.
    check_rule(1, 2, 70, 32, 16, 32);
}

#[test]
fn bf16_rule_single_chunk() {
    let _serial = serial();
    check_rule(1, 1, 20, 16, 16, 64);
}

/// The trainable path keeps the graph: a loss through the chunked rule reaches every input,
/// and the fused and eager paths give the same gradient norms.
#[test]
fn gradients_reach_every_input() {
    let _serial = serial();
    let device = device();
    device.seed(5);
    let (b, h, t, d) = (1, 2, 64, 16);
    let normal = Distribution::Normal(0.0, 1.0);
    let x = Tensor::<4>::random([b, h, t, d], normal, &device).require_grad();
    let unit = |x: Tensor<4>| {
        let n = x.clone().square().sum_dim(3).sqrt();
        x / n
    };
    let s0 = Tensor::<4>::zeros([b, h, d, d], &device);
    // Each run builds its inputs from `x` afresh: a backward consumes the graph it walks, so the
    // two runs must not share intermediate nodes.
    let run = |fused: bool| {
        let q = unit(x.clone());
        let k = unit(x.clone().flip([2]));
        let v = x.clone().mul_scalar(0.5);
        let g = x.clone().sum_dim(3).squeeze_dim::<3>(3).tanh().mul_scalar(0.5).sub_scalar(0.5);
        let beta = sigmoid(x.clone().mean_dim(3).squeeze_dim::<3>(3));
        ncm_model::fused::set_fused_kernels(fused);
        let (o, s) = delta_rule_chunked(q, k, v, g, beta, s0.clone(), 16);
        ncm_model::fused::set_fused_kernels(true);
        let grads = (o.square().sum() + s.sum()).backward();
        x.grad(&grads).expect("the graph reaches the input")
    };
    let (a, r) = (run(true), run(false));
    assert!(max_abs(a.clone()) > 0.0, "zero gradient");
    assert_close("x", a, r, 1e-2);
}

/// The recomputed delta rule ([`ncm_model::kernels::delta_rule_recompute`]: no intermediates
/// kept, the forward rerun in the backward pass) against [`delta_rule_chunked`] with its graph:
/// outputs and the gradients of every input, f32 and bf16.
fn check_recompute(dtype: FloatDType, b: usize, h: usize, t: usize, dk: usize, dv: usize) {
    let device = device();
    device.seed((t * 7 + dk + dv) as u64);
    let normal = Distribution::Normal(0.0, 1.0);
    let unit = |x: Tensor<4>| {
        let n = x.clone().square().sum_dim(3).sqrt();
        x / n
    };
    let q = unit(Tensor::random([b, h, t, dk], normal, &device)).detach().require_grad();
    let k = unit(Tensor::random([b, h, t, dk], normal, &device)).detach().require_grad();
    let v = Tensor::<4>::random([b, h, t, dv], normal, &device).require_grad();
    let g =
        Tensor::<3>::random([b, h, t], Distribution::Uniform(-1.0, 0.0), &device).require_grad();
    let beta = sigmoid(Tensor::<3>::random([b, h, t], normal, &device)).detach().require_grad();
    let c4 = |x: &Tensor<4>| x.clone().cast(dtype);
    let c3 = |x: &Tensor<3>| x.clone().cast(dtype);
    let chunk = 32;
    let got =
        ncm_model::kernels::delta_rule_recompute(c4(&q), c4(&k), c4(&v), c3(&g), c3(&beta), chunk);
    let s0 = Tensor::<4>::zeros([b, h, dk, dv], &device).cast(dtype);
    let (want, _) = delta_rule_chunked(c4(&q), c4(&k), c4(&v), c3(&g), c3(&beta), s0, chunk);
    let f = |x: Tensor<4>| x.cast(FloatDType::F32);
    assert_close("out", f(got.clone()), f(want.clone()), 1e-2);
    let w = Tensor::<4>::random([b, h, t, dv], normal, &device).cast(dtype);
    let g_got = (got * w.clone()).sum().backward();
    let g_want = (want * w).sum().backward();
    for (name, x) in [("q", &q), ("k", &k), ("v", &v)] {
        let a = x.grad(&g_got).unwrap_or_else(|| panic!("no {name} gradient"));
        let r = x.grad(&g_want).expect("reference gradient");
        assert_close(name, f(a), f(r), 2e-2);
    }
    for (name, x) in [("g", &g), ("beta", &beta)] {
        let a = x.grad(&g_got).unwrap_or_else(|| panic!("no {name} gradient"));
        let r = x.grad(&g_want).expect("reference gradient");
        assert_close(name, a.cast(FloatDType::F32), r.cast(FloatDType::F32), 2e-2);
    }
}

#[test]
fn recomputed_rule_matches_the_graph_f32() {
    let _serial = serial();
    check_recompute(FloatDType::F32, 2, 2, 96, 32, 32);
    // A padded tail and dk != dv.
    check_recompute(FloatDType::F32, 1, 2, 70, 32, 16);
}

#[test]
fn recomputed_rule_matches_the_graph_bf16() {
    let _serial = serial();
    check_recompute(FloatDType::BF16, 2, 2, 96, 32, 32);
}
