//! The memory-efficient training memory attention ([`ncm_model::kernels::memory_attention`])
//! against dense reference maths on CUDA: the output and the gradients of the queries, the
//! sequence keys and values, and the block entries' keys and values.
#![cfg(all(feature = "cuda", feature = "train"))]

/// The tests of this file run one at a time: a GPU test binary never has two GPU jobs in flight.
fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

use burn::tensor::{Device, Distribution, Int, Tensor, TensorData, activation::softmax};

struct Case {
    b: usize,
    kvh: usize,
    groups: usize,
    nb: usize,
    qp: usize,
    e: usize,
    n: usize,
    d: usize,
    windows: Vec<(usize, usize)>,
}

/// Dense reference: every row against all `n + nb e` keys, hidden ones at -inf.
fn reference(
    c: &Case,
    q: Tensor<4>,
    sk: Tensor<4>,
    sv: Tensor<4>,
    ek: Tensor<4>,
    ev: Tensor<4>,
    bias: &[f32],
) -> Tensor<4> {
    let device = q.device();
    let nq = c.nb * c.qp;
    let rows = c.groups * nq;
    let keys = c.n + c.nb * c.e;
    let mut add = vec![0.0f32; c.b * rows * keys];
    for bi in 0..c.b {
        for r in 0..rows {
            let blk = (r % nq) / c.qp;
            for j in 0..keys {
                let v = if j < c.n {
                    let (lo, hi) = c.windows[blk];
                    if j >= lo && j < hi { 0.0 } else { f32::NEG_INFINITY }
                } else {
                    let x = j - c.n;
                    if x / c.e == blk { bias[bi * c.nb * c.e + x] } else { f32::NEG_INFINITY }
                };
                add[(bi * rows + r) * keys + j] = v;
            }
        }
    }
    let add = Tensor::<4>::from_data(TensorData::new(add, [c.b, 1, rows, keys]), &device);
    let k = Tensor::cat(vec![sk, ek], 2);
    let v = Tensor::cat(vec![sv, ev], 2);
    let p = softmax(q.matmul(k.swap_dims(2, 3)) + add, 3);
    p.matmul(v)
}

fn max_abs(t: Tensor<4>) -> f32 {
    t.abs().max().into_scalar()
}

fn check(c: Case) {
    let device = Device::cuda(0).autodiff();
    let rand = |s: [usize; 4]| {
        Tensor::<4>::random(s, Distribution::Normal(0.0, 0.5), &device).require_grad()
    };
    let rows = c.groups * c.nb * c.qp;
    let q = rand([c.b, c.kvh, rows, c.d]);
    let sk = rand([c.b, c.kvh, c.n, c.d]);
    let sv = rand([c.b, c.kvh, c.n, c.d]);
    let ek = rand([c.b, c.kvh, c.nb * c.e, c.d]);
    let ev = rand([c.b, c.kvh, c.nb * c.e, c.d]);
    // Every third entry hidden (never all of a block's), the rest small biases.
    let bias: Vec<f32> = (0..c.b * c.nb * c.e)
        .map(|i| if i % 3 == 1 { f32::NEG_INFINITY } else { (i % 5) as f32 * 0.1 })
        .collect();
    let bias_t = Tensor::<2>::from_data(TensorData::new(bias.clone(), [c.b, c.nb * c.e]), &device);
    let win: Vec<i32> = c.windows.iter().flat_map(|&(lo, hi)| [lo as i32, hi as i32]).collect();
    let win = Tensor::<1, Int>::from_data(TensorData::new(win, [2 * c.nb]), &device);
    let w = Tensor::<4>::random([c.b, c.kvh, rows, c.d], Distribution::Normal(0.0, 1.0), &device);

    let got = ncm_model::kernels::memory_attention(
        q.clone(),
        sk.clone(),
        sv.clone(),
        ek.clone(),
        ev.clone(),
        bias_t,
        win,
        c.groups,
        c.nb,
    );
    let want = reference(&c, q.clone(), sk.clone(), sv.clone(), ek.clone(), ev.clone(), &bias);
    let out_err = max_abs(got.clone() - want.clone());
    // The dense reference's CUDA f32 matmuls run on TF32 tensor cores (10-bit mantissas), so
    // agreement is to about 1e-3, not f32 rounding.
    assert!(out_err < 5e-3, "output: max error {out_err}");

    let g_got = (got * w.clone()).sum().backward();
    let g_want = (want * w).sum().backward();
    for (name, t) in [("q", &q), ("sk", &sk), ("sv", &sv), ("ek", &ek), ("ev", &ev)] {
        let a = t.grad(&g_got).unwrap_or_else(|| panic!("no {name} gradient"));
        let b = t.grad(&g_want).expect("reference gradient");
        let err = max_abs(a - b.clone());
        let scale = max_abs(b).max(1e-6);
        eprintln!("{name}: max error {err} (largest {scale})");
        assert!(err < 1e-2 * scale.max(1.0), "{name}: max error {err} (largest {scale})");
    }
}

#[test]
fn matches_dense_attention_small() {
    let _gpu = gpu_serial();
    // Partial row tiles (5 of 16), entry tiles straddling blocks (7 per block), an empty window,
    // two query heads per KV head.
    check(Case {
        b: 2,
        kvh: 2,
        groups: 2,
        nb: 3,
        qp: 5,
        e: 7,
        n: 40,
        d: 64,
        windows: vec![(0, 0), (0, 20), (5, 40)],
    });
}

#[test]
fn matches_dense_attention_at_generator_shapes() {
    let _gpu = gpu_serial();
    // The generator's 99 rows per block, 291 entries, windows over several key tiles.
    check(Case {
        b: 1,
        kvh: 2,
        groups: 1,
        nb: 4,
        qp: 99,
        e: 291,
        n: 128,
        d: 64,
        windows: vec![(0, 0), (0, 32), (0, 64), (16, 96)],
    });
}

#[test]
fn matches_dense_attention_narrow_heads() {
    let _gpu = gpu_serial();
    check(Case {
        b: 1,
        kvh: 1,
        groups: 4,
        nb: 2,
        qp: 32,
        e: 33,
        n: 70,
        d: 32,
        windows: vec![(0, 31), (3, 70)],
    });
}

/// The hybrid's training loss is the same with the memory-efficient attention as with the
/// reference tensor code.
#[test]
fn the_training_loss_matches_the_reference_path() {
    let _gpu = gpu_serial();
    use ncm_model::hybrid::{HybridLm, TrainPlan};
    use ncm_model::{tiny_hybrid, tiny_v2};
    let device = Device::cuda(0).autodiff();
    let cfg = tiny_hybrid(tiny_v2(2, 2, 4));
    device.seed(3);
    let model = HybridLm::new(&cfg, &device);
    let l = cfg.hybrid.as_ref().expect("hybrid").block;
    let (b, n) = (2, 6 * l);
    let toks: Vec<i32> = (0..b * n).map(|i| ((i * 7919) % cfg.vocab_size) as i32).collect();
    let toks = Tensor::<2, Int>::from_data(TensorData::new(toks, [b, n]), &device);
    let codes = model.tokenizer().encode(toks.clone().reshape([b * n / l, l]));
    let plan = TrainPlan::exact(codes.clone());
    let loss = |fused: bool| {
        ncm_model::fused::set_fused_kernels(fused);
        let out = model.forward_train_targets(toks.clone(), codes.clone(), &plan);
        let loss = model.loss_targets(&out, toks.clone(), codes.clone(), &plan);
        let total: f32 = (loss.code + loss.token).into_scalar();
        ncm_model::fused::set_fused_kernels(true);
        total
    };
    let (a, r) = (loss(true), loss(false));
    assert!((a - r).abs() < 2e-3 * r.abs().max(1.0), "fused {a} reference {r}");
}
