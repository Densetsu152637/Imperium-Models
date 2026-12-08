//! The fused cross-entropy ([`ncm_model::kernels::cross_entropy_rows`]) against
//! `log_softmax` and `gather` on CUDA: the per-row losses and the logits' gradient, on f32 and on
//! bf16 logits (read as bf16, never cast to f32 as a whole).
#![cfg(all(feature = "cuda", feature = "train"))]

/// The tests of this file run one at a time: a GPU test binary never has two GPU jobs in flight.
fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Distribution, FloatDType, Int, Tensor, TensorData};
use ncm_model::kernels::cross_entropy_rows;

fn max_abs<const D: usize>(t: Tensor<D>) -> f32 {
    t.abs().max().into_scalar()
}

fn check(n: usize, vocab: usize, dtype: FloatDType, tol: f32) {
    let device = Device::cuda(0).autodiff();
    device.seed((n + vocab) as u64);
    let x = Tensor::<2>::random([n, vocab], Distribution::Normal(0.0, 3.0), &device);
    let x = x.cast(dtype).cast(FloatDType::F32).detach().require_grad();
    let t: Vec<i32> = (0..n).map(|i| ((i * 7919 + 13) % vocab) as i32).collect();
    let t = Tensor::<1, Int>::from_data(TensorData::new(t, [n]), &device);
    let w = Tensor::<1>::random([n], Distribution::Uniform(0.5, 1.5), &device);

    let got = cross_entropy_rows(x.clone().cast(dtype), t.clone());
    let want = log_softmax(x.clone(), 1).gather(1, t.reshape([n, 1])).neg().reshape([n]);
    let err = max_abs(got.clone() - want.clone());
    eprintln!("loss: max error {err}");
    assert!(err < tol, "loss: max error {err}");
    let g_got = (got * w.clone()).sum().backward();
    let g_want = (want * w).sum().backward();
    let a = x.grad(&g_got).expect("fused gradient").cast(FloatDType::F32);
    let b = x.grad(&g_want).expect("reference gradient");
    let err = max_abs(a - b.clone());
    let scale = max_abs(b);
    eprintln!("logits: max error {err} (largest {scale})");
    assert!(err < tol * scale.max(1e-3), "logits: max error {err} (largest {scale})");
}

#[test]
fn matches_log_softmax_f32() {
    let _gpu = gpu_serial();
    // A vocabulary that is not a multiple of the cube, and the model's.
    check(37, 1000, FloatDType::F32, 1e-4);
    check(16, 32000, FloatDType::F32, 1e-4);
}

#[test]
fn matches_log_softmax_on_bf16_logits() {
    let _gpu = gpu_serial();
    // Same bf16-exact logits on both sides; the fused gradient is rounded once to bf16.
    check(64, 32000, FloatDType::BF16, 1e-2);
}

/// A target outside `[0, vocab)` (an ignore index, padding) must not address memory: that row's
/// loss is NaN, every other row's is finite and equals the reference.
#[test]
fn out_of_range_targets_flag_their_row() {
    let _gpu = gpu_serial();
    let device = Device::cuda(0);
    device.seed(31);
    let (n, vocab) = (6usize, 1000usize);
    let x = Tensor::<2>::random([n, vocab], Distribution::Normal(0.0, 2.0), &device);
    let targets = vec![3i32, -1, 500, vocab as i32, 999, i32::MIN];
    let t = Tensor::<1, Int>::from_data(TensorData::new(targets.clone(), [n]), &device);
    let got =
        cross_entropy_rows(x.clone(), t).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    let ok: Vec<i32> = targets.iter().map(|&v| v.clamp(0, vocab as i32 - 1)).collect();
    let ok = Tensor::<1, Int>::from_data(TensorData::new(ok, [n]), &device);
    let want = log_softmax(x, 1).gather(1, ok.reshape([n, 1])).neg().reshape([n]);
    let want = want.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    for (i, &tg) in targets.iter().enumerate() {
        if (0..vocab as i32).contains(&tg) {
            assert!((got[i] - want[i]).abs() < 1e-4, "row {i}: {} vs {}", got[i], want[i]);
        } else {
            assert!(got[i].is_nan(), "row {i} (target {tg}) should be NaN, got {}", got[i]);
        }
    }
}
