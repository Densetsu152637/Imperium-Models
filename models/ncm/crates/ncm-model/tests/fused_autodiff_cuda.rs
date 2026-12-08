//! On a CUDA autodiff device, the model's fused-kernel paths must leave gradients intact:
//! training runs the same forward code as inference, and a fused kernel without a backward
//! would cut the graph there.
#![cfg(all(feature = "cuda", feature = "train"))]

/// The tests of this file run one at a time: a GPU test binary never has two GPU jobs in flight.
fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

use burn::nn::RmsNormConfig;
use burn::tensor::{Device, Distribution, Tensor};

fn max_diff(a: Tensor<2>, b: Tensor<2>) -> f32 {
    (a - b).abs().max().into_scalar()
}

#[test]
fn rms_norm_gradients_survive_the_fused_path() {
    let _gpu = gpu_serial();
    let device = Device::cuda(0).autodiff();
    let norm = RmsNormConfig::new(64).init(&device);
    let x = Tensor::<2>::random([8, 64], Distribution::Normal(0.0, 1.0), &device).require_grad();

    let fused = ncm_model::fused::rms_norm(&norm, x.clone());
    let grads = (fused.clone() * fused.clone()).sum().backward();
    let g_fused = x.grad(&grads);

    let reference = norm.forward(x.clone());
    let grads = (reference.clone() * reference).sum().backward();
    let g_ref = x.grad(&grads).expect("reference gradient");

    let g_fused = g_fused.expect("the fused path cut the gradient");
    assert!(max_diff(g_fused, g_ref) < 1e-3);
}
