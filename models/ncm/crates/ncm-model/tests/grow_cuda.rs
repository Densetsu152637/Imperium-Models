//! Growing the backbone ([`ncm_model::hybrid::grow`]) on CUDA: the loss on a fixed batch of a
//! tiny fixed-seed hybrid right after growth, in bf16 and in f32. Needs `--features cuda,train`
//! and a GPU; CI builds neither, so this file compiles to nothing there.
#![cfg(all(feature = "cuda", feature = "train"))]

/// The tests of this file run one at a time: a GPU test binary never has two GPU jobs in flight.
fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

mod grow_common;

use burn::tensor::{Device, FloatDType};
use grow_common::{batch, codes, config, loss};
use ncm_model::hybrid::HybridLm;
use ncm_model::hybrid::grow::{GrowOptions, grow_backbone};

/// A device's float dtype is configured once per process, so the bf16 test runs itself again as
/// a child process with this variable set (in which only that test runs).
const CHILD: &str = "GROW_CUDA_BF16_CHILD";

fn run(dtype: FloatDType, noise: f32, new_bb: usize, new_ff: usize) -> (f32, f32) {
    let mut device = Device::cuda(0);
    static CONFIGURED: std::sync::Once = std::sync::Once::new();
    if dtype != FloatDType::F32 {
        CONFIGURED.call_once(|| device.configure(dtype).expect("the dtype"));
    }
    device.seed(21);
    let old_cfg = config(64, 128);
    let old = HybridLm::new(&old_cfg, &device);
    let tokens = batch(&device, &old_cfg);
    let codes = codes(&old, &tokens);
    let before = loss(&old, &tokens, &codes);
    let options = GrowOptions { noise, seed: 5 };
    let grown =
        grow_backbone(&old, &old_cfg, &config(new_bb, new_ff), &options, &device).expect("grows");
    let after = loss(&grown, &tokens, &codes);
    eprintln!("{dtype:?} noise {noise}, 64 -> {new_bb}: {before} -> {after}");
    (before, after)
}

#[test]
fn the_loss_after_growth_is_within_bf16_tolerance() {
    let _gpu = gpu_serial();
    if std::env::var_os(CHILD).is_none() {
        let exe = std::env::current_exe().expect("the test binary");
        let status = std::process::Command::new(exe)
            .args(["--exact", "the_loss_after_growth_is_within_bf16_tolerance", "--nocapture"])
            .env(CHILD, "1")
            .status()
            .expect("runs the child");
        assert!(status.success(), "the bf16 child failed");
        return;
    }
    for (bb, ff) in [(128, 256), (96, 192), (160, 320)] {
        let (before, after) = run(FloatDType::BF16, 1e-3, bb, ff);
        assert!(before.is_finite());
        assert!((before - after).abs() <= 1e-2, "64 -> {bb}: {before} -> {after}");
    }
}

#[test]
fn the_loss_after_growth_is_the_same_in_f32_without_noise() {
    let _gpu = gpu_serial();
    let (before, after) = run(FloatDType::F32, 0.0, 128, 256);
    assert!(
        (before - after).abs() <= 1e-5 * before.abs(),
        "an exact doubling in f32 changes the loss: {before} -> {after}"
    );
}
