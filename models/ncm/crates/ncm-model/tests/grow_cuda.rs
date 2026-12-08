//! Growing the backbone ([`ncm_model::hybrid::grow`]) on CUDA: the loss on a fixed batch of a
//! tiny fixed-seed hybrid right after growth, in bf16 and in f32. Needs `--features cuda,train`
//! and a GPU; CI builds neither, so this file compiles to nothing there.
#![cfg(all(feature = "cuda", feature = "train"))]

mod grow_common;

use burn::tensor::{Device, FloatDType};
use grow_common::{batch, cast, config, loss};
use ncm_model::hybrid::HybridLm;
use ncm_model::hybrid::grow::{GrowOptions, grow_backbone};

fn run(dtype: FloatDType, noise: f32, new_bb: usize, new_ff: usize) -> (f32, f32) {
    let device = Device::cuda(0);
    device.seed(21);
    let old_cfg = config(64, 128);
    let old = cast(HybridLm::new(&old_cfg, &device), dtype);
    let tokens = batch(&device, &old_cfg);
    let before = loss(&old, &tokens);
    let options = GrowOptions { noise, seed: 5 };
    let grown =
        grow_backbone(&old, &old_cfg, &config(new_bb, new_ff), &options, &device).expect("grows");
    let after = loss(&grown, &tokens);
    eprintln!("{dtype:?} noise {noise}, 64 -> {new_bb}: {before} -> {after}");
    (before, after)
}

#[test]
fn the_loss_after_growth_is_within_bf16_tolerance() {
    for (bb, ff) in [(128, 256), (96, 192), (160, 320)] {
        let (before, after) = run(FloatDType::BF16, 1e-3, bb, ff);
        assert!(before.is_finite());
        assert!((before - after).abs() <= 1e-2, "64 -> {bb}: {before} -> {after}");
    }
}

#[test]
fn the_loss_after_growth_is_the_same_in_f32_without_noise() {
    let (before, after) = run(FloatDType::F32, 0.0, 128, 256);
    assert!(
        (before - after).abs() <= 1e-6 * before.abs(),
        "an exact doubling in f32 changes the loss: {before} -> {after}"
    );
}
