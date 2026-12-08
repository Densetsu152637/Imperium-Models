//! Growing the backbone ([`ncm_model::hybrid::grow`]) on the CPU: the loss on a fixed batch
//! before and after, and the refusals. The CUDA counterpart, with bf16, is `grow_cuda.rs`.

mod grow_common;

use burn::tensor::Device;
use grow_common::{batch, codes, config, loss};
use ncm_model::hybrid::HybridLm;
use ncm_model::hybrid::grow::{GrowError, GrowOptions, grow_backbone};

/// The tests share the CPU device's random stream (`device.seed`, weight init).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn before_after(
    old_cfg: ncm_model::NcmConfig,
    new_cfg: ncm_model::NcmConfig,
    noise: f32,
) -> (f32, f32) {
    let device = Device::flex();
    device.seed(7);
    let old = HybridLm::new(&old_cfg, &device);
    let tokens = batch(&device, &old_cfg);
    let codes = codes(&old, &tokens);
    let before = loss(&old, &tokens, &codes);
    let options = GrowOptions { noise, seed: 3 };
    let grown = grow_backbone(&old, &old_cfg, &new_cfg, &options, &device).expect("grows");
    (before, loss(&grown, &tokens, &codes))
}

/// A whole multiple of the width and of the MLP: no new unit, the function is the original.
#[test]
fn doubling_keeps_the_loss() {
    let _serial = serial();
    let (before, after) = before_after(config(64, 128), config(128, 256), 0.0);
    assert!(before.is_finite());
    assert!((before - after).abs() <= 1e-5, "{before} -> {after}");
}

/// Noise moves the loss by an amount of its order.
#[test]
fn noise_perturbs_slightly() {
    let _serial = serial();
    let (before, after) = before_after(config(64, 128), config(128, 256), 1e-3);
    assert!((before - after).abs() <= 1e-2, "{before} -> {after}");
}

/// A width that is not a multiple (64 to 96: 4 DeltaNet heads to 6, MLP 128 to 192): the new
/// units are zero on the reading side, so only the norm's epsilon moves the function.
#[test]
fn a_remainder_of_new_units_keeps_the_loss() {
    let _serial = serial();
    let (before, after) = before_after(config(64, 128), config(96, 192), 0.0);
    assert!((before - after).abs() <= 1e-4, "{before} -> {after}");
    // And with noise in the new units' incoming weights.
    let (before, after) = before_after(config(64, 128), config(96, 192), 1e-2);
    assert!((before - after).abs() <= 1e-2, "{before} -> {after}");
}

/// Two copies and a remainder at once (64 to 160).
#[test]
fn copies_and_a_remainder_keep_the_loss() {
    let _serial = serial();
    let (before, after) = before_after(config(64, 128), config(160, 320), 0.0);
    assert!((before - after).abs() <= 1e-4, "{before} -> {after}");
}

#[test]
fn growth_is_deterministic_and_refuses_what_it_cannot_do() {
    let _serial = serial();
    let device = Device::flex();
    device.seed(9);
    let old_cfg = config(64, 128);
    let old = HybridLm::new(&old_cfg, &device);
    let options = GrowOptions::default();
    let a = grow_backbone(&old, &old_cfg, &config(128, 256), &options, &device).expect("grows");
    let b = grow_backbone(&old, &old_cfg, &config(128, 256), &options, &device).expect("grows");
    let tokens = batch(&device, &old_cfg);
    let codes = codes(&old, &tokens);
    assert_eq!(loss(&a, &tokens, &codes), loss(&b, &tokens, &codes));

    let shrink = grow_backbone(&old, &old_cfg, &config(32, 128), &options, &device);
    assert!(matches!(shrink, Err(GrowError::Shrinks { what: "bb_dim", .. })));
    let mut other = config(128, 256);
    other.local_dim += 16;
    let other = grow_backbone(&old, &old_cfg, &other, &options, &device);
    assert!(matches!(other, Err(GrowError::Config(_))));
}
