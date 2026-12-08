//! The decode metrics on a tiny random hybrid on the GPU: every cell and every histogram.
//!
//! `cargo test -p ncm-train --features cuda,train --test decode_metrics_cuda`

#![cfg(all(feature = "cuda", feature = "train"))]

use burn::tensor::FloatDType;
use ncm_model::hybrid::HybridLm;
use ncm_model::{tiny_hybrid, tiny_v2};
use ncm_train::eval::decode::{DecodeConfig, Mode, ZSource, run};
use ncm_train::trainer::base_device;

mod common;

#[test]
fn every_histogram_is_produced_on_a_tiny_random_hybrid() {
    let device = base_device(FloatDType::F32);
    let model = HybridLm::new(&tiny_hybrid(tiny_v2(2, 2, 4)), &device);
    let l = model.config().block;
    let cfg = DecodeConfig {
        modes: vec![Mode::Verified, Mode::Parallel],
        temperatures: vec![0.0, 0.65],
        zsources: vec![ZSource::Teacher, ZSource::Generated],
        prompt_blocks: 2,
        reply_blocks: 2,
        redecode_min: 4,
        tau: None,
        seed: 5,
    };
    let windows: Vec<Vec<u16>> = (0..2)
        .map(|i| (0..4 * l).map(|t| ((t * 37 + i * 11 + 5) % 256) as u16).collect())
        .collect();
    let report = run(&model, &device, &windows, &cfg).unwrap();
    common::check_cells(&report, &cfg, 2, l);
}
