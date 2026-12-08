//! The hybrid decode metrics on the CPU backend with a tiny random hybrid: every cell runs,
//! the histograms add up, and the runs are deterministic.

use burn::tensor::Device;
use ncm_model::hybrid::HybridLm;
use ncm_model::{tiny_hybrid, tiny_v2};
use ncm_train::eval::decode::{DecodeConfig, Mode, ZSource, run};

mod common;
use common::check_cells;

/// The CPU device's random stream is process-wide.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn stream(n: usize, seed: u64) -> Vec<u16> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 256) as u16
        })
        .collect()
}

#[test]
fn every_cell_runs_and_the_histograms_add_up() {
    let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::flex();
    device.seed(21);
    let model = HybridLm::new(&tiny_hybrid(tiny_v2(2, 2, 4)), &device);
    let l = model.config().block;
    let cfg = DecodeConfig {
        modes: vec![Mode::Verified, Mode::Parallel],
        temperatures: vec![0.0, 0.65],
        zsources: vec![ZSource::Teacher, ZSource::Generated, ZSource::GeneratedFree],
        prompt_blocks: 2,
        reply_blocks: 3,
        redecode_min: 4,
        tau: None,
        seed: 3,
    };
    let windows: Vec<Vec<u16>> = (0..2).map(|i| stream(5 * l, 50 + i)).collect();
    let report = run(&model, &device, &windows, &cfg).unwrap();
    check_cells(&report, &cfg, 2, l);
    assert!(report.cell(Mode::Parallel, 0.65, ZSource::Teacher).is_some());
    assert!(report.cell(Mode::Verified, 0.0, ZSource::GeneratedFree).is_some());
    // Deterministic.
    assert_eq!(report, run(&model, &device, &windows, &cfg).unwrap());
    // The metrics flatten into the eval report's names.
    let flat = report.flatten();
    assert!(flat["decode/verified/T0/teacher/mean_accepted"].is_finite());
    // A lower threshold re-decodes at least as many blocks.
    let never = DecodeConfig { redecode_min: l + 1, ..cfg.clone() };
    let none = run(&model, &device, &windows, &never).unwrap();
    for c in &none.cells {
        assert_eq!(c.redecode_share, 0.0, "{}", c.key());
    }
    // Windows that are too short are refused.
    assert!(run(&model, &device, &[stream(3 * l, 1)], &cfg).is_err());
}
