use burn::tensor::Device;
use cursus_model::looped::depth_mix::comparison::{
    PairError, PairRecord, PairSpec, QualityRecord, compare_initialized,
};
use cursus_model::looped::depth_mix::{MixWork, TrainingSourceRetention};
use cursus_model::looped::{LoopLm, SequenceLayout};

use super::fixture::{IDS, config, init, values};
use super::oracle::{Reference, Routing};

const SPEC: &str = include_str!("../../../../../../experiments/princeps-depth-mix/pair-v1.json");
const NLL_TOLERANCE: f64 = 1e-5;

#[test]
fn initialized_pair_reports_matched_depth_and_separate_phase_records() {
    let device = Device::flex();
    let cfg = config(3, Some(3));
    let model = init(LoopLm::new(cfg.clone(), &device).unwrap(), &device, None);
    let spec: PairSpec = serde_json::from_str(SPEC).unwrap();
    assert_eq!(spec.tokens, IDS);
    let record = compare_initialized(&model, &spec).unwrap();
    let ordinary = record.ordinary;
    let mixed = record.mixed;
    let stream = cfg.work(&[cfg.full_schedule(); 5], SequenceLayout::Streaming, 4).unwrap();
    assert_eq!(ordinary.training.dense, mixed.training.dense);
    assert_eq!(ordinary.training.dense.block_tokens, 25);
    assert_eq!(ordinary.training.dense.forward_macs(), 15_880);
    assert_eq!(ordinary.training.mixer, MixWork::default());
    assert_eq!(ordinary.prefill.mixer, MixWork::default());
    assert_eq!(ordinary.decode.mixer, MixWork::default());
    assert_eq!(mixed.training.mixer.extra_qkv_rows, 20);
    assert_eq!(mixed.training.mixer.extra_qkv_macs, 2_560);
    assert_eq!(mixed.training.mixer.extra_rope_macs, 960);
    assert_eq!(mixed.training.extra_backward_matrix_macs, 6_080);
    assert_eq!(mixed.training.mixer.mix_element_ops, 480);
    assert_eq!(mixed.training.mixer.gate_mean_ops, 160);
    assert_eq!(mixed.training.mixer.gate_sigmoids, 20);
    assert_eq!(mixed.training.mixer.gate_trace_bytes, 80);
    assert_eq!(mixed.training.mixer.peak_carried_source_bytes, 160);
    assert_eq!(mixed.training.mixer.peak_mixed_input_bytes, 160);
    assert_eq!(mixed.prefill.mixer.extra_qkv_rows, 16);
    assert_eq!(mixed.decode.mixer.extra_qkv_rows, 4);
    assert_eq!(mixed.prefill.mixer.peak_carried_source_bytes, 32);
    assert_eq!(mixed.decode.mixer.peak_carried_source_bytes, 32);
    assert_eq!(ordinary.prefill.dense_forward_macs, mixed.prefill.dense_forward_macs);
    assert_eq!(ordinary.decode.dense_forward_macs, mixed.decode.dense_forward_macs);
    for arm in [ordinary, mixed] {
        assert_eq!(arm.prefill.tokens, 4);
        assert_eq!(arm.decode.tokens, 1);
        let dense = arm.prefill.dense_forward_macs + arm.decode.dense_forward_macs;
        assert_eq!(dense, stream.forward_macs());
        assert_eq!(arm.memory.prefill_kv_bytes, 480);
        assert_eq!(arm.memory.decode_kv_bytes, stream.retained_kv_bytes);
        assert_eq!(arm.memory.retained_source_bytes, 0);
    }
}

#[test]
fn saved_training_sources_scale_with_logical_depth_without_expanding_the_cache() {
    let device = Device::flex();
    for (depth, delta, gate, kv) in [(1, 320, 40, 288), (3, 640, 80, 480)] {
        let model = init(LoopLm::new(config(depth, Some(3)), &device).unwrap(), &device, None);
        let mut spec: PairSpec = serde_json::from_str(SPEC).unwrap();
        spec.ordinary_depth = depth;
        spec.mixed_depth = depth;
        let record = compare_initialized(&model, &spec).unwrap();
        assert_eq!(record.ordinary.training.source_retention, TrainingSourceRetention::default());
        assert_eq!(
            record.mixed.training.source_retention,
            TrainingSourceRetention { saved_delta_bytes: delta, saved_gate_bytes: gate },
        );
        assert_eq!(record.mixed.training.mixer.peak_carried_source_bytes, 160);
        assert_eq!(record.mixed.training.mixer.gate_trace_bytes, gate);
        for arm in [record.ordinary, record.mixed] {
            assert_eq!(arm.memory.prefill_kv_bytes, kv);
            assert_eq!(arm.memory.decode_kv_bytes, kv);
            assert_eq!(arm.memory.retained_source_bytes, 0);
        }
    }
}

#[test]
fn both_arms_score_the_given_targets_with_an_independent_nll_oracle() {
    let device = Device::flex();
    let cfg = config(3, Some(3));
    let model = init(LoopLm::new(cfg.clone(), &device).unwrap(), &device, None);
    let reference = init(Reference::new(&cfg, &device), &device, None);
    let mut spec: PairSpec = serde_json::from_str(SPEC).unwrap();
    let logits = [
        values(&model.forward(&spec.tokens).unwrap().logits),
        values(&reference.forward(&spec.tokens, &cfg, &device, Routing::Gate).logits),
    ];
    let expected = logits.each_ref().map(|row| oracle_nll(row, &spec.targets, cfg.vocab));
    let actual = compare_initialized(&model, &spec).unwrap();
    assert_pair_nll(&actual, expected);

    let final_pos = spec.targets.len() - 1;
    let original_target = spec.targets[final_pos];
    let last = logits.each_ref().map(|row| &row[final_pos * cfg.vocab..]);
    let min_logit_change = (spec.targets.len() as f64) * NLL_TOLERANCE * 4.0;
    spec.targets[final_pos] = (0..cfg.vocab)
        .find(|&id| {
            last.iter().all(|row| {
                (f64::from(row[id]) - f64::from(row[original_target])).abs() > min_logit_change
            })
        })
        .expect("a final target distinguishable on both arms");
    let changed_target = logits.each_ref().map(|row| oracle_nll(row, &spec.targets, cfg.vocab));
    for (before, after) in expected.into_iter().zip(changed_target) {
        assert!((before - after).abs() > 4.0 * NLL_TOLERANCE);
    }
    assert_pair_nll(&compare_initialized(&model, &spec).unwrap(), changed_target);

    spec.targets[0] = (spec.tokens[1] + 1) % cfg.vocab;
    assert!(matches!(compare_initialized(&model, &spec), Err(PairError::Input)));
}

fn oracle_nll(logits: &[f32], targets: &[usize], vocab: usize) -> f64 {
    assert_eq!(logits.len(), targets.len() * vocab);
    let sum: f64 = logits
        .chunks_exact(vocab)
        .zip(targets)
        .map(|(row, &target)| {
            let max = row.iter().copied().map(f64::from).fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = row.iter().map(|&score| (f64::from(score) - max).exp()).sum();
            max + sum_exp.ln() - f64::from(row[target])
        })
        .sum();
    sum / targets.len() as f64
}

fn assert_pair_nll(actual: &PairRecord, [ordinary, mixed]: [f64; 2]) {
    assert_quality(&actual.ordinary.quality, ordinary);
    assert_quality(&actual.mixed.quality, mixed);
}

fn assert_quality(actual: &QualityRecord, expected: f64) {
    for loss in [actual.parallel_target_nll, actual.streaming_target_nll] {
        assert!(
            (f64::from(loss) - expected).abs() <= NLL_TOLERANCE,
            "initialized target NLL was {loss}, expected {expected}",
        );
    }
}

#[test]
fn paired_driver_rejects_depth_changes_malformed_phases_and_source_over_budget() {
    let device = Device::flex();
    let model = init(LoopLm::new(config(3, Some(3)), &device).unwrap(), &device, None);
    let spec: PairSpec = serde_json::from_str(SPEC).unwrap();
    let changed_depth = PairSpec { mixed_depth: 2, ..spec.clone() };
    assert!(matches!(compare_initialized(&model, &changed_depth), Err(PairError::Depth)));
    let wrong_depth = PairSpec { ordinary_depth: 2, mixed_depth: 2, ..spec.clone() };
    assert!(matches!(compare_initialized(&model, &wrong_depth), Err(PairError::Depth)));
    let no_decode = PairSpec { prefill_chunks: vec![2, 3], ..spec.clone() };
    assert!(matches!(compare_initialized(&model, &no_decode), Err(PairError::Input)));
    let too_small = PairSpec { source_carry_budget_bytes: 159, ..spec };
    assert!(matches!(
        compare_initialized(&model, &too_small),
        Err(PairError::SourceCarryBudget { required: 160, budget: 159 })
    ));
}
