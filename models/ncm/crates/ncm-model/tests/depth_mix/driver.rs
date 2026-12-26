use burn::tensor::Device;
use ncm_model::looped::depth_mix::MixWork;
use ncm_model::looped::depth_mix::comparison::{PairError, PairSpec, compare_initialized};
use ncm_model::looped::{LoopLm, SequenceLayout};

use super::fixture::{FORWARD, IDS, close, config, init};

const SPEC: &str = include_str!("../../../../../../experiments/princeps-depth-mix/pair-v1.json");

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
        assert!(arm.quality.parallel_target_nll > 0.0);
        close(
            &[arm.quality.streaming_target_nll],
            &[arm.quality.parallel_target_nll],
            FORWARD,
            "initialized target NLL",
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
    let too_small = PairSpec { source_budget_bytes: 159, ..spec };
    assert!(matches!(
        compare_initialized(&model, &too_small),
        Err(PairError::SourceBudget { required: 160, budget: 159 })
    ));
}
