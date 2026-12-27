use burn::tensor::Device;
use cursus_model::looped::depth_mix::{DepthMix, MixMode, MixSequence, MixToken};
use cursus_model::looped::{Depth, LoopError, LoopLm, MiddleWeights, RowTag};

use super::fixture::{IDS, config, different, init, tensor_close};
use super::oracle::{Reference, Routing};

#[test]
fn fixed_depth_sequence_serial_and_chunked_cache_use_the_same_sources() {
    let device = Device::flex();
    for (passes, window, storage) in [
        (1, None, MiddleWeights::Untied),
        (2, Some(1), MiddleWeights::Untied),
        (3, Some(3), MiddleWeights::Untied),
        (3, Some(2), MiddleWeights::Shared),
    ] {
        let mut cfg = config(passes, window);
        cfg.middle_weights = storage;
        let model = init(LoopLm::new(cfg.clone(), &device).unwrap(), &device, None);
        let arm = DepthMix::new(&model, MixMode::Gated);
        let request = 7;
        let parallel = arm.forward(&IDS).unwrap();
        if storage == MiddleWeights::Shared {
            assert_eq!(cfg.weights().unwrap().stored_blocks, 3);
            let reference = init(Reference::new(&cfg, &device), &device, None);
            let explicit = reference.forward(&IDS, &cfg, &device, Routing::Gate);
            tensor_close(&parallel.output.logits, &explicit.logits);
            let layers = passes + 2;
            assert_eq!(parallel.output.rows.len(), layers);
            assert_eq!(explicit.rows.len(), layers);
            for ((key, value), (expected_key, expected_value)) in
                parallel.output.rows.iter().zip(&explicit.rows)
            {
                tensor_close(key, expected_key);
                tensor_close(value, expected_value);
            }
            assert_eq!(parallel.inputs[1].selected, 0..=1);
            assert_eq!(parallel.inputs[2].selected, 1..=2);
            assert!(different(&parallel.output.rows[1].1, &parallel.output.rows[2].1));
        }
        let mut serial = arm.new_state(request, IDS.len()).unwrap();
        let mut chunked = arm.new_state(request, IDS.len()).unwrap();
        let mut traces = arm.prefill(&mut chunked, &IDS[..2]).unwrap();
        traces.extend(arm.prefill(&mut chunked, &IDS[2..]).unwrap());
        let visible_window = window.unwrap_or(IDS.len());
        for (position, (&id, trace)) in IDS.iter().zip(&traces).enumerate() {
            let incremental = arm.step(&mut serial, id).unwrap();
            for output in [&incremental, trace] {
                verify_token(output, &parallel, request, position, visible_window);
                assert_eq!(output.mix.peak_carried_source_bytes, 32);
                assert_eq!(output.mix.peak_mixed_input_bytes, 32);
                assert_eq!(output.mix.extra_qkv_rows, passes as u128 + 1);
            }
            let retained = (position + 1).min(visible_window) as u128;
            assert_eq!(serial.retained_kv_bytes(), retained * (passes as u128 + 2) * 32);
            assert_eq!(serial.retained_source_bytes(), 0);
        }
        assert_eq!(serial.retained_kv_bytes(), chunked.retained_kv_bytes());
        assert_eq!(chunked.retained_source_bytes(), 0);
    }
}

#[test]
fn rollover_rollback_and_rejected_restores_preserve_request_isolation() {
    let device = Device::flex();
    let model = init(LoopLm::new(config(3, Some(3)), &device).unwrap(), &device, None);
    let arm = DepthMix::new(&model, MixMode::Gated);
    let ordinary = DepthMix::new(&model, MixMode::Disabled);
    let same_mode = DepthMix::new(&model, MixMode::Gated);
    let mut state = arm.new_state(7, 5).unwrap();
    let reference = arm.forward(&IDS).unwrap();
    arm.prefill(&mut state, &IDS[..2]).unwrap();
    let snapshot = state.snapshot();
    let mut branch = state.clone();
    let mut other_request = arm.new_state(7, 5).unwrap();
    arm.prefill(&mut other_request, &[4, 9]).unwrap();
    let _ = arm.prefill(&mut state, &IDS[2..]).unwrap();
    assert_eq!(state.position(), 5);
    assert_eq!(state.retained_kv_bytes(), 480);
    assert!(matches!(state.restore(&other_request.snapshot()), Err(LoopError::ForeignState)));
    let ordinary_snapshot = ordinary.new_state(7, 5).unwrap().snapshot();
    assert!(matches!(state.restore(&ordinary_snapshot), Err(LoopError::ForeignState)));
    assert!(matches!(ordinary.step(&mut state, 2), Err(LoopError::ForeignState)));
    assert!(matches!(same_mode.step(&mut state, 2), Err(LoopError::ForeignState)));
    assert_eq!(state.position(), 5);

    let divergent = arm.step(&mut branch, 4).unwrap();
    let isolated = arm.step(&mut other_request, IDS[2]).unwrap();
    state.restore(&snapshot).unwrap();
    assert_eq!(state.position(), 2);
    assert_eq!(state.retained_kv_bytes(), 320);
    assert!(matches!(arm.prefill(&mut state, &[IDS[2], 17]), Err(LoopError::Token(17))));
    assert!(matches!(arm.prefill(&mut state, &[2, 3, 4, 5]), Err(LoopError::Bounds)));
    assert_eq!(state.position(), 2);
    assert_eq!(state.retained_kv_bytes(), 320);
    let accepted = arm.step(&mut state, IDS[2]).unwrap();
    verify_token(&accepted, &reference, 7, 2, 3);
    assert!(different(&accepted.output.logits, &divergent.output.logits));
    assert!(different(&accepted.output.logits, &isolated.output.logits));
    for (offset, trace) in arm.prefill(&mut state, &IDS[3..]).unwrap().iter().enumerate() {
        verify_token(trace, &reference, 7, offset + 3, 3);
    }

    state.reset(7);
    assert!(matches!(state.restore(&snapshot), Err(LoopError::ForeignState)));
    assert_eq!(state.position(), 0);
    assert_eq!(state.retained_kv_bytes(), 0);
    verify_token(&arm.step(&mut state, IDS[0]).unwrap(), &reference, 7, 0, 3);
    branch.restore(&snapshot).unwrap();
    verify_token(&arm.step(&mut branch, IDS[2]).unwrap(), &reference, 7, 2, 3);
}

fn verify_token(
    trace: &MixToken,
    full: &MixSequence,
    request: u64,
    position: usize,
    window: usize,
) {
    let passes = full.inputs.len() - 2;
    let start = position.saturating_sub(window);
    let tokens = position + 1 - start;
    tensor_close(&trace.output.logits, &full.output.logits.clone().narrow(1, position, 1));
    tensor_close(&trace.output.hidden, &full.output.hidden.clone().narrow(1, position, 1));
    assert_eq!(trace.output.schedule.readout, passes);
    assert_eq!(trace.output.schedule.executed, passes);
    assert_eq!(trace.output.blocks.len(), full.output.rows.len());
    assert_eq!(trace.inputs.len(), full.inputs.len());
    for (index, block) in trace.output.blocks.iter().enumerate() {
        let depth = match index {
            0 => Depth::Lead,
            i if i > passes => Depth::Tail { readout: passes },
            i => Depth::Middle(i),
        };
        let input = &trace.inputs[index];
        let expected = &full.inputs[index];
        assert_eq!(input.available, expected.available);
        assert_eq!(input.selected, expected.selected);
        match (&input.current_weight, &expected.current_weight) {
            (Some(got), Some(want)) => tensor_close(got, &want.clone().narrow(1, position, 1)),
            (None, None) => {}
            _ => panic!("unexpected routing weight"),
        }
        let (key, value) = &full.output.rows[index];
        let expected_activation = full.output.activations[index].clone().narrow(1, position, 1);
        tensor_close(&block.activation, &expected_activation);
        tensor_close(&block.row.key, &key.clone().narrow(2, position, 1));
        tensor_close(&block.row.value, &value.clone().narrow(2, position, 1));
        assert_eq!(block.row.tag, RowTag { request, position, depth });
        assert_eq!(block.sources.len(), tokens);
        assert_eq!(block.visible.len(), tokens);
        assert_eq!(block.score_shape, [1, 1, 2, tokens]);
        for (offset, source) in block.sources.iter().enumerate() {
            let source_pos = start + offset;
            assert_eq!(source.tag, RowTag { request, position: source_pos, depth });
            assert_eq!(block.visible[offset], position - source_pos < window);
            tensor_close(&source.key, &key.clone().narrow(2, source_pos, 1));
            tensor_close(&source.value, &value.clone().narrow(2, source_pos, 1));
        }
    }
}
