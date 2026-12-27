use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::depth_mix::{
    DepthMix, MixMode, MixSequence, MixWork, TrainingSourceRetention,
};
use cursus_model::looped::{LoopError, LoopLm, SequenceOutput};

use super::fixture::{
    GRADIENT, IDS, close, comparison_bound, config, different, gradients, init, tensor_close,
    values,
};
use super::oracle::{Reference, Routing};

#[test]
fn disabled_and_identity_match_ordinary_attention() {
    let device = Device::flex();
    let model = init(LoopLm::new(config(3, Some(3)), &device).unwrap(), &device, None);
    let expected = model.forward(&IDS).unwrap();
    for mode in [MixMode::Disabled, MixMode::Identity] {
        let arm = DepthMix::new(&model, mode);
        let actual = arm.forward(&IDS).unwrap();
        assert_outputs(&actual.output, &expected);
        assert_eq!(actual.mix, MixWork::default());
        assert_eq!(actual.training_sources, TrainingSourceRetention::default());
        assert!(actual.inputs.iter().enumerate().all(|(i, input)| {
            input.available == i + 1 && input.selected == (i..=i) && input.current_weight.is_none()
        }));
        let mut mix_state = arm.new_state(1, IDS.len()).unwrap();
        let mut ordinary = model.new_state(1, IDS.len()).unwrap();
        for token in IDS {
            let want = model.step(&mut ordinary, token, model.config().full_schedule()).unwrap();
            let got = arm.step(&mut mix_state, token).unwrap();
            tensor_close(&got.output.logits, &want.logits);
            for (got, want) in got.output.blocks.iter().zip(&want.blocks) {
                assert_eq!(got.visible, want.visible);
                for (actual, expected) in got.sources.iter().zip(&want.sources) {
                    assert_eq!(actual.tag, expected.tag);
                    tensor_close(&actual.key, &expected.key);
                    tensor_close(&actual.value, &expected.value);
                }
            }
        }
    }
}

#[test]
fn both_active_routes_match_explicit_separate_projections() {
    let device = Device::flex();
    let cfg = config(3, Some(3));
    let model = init(LoopLm::new(cfg.clone(), &device).unwrap(), &device, None);
    let reference = init(Reference::new(&cfg, &device), &device, None);
    let plain = model.forward(&IDS).unwrap();
    for (mode, routing) in
        [(MixMode::PreviousAndCurrent, Routing::Mean), (MixMode::Gated, Routing::Gate)]
    {
        let actual = DepthMix::new(&model, mode).forward(&IDS).unwrap();
        assert_outputs(&actual.output, &reference.forward(&IDS, &cfg, &device, routing));
        assert!(different(&actual.output.logits, &plain.logits));
        assert!(actual.inputs[0].current_weight.is_none());
        if mode == MixMode::PreviousAndCurrent {
            assert_eq!(actual.training_sources, TrainingSourceRetention::default());
        }
        for (index, input) in actual.inputs.iter().enumerate() {
            assert_eq!(input.available, index + 1);
            assert_eq!(input.selected, index.saturating_sub(1)..=index);
        }
    }
}

#[test]
fn actual_later_blocks_cannot_influence_earlier_projection_or_routing() {
    let device = Device::flex();
    let cfg = config(3, Some(3));
    let clean = init(LoopLm::new(cfg.clone(), &device).unwrap(), &device, None);
    let poisoned = init(LoopLm::new(cfg, &device).unwrap(), &device, Some("middle.2."));
    let clean_arm = DepthMix::new(&clean, MixMode::Gated);
    let poisoned_arm = DepthMix::new(&poisoned, MixMode::Gated);
    let a = clean_arm.forward(&IDS).unwrap();
    let b = poisoned_arm.forward(&IDS).unwrap();
    for depth in 0..3 {
        tensor_close(&a.output.activations[depth], &b.output.activations[depth]);
        tensor_close(&a.output.rows[depth].0, &b.output.rows[depth].0);
        tensor_close(&a.output.rows[depth].1, &b.output.rows[depth].1);
    }
    // Middle pass three was perturbed. Its incoming gate is still computed before that block.
    assert_input_prefix(&a, &b, IDS.len(), 4);
    assert!(different(&a.output.rows[3].0, &b.output.rows[3].0));
    assert!(different(&a.output.logits, &b.output.logits));

    let gate = values(a.inputs[1].current_weight.as_ref().unwrap());
    assert!(gate.iter().all(|&w| w > 0.0 && w < 1.0));
    assert!(gate[1..].iter().any(|w| (w - gate[0]).abs() > 1e-5));
}

#[test]
fn future_and_padding_perturbations_preserve_each_valid_depth_and_position() {
    let device = Device::flex();
    let model = init(LoopLm::new(config(3, Some(3)), &device).unwrap(), &device, None);
    let arm = DepthMix::new(&model, MixMode::Gated);
    let alternate = [2, 11, 5, 9, 15];
    let full = arm.forward(&IDS).unwrap();
    let future = arm.forward(&alternate).unwrap();
    let unpadded = arm.forward(&IDS[..3]).unwrap();
    let padded = arm.forward_padded(&IDS, 3).unwrap();
    let other_padding = arm.forward_padded(&[2, 11, 5, usize::MAX, 23, 9, 77], 3).unwrap();
    for candidate in [&full, &future] {
        assert_output_prefix(&candidate.output, &unpadded.output, 3);
        assert_input_prefix(candidate, &unpadded, 3, 5);
    }
    for candidate in [&padded, &other_padding] {
        assert_outputs(&candidate.output, &unpadded.output);
        assert_input_prefix(candidate, &unpadded, 3, 5);
        assert_eq!(candidate.valid, 3);
        assert_eq!(candidate.output.hidden.dims()[1], 3);
        assert!(candidate.output.activations.iter().all(|tensor| tensor.dims()[1] == 3));
        for (key, value) in &candidate.output.rows {
            assert_eq!(key.dims()[2], 3);
            assert_eq!(value.dims()[2], 3);
        }
        for input in &candidate.inputs[1..] {
            assert_eq!(input.current_weight.as_ref().unwrap().dims(), [1, 3, 1]);
        }
        assert_eq!(candidate.mix, unpadded.mix);
        assert_eq!(candidate.mix.extra_qkv_rows, 12);
        assert_eq!(candidate.mix.peak_carried_source_bytes, 96);
        assert_eq!(candidate.training_sources, unpadded.training_sources);
        assert_eq!(candidate.training_sources.saved_delta_bytes, 384);
        assert_eq!(candidate.training_sources.saved_gate_bytes, 48);
    }
    assert!(matches!(arm.forward_padded(&IDS, 0), Err(LoopError::Bounds)));
    assert!(matches!(arm.forward_padded(&IDS, 6), Err(LoopError::Bounds)));
    assert!(matches!(arm.forward_padded(&[17, 2], 1), Err(LoopError::Token(17))));
}

#[test]
fn gate_gradients_match_explicit_unroll_streaming_and_masked_padding() {
    let device = Device::flex().autodiff();
    let cfg = config(3, Some(3));
    let model = init(LoopLm::new(cfg.clone(), &device).unwrap(), &device, None);
    let reference = init(Reference::new(&cfg, &device), &device, None);
    let arm = DepthMix::new(&model, MixMode::Gated);
    let actual = arm.forward(&IDS).unwrap();
    let explicit = reference.forward(&IDS, &cfg, &device, Routing::Gate);
    let detached = reference.forward(&IDS, &cfg, &device, Routing::FrozenGateGradient);
    tensor_close(&actual.output.logits, &explicit.logits);
    tensor_close(&explicit.logits, &detached.logits);

    let expected = gradients(&reference, &sequence_loss(explicit).backward());
    let actual = gradients(&model, &sequence_loss(actual.output).backward());
    let detached = gradients(&reference, &sequence_loss(detached).backward());
    let streaming = gradients(&model, &stream_loss(&arm).backward());
    let padded = arm.forward_padded(&[2, 11, 5, 13, 3, usize::MAX, 19], IDS.len()).unwrap();
    let padded = gradients(&model, &sequence_loss(padded.output).backward());

    let mut gate_gradient_seen = false;
    assert_eq!(actual.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>());
    for (name, grad) in &actual {
        close(grad, &expected[name], GRADIENT, name);
        close(&streaming[name], &expected[name], GRADIENT, name);
        close(&padded[name], &expected[name], GRADIENT, name);
        for (&live, &stopped) in expected[name].iter().zip(&detached[name]) {
            assert!(stopped.is_finite(), "detached {name} gradient");
            gate_gradient_seen |= (live - stopped).abs() > comparison_bound(live, GRADIENT);
        }
    }
    assert!(gate_gradient_seen, "detaching the router must fail the gradient tolerance");
}

fn sequence_loss(output: SequenceOutput) -> Tensor<1> {
    let value = output.rows.last().unwrap().1.clone();
    // Probe the projected V tensor as well as the final logits to test the K/V path directly.
    weighted_sum(output.logits) + weighted_sum(value)
}

fn stream_loss(arm: &DepthMix<'_>) -> Tensor<1> {
    let mut state = arm.new_state(3, IDS.len()).unwrap();
    let mut traces = arm.prefill(&mut state, &IDS[..2]).unwrap();
    traces.extend(arm.prefill(&mut state, &IDS[2..4]).unwrap());
    traces.push(arm.step(&mut state, IDS[4]).unwrap());
    let (logits, tail_values): (Vec<_>, Vec<_>) = traces
        .into_iter()
        .map(|trace| (trace.output.logits, trace.output.blocks.last().unwrap().row.value.clone()))
        .unzip();
    weighted_sum(Tensor::cat(logits, 1)) + weighted_sum(Tensor::cat(tail_values, 2))
}

fn weighted_sum<const D: usize>(tensor: Tensor<D>) -> Tensor<1> {
    let shape = tensor.dims();
    let count = shape.into_iter().product::<usize>();
    let weight: Vec<_> = (0..count).map(|i| ((i * 17 % 31) as f32 - 12.0) / 17.0).collect();
    let weight = Tensor::<D>::from_data(TensorData::new(weight, shape), &tensor.device());
    (tensor * weight).sum()
}

fn assert_outputs(actual: &SequenceOutput, expected: &SequenceOutput) {
    assert_eq!(actual.logits.dims(), expected.logits.dims());
    assert_output_prefix(actual, expected, actual.logits.dims()[1]);
}

fn assert_output_prefix(actual: &SequenceOutput, expected: &SequenceOutput, len: usize) {
    let check = |a: &Tensor<3>, b: &Tensor<3>| {
        tensor_close(&a.clone().narrow(1, 0, len), &b.clone().narrow(1, 0, len));
    };
    check(&actual.logits, &expected.logits);
    check(&actual.hidden, &expected.hidden);
    assert_eq!(actual.activations.len(), expected.activations.len());
    for (a, b) in actual.activations.iter().zip(&expected.activations) {
        check(a, b);
    }
    assert_eq!(actual.rows.len(), expected.rows.len());
    for ((ak, av), (bk, bv)) in actual.rows.iter().zip(&expected.rows) {
        tensor_close(&ak.clone().narrow(2, 0, len), &bk.clone().narrow(2, 0, len));
        tensor_close(&av.clone().narrow(2, 0, len), &bv.clone().narrow(2, 0, len));
    }
}

fn assert_input_prefix(a: &MixSequence, b: &MixSequence, len: usize, depth: usize) {
    for (a, b) in a.inputs[..depth].iter().zip(&b.inputs[..depth]) {
        assert_eq!(a.available, b.available);
        assert_eq!(a.selected, b.selected);
        match (&a.current_weight, &b.current_weight) {
            (Some(a), Some(b)) => {
                tensor_close(&a.clone().narrow(1, 0, len), &b.clone().narrow(1, 0, len));
            }
            (None, None) => {}
            _ => panic!("router applied to different inputs"),
        }
    }
}
