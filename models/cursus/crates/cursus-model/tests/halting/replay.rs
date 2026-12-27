use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Device, Gradients, Tensor};
use cursus_model::halting::{Decision, HaltTrace, HaltingArm, HaltingError, HaltingMode, Route};
use cursus_model::looped::{Depth, LoopError, LoopLm, MiddleWeights, Schedule, SequenceLayout};

use super::fixture::{
    BOUNDS, D, DEEP, H, SHALLOW, close, config, head, model, policy, same_tensor, same_trace,
    values, within,
};
use super::oracle;

#[test]
fn ragged_training_replay_chunked_prefill_and_incremental_agree() {
    let device = Device::flex();
    let model = model(Some(3), &device);
    let mode = HaltingMode::Adaptive(policy(head([1.0, 0.0], 0.0)));
    let arm = HaltingArm::new(&model, mode).unwrap();
    let (first, second) = ([0, 1, 3, 0, 1], [1, 2, 0]);
    let mut batch = [11, 12, 13].map(|request| arm.new_state(request, 5).unwrap());
    let traces = arm.prefill_batch(&mut batch, &[&first, &second, &[]]).unwrap();
    assert_eq!(traces[0][0].route, Route::Adaptive(Decision::Continue));
    assert_eq!(traces[1][0].route, Route::Adaptive(Decision::Stop));
    assert!(traces[2].is_empty());
    assert_eq!(batch[2].position(), 0);
    assert_rolling_window_work(&traces[0]);

    let expected_lanes = [(&first[..], 11, &traces[0]), (&second[..], 12, &traces[1])];
    for (input, request, batch_traces) in expected_lanes {
        oracle::compare(model.config(), input, batch_traces, request, &device);
        let mut chunked = arm.new_state(request, 5).unwrap();
        let mut incremental = arm.new_state(request, 5).unwrap();
        let mut chunk_traces = arm.prefill(&mut chunked, &input[..2]).unwrap();
        chunk_traces.extend(arm.prefill(&mut chunked, &input[2..]).unwrap());
        for ((expected, chunk), &id) in batch_traces.iter().zip(chunk_traces).zip(input) {
            let single = arm.step(&mut incremental, id).unwrap();
            same_trace(&expected.token, &chunk.token);
            same_trace(&expected.token, &single.token);
            assert_eq!(expected.route, single.route);
            assert_eq!(expected.work, single.work);
        }
    }

    // The full window still sees the shallow source at the next token, even on a deeper query.
    let mut lane = arm.new_state(21, 3).unwrap();
    assert_eq!(arm.step(&mut lane, 1).unwrap().token.schedule, SHALLOW);
    let mut control = model.new_state(21, 3).unwrap();
    model.step(&mut control, 1, SHALLOW).unwrap();
    let deep = model.step(&mut control, 0, DEEP).unwrap();
    let source = &deep.blocks[H].sources[0];
    assert_eq!(source.tag.depth, Depth::Middle(D));
    assert!(deep.blocks[H].visible[0]);
    assert_eq!(source.tag, lane.tokens()[0].middle[0].tag);
}

fn assert_rolling_window_work(traces: &[HaltTrace]) {
    // The first lane executes H,d,d,H,d. The newest three committed tokens at each
    // checked position therefore hold eleven rows, including one lead and tail per token.
    let depths = [H, D, D, H, D];
    assert_eq!(traces.len(), depths.len());
    for (position, &depth) in depths.iter().enumerate() {
        assert_eq!(traces[position].token.schedule, Schedule { readout: depth, executed: depth });
    }
    let expected = [(3, 20, 15, 0, 80, 40), (4, 12, 9, 2, 48, 24)];
    for (position, scored, visible, skipped, written, activations) in expected {
        let trace = &traces[position];
        let work = trace.work;
        assert_eq!(trace.token.blocks[0].row.tag.depth, Depth::Lead);
        assert_eq!(
            trace.token.blocks.last().unwrap().row.tag.depth,
            Depth::Tail { readout: depths[position] }
        );
        assert_eq!(work.block_tokens, depths[position] + 2);
        assert_eq!(work.inactive_middle, skipped);
        assert_eq!((work.score_slots, work.visible_pairs), (scored, visible));
        assert_eq!((work.score_scratch_bytes, work.kv_scratch_bytes), (16, 64));
        assert_eq!((work.written_kv_bytes, work.retained_kv_bytes), (written, 176));
        assert_eq!(work.trace_activation_bytes, activations);
    }
}

#[test]
fn suffix_perturbations_and_other_lanes_do_not_change_a_prefix_decision() {
    let model = model(Some(3), &Device::flex());
    let mode = HaltingMode::Adaptive(policy(head([1.0, 0.0], 0.0)));
    let arm = HaltingArm::new(&model, mode).unwrap();
    let mut lanes = [arm.new_state(4, 5).unwrap(), arm.new_state(5, 5).unwrap()];
    let mut isolated = lanes[0].fork();
    let left = arm.prefill(&mut isolated, &[0, 1, 2, 3]).unwrap();
    let right = arm.prefill_batch(&mut lanes, &[&[0, 1, 3, 2], &[3, 3, 3, 3, 3]]).unwrap();
    for (a, b) in left[..2].iter().zip(&right[0][..2]) {
        same_trace(&a.token, &b.token);
        assert_eq!(a.route, b.route);
        let a = a.predictions.unwrap();
        let b = b.predictions.unwrap();
        assert_eq!(
            [a.signed, a.repair, a.damage, a.later],
            [b.signed, b.repair, b.damage, b.later]
        );
    }
    assert!(right[1].iter().all(|trace| {
        trace.token.blocks.iter().all(|block| block.sources.iter().all(|row| row.tag.request == 5))
    }));
}

#[test]
fn disabled_maximum_early_late_and_invalid_scores_charge_actual_execution() {
    let model = model(None, &Device::flex());
    let inputs = [0, 1, 2];
    let full = model.forward(&inputs).unwrap();
    let early = HaltingMode::Adaptive(policy(head([0.0; 2], -5.0)));
    let late = HaltingMode::Adaptive(policy(head([0.0; 2], 5.0)));
    for (mode, route, depth, probe) in [
        (HaltingMode::Disabled, Route::Disabled, H, false),
        (early, Route::Adaptive(Decision::Stop), D, true),
        (late, Route::Adaptive(Decision::Continue), H, true),
    ] {
        let arm = HaltingArm::new(&model, mode).unwrap();
        let mut state = arm.new_state(7, 3).unwrap();
        let mut fixed = model.new_state(7, 3).unwrap();
        let schedule = Schedule { readout: depth, executed: depth };
        let traces = arm.prefill(&mut state, &inputs).unwrap();
        for (position, (&id, trace)) in inputs.iter().zip(&traces).enumerate() {
            same_trace(&trace.token, &model.step(&mut fixed, id, schedule).unwrap());
            if depth == H {
                same_tensor(&trace.token.logits, &full.logits.clone().narrow(1, position, 1));
            }
            assert_eq!(trace.route, route);
            assert_accounting(trace, depth, position, probe);
        }
        let work = model.config().work(&[schedule; 3], SequenceLayout::Streaming, 4).unwrap();
        let actual_blocks =
            traces.iter().map(|trace| trace.work.block_tokens as u128).sum::<u128>();
        let score_slots = traces.iter().map(|trace| trace.work.score_slots).sum::<u128>();
        assert_eq!(work.block_tokens, actual_blocks);
        assert_eq!(work.score_slots, score_slots);
        assert_eq!(work.retained_kv_bytes, traces.last().unwrap().work.retained_kv_bytes);
    }

    let invalid = policy(head([f64::MAX, 0.0], f64::MAX));
    let fallback = HaltingArm::new(&model, HaltingMode::Adaptive(invalid.clone())).unwrap();
    let got = fallback.step(&mut fallback.new_state(7, 1).unwrap(), 0).unwrap();
    assert_eq!(got.route, Route::Adaptive(Decision::Fallback));
    assert!(got.predictions.is_none());
    assert_accounting(&got, BOUNDS.fallback, 0, true);
    let mut fixed = model.new_state(7, 1).unwrap();
    let depth = BOUNDS.fallback;
    let schedule = Schedule { readout: depth, executed: depth };
    let fixed_trace = model.step(&mut fixed, 0, schedule).unwrap();
    same_trace(&got.token, &fixed_trace);

    let mut at_limit = invalid;
    at_limit.bounds.probe = H;
    at_limit.bounds.fallback = H;
    let maximum = HaltingArm::new(&model, HaltingMode::Adaptive(at_limit)).unwrap();
    let got = maximum.step(&mut maximum.new_state(7, 1).unwrap(), 0).unwrap();
    assert_eq!(got.route, Route::Adaptive(Decision::AtLimit));
    assert!(got.predictions.is_none());
    assert_accounting(&got, H, 0, false);
    same_tensor(&got.token.logits, &full.logits.narrow(1, 0, 1));
}

#[test]
fn second_pass_probe_scores_the_second_activation() {
    let model = model(None, &Device::flex());
    let run = |mode| {
        let arm = HaltingArm::new(&model, mode).unwrap();
        arm.step(&mut arm.new_state(7, 1).unwrap(), 0).unwrap()
    };
    let mut candidate = policy(head([1.0, 0.0], 0.0));
    let first_pass = run(HaltingMode::Adaptive(candidate.clone()));
    candidate.bounds.probe = 2;
    candidate.bounds.fallback = 2;
    let second_pass = run(HaltingMode::Adaptive(candidate));
    let fixed = run(HaltingMode::Fixed(2));

    assert_eq!(first_pass.route, Route::Adaptive(Decision::Continue));
    assert_eq!(second_pass.route, Route::Adaptive(Decision::Stop));
    let first_score = first_pass.predictions.unwrap().signed;
    let second_score = second_pass.predictions.unwrap().signed;
    assert!(first_score > 0.0 && second_score < 0.0);
    let projected = |trace: &HaltTrace, pass: usize| {
        f64::from(values(&trace.token.blocks[pass].activation)[0]).tanh()
    };
    assert!(within(first_score, projected(&first_pass, 1), 1e-12));
    assert!(within(second_score, projected(&fixed, 2), 1e-12));

    same_trace(&second_pass.token, &fixed.token);
    assert_accounting(&first_pass, H, 0, true);
    assert_accounting(&second_pass, 2, 0, true);
    assert_accounting(&fixed, 2, 0, false);
}

fn assert_accounting(trace: &HaltTrace, depth: usize, pos: usize, probe: bool) {
    let work = trace.work;
    let blocks = depth + 2;
    let keys = pos as u128 + 1;
    assert_eq!(trace.token.schedule, Schedule { readout: depth, executed: depth });
    assert_eq!(work.block_tokens, blocks);
    assert_eq!(work.inactive_middle, H - depth);
    assert_eq!(work.score_slots, blocks as u128 * keys);
    assert_eq!(work.visible_pairs, work.score_slots);
    assert_eq!(work.written_kv_bytes, blocks as u128 * 16);
    assert_eq!(work.retained_kv_bytes, keys * work.written_kv_bytes);
    assert_eq!(work.kv_scratch_bytes, keys * 16);
    assert_eq!(work.score_scratch_bytes, keys * 4);
    assert_eq!(work.trace_activation_bytes, blocks as u128 * 8);
    assert_eq!(work.gate_evaluations, probe as usize);
    assert_eq!(work.gate_affine_macs, if probe { 8 } else { 0 });
    assert_eq!(work.gate_feature_bytes, if probe { 8 } else { 0 });
    assert_eq!(work.elapsed, None);
}

#[test]
fn invalid_admission_and_batch_inputs_leave_all_requests_intact() {
    let device = Device::flex();
    let model = model(None, &device);
    for bounds in [
        cursus_model::halting::DepthBounds { probe: 2, fallback: 1, continuation: H },
        cursus_model::halting::DepthBounds { continuation: H + 1, ..BOUNDS },
    ] {
        let mut invalid = policy(head([0.0; 2], 0.0));
        invalid.bounds = bounds;
        assert!(matches!(
            HaltingArm::new(&model, HaltingMode::Adaptive(invalid)),
            Err(HaltingError::DepthBounds)
        ));
    }
    let mut bad_width = policy(head([0.0; 2], 0.0));
    bad_width.scorer.signed.weights.pop();
    assert!(matches!(
        HaltingArm::new(&model, HaltingMode::Adaptive(bad_width)),
        Err(HaltingError::InvalidPolicy)
    ));
    let untied_config =
        cursus_model::looped::LoopConfig { middle_weights: MiddleWeights::Untied, ..config(None) };
    let untied = LoopLm::new(untied_config, &device).unwrap();
    assert!(matches!(
        HaltingArm::new(&untied, HaltingMode::Adaptive(policy(head([0.0; 2], 0.0)))),
        Err(HaltingError::DepthBounds)
    ));

    let arm = HaltingArm::new(&model, HaltingMode::Disabled).unwrap();
    let mut states = [arm.new_state(1, 2).unwrap(), arm.new_state(2, 2).unwrap()];
    assert!(matches!(arm.prefill_batch(&mut states, &[&[]]), Err(HaltingError::LaneCount)));
    assert!(matches!(
        arm.prefill_batch(&mut states, &[&[0], &[1, 4]]),
        Err(HaltingError::Loop(LoopError::Token(4)))
    ));
    assert!(matches!(
        arm.prefill_batch(&mut states, &[&[0], &[0, 1, 2]]),
        Err(HaltingError::Loop(LoopError::Bounds))
    ));
    assert!(states.iter().all(|state| state.position() == 0));
    assert!(states.iter().all(|state| state.tokens().is_empty()));
}

#[test]
fn rollback_is_atomic_and_request_or_arm_changes_invalidate_restores() {
    let model = model(Some(3), &Device::flex());
    let mode = HaltingMode::Adaptive(policy(head([1.0, 0.0], 0.0)));
    let arm = HaltingArm::new(&model, mode).unwrap();
    let mut state = arm.new_state(31, 10).unwrap();
    arm.prefill(&mut state, &[1, 0]).unwrap();
    let checkpoint = state.snapshot();
    let mut at_checkpoint = state.fork();
    let mut corrupt = checkpoint.clone();
    assert!(corrupt.middle_depth_tag_mut(0, H).is_none());
    *corrupt.middle_depth_tag_mut(0, 1).unwrap() = Depth::Middle(2);
    arm.prefill(&mut state, &[3, 2, 1, 0]).unwrap();
    assert_eq!(state.tokens().front().unwrap().lead.tag.position, 3);
    let mut unchanged = state.fork();
    assert!(matches!(state.restore(&corrupt), Err(LoopError::CacheRows(0))));
    assert!(matches!(
        state.restore(&checkpoint.clone().position_only()),
        Err(LoopError::PositionOnly)
    ));
    same_trace(
        &arm.step(&mut state, 0).unwrap().token,
        &arm.step(&mut unchanged, 0).unwrap().token,
    );
    state.restore(&checkpoint).unwrap();
    same_trace(
        &arm.step(&mut state, 2).unwrap().token,
        &arm.step(&mut at_checkpoint, 2).unwrap().token,
    );

    let mut another = arm.new_state(31, 10).unwrap();
    assert!(matches!(another.restore(&checkpoint), Err(LoopError::ForeignState)));
    assert_eq!(another.position(), 0);
    let other_arm = HaltingArm::new(&model, HaltingMode::Disabled).unwrap();
    assert!(matches!(
        other_arm.step(&mut state, 0),
        Err(HaltingError::Loop(LoopError::ForeignState))
    ));
    assert_eq!(state.position(), 3);
    let mut other_state = other_arm.new_state(31, 10).unwrap();
    assert!(matches!(other_state.restore(&checkpoint), Err(LoopError::ForeignState)));
    state.reset(31);
    assert!(matches!(state.restore(&checkpoint), Err(LoopError::ForeignState)));
    assert_eq!(state.position(), 0);
    assert!(state.tokens().is_empty());
}

#[test]
fn discrete_gate_keeps_selected_burn_gradients() {
    let device = Device::flex().autodiff();
    let adaptive = model(None, &device);
    let fixed = model(None, &device);
    let mode = HaltingMode::Adaptive(policy(head([1.0, 0.0], 0.0)));
    let arm = HaltingArm::new(&adaptive, mode).unwrap();
    let mut state = arm.new_state(44, 3).unwrap();
    let ids = [1, 0, 3];
    let traces = arm.prefill(&mut state, &ids).unwrap();
    let mut raw = fixed.new_state(44, 3).unwrap();
    let baseline: Vec<_> = ids
        .into_iter()
        .zip(&traces)
        .map(|(id, trace)| fixed.step(&mut raw, id, trace.token.schedule).unwrap())
        .collect();
    let adaptive_tail = traces.last().unwrap().token.logits.clone();
    let fixed_tail = baseline.last().unwrap().logits.clone();
    let adaptive_grads = selected_gradient(&adaptive, adaptive_tail);
    let fixed_grads = selected_gradient(&fixed, fixed_tail);
    assert!(adaptive_grads.iter().any(|value| value.abs() > 1e-4));
    close(&adaptive_grads, &fixed_grads);
}

fn selected_gradient(model: &LoopLm, logits: Tensor<3>) -> Vec<f32> {
    struct Visitor<'a> {
        grads: &'a Gradients,
        path: Vec<String>,
        values: Vec<f32>,
    }
    impl ModuleVisitor for Visitor<'_> {
        fn enter_module(&mut self, name: &str, _container_type: &str) {
            self.path.push(name.to_owned());
        }

        fn exit_module(&mut self, _name: &str, _container_type: &str) {
            self.path.pop();
        }

        fn visit_float<const RANK: usize>(&mut self, param: &Param<Tensor<RANK>>) {
            if self.path.join(".") == "middle.0.attn.o.weight" {
                let tensor = param.val().grad(self.grads).unwrap();
                self.values = tensor.into_data().try_into_vec().unwrap();
            }
        }
    }
    let grads = logits.narrow(2, 1, 1).sum().backward();
    let mut visitor = Visitor { grads: &grads, path: Vec::new(), values: Vec::new() };
    model.visit(&mut visitor);
    assert_eq!(visitor.values.len(), 4);
    visitor.values
}
