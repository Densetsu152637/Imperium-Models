use std::collections::VecDeque;

use burn::tensor::{Device, Tensor, TensorData};
use serde_json::Value;

use crate::halting::{
    AdaptivePolicy, AffineScore, Decision, DecisionRule, DepthBounds, FrozenScorer, GainEstimator,
    HaltingArm, HaltingMode, Route,
};
use crate::looped::depth_mix::{DepthMix, MixMode};
use crate::looped::feedback::{Feedback, FeedbackMode, FeedbackWeights};
use crate::looped::{CachedToken, Depth, LoopConfig, LoopLm, MiddleWeights, Schedule};

use super::super::decoder::Readout;
use super::super::{DecoderState, End, Prefix, Slot, Target};
use super::{
    PROMPT, axis_model, greedy_control, loop_config, model, options, oracle_id, request,
    same_token, same_trace, values,
};

const FEEDBACK_SPEC: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../experiments/princeps-feedback/pair-v1.json"
));
const MIX_SPEC: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../experiments/princeps-depth-mix/pair-v1.json"
));
const HORIZON: usize = 4;

fn compare_readout(prefix: Prefix<'_>, readout: &Readout) {
    assert_eq!(prefix.logits, values(&readout.token.logits).as_slice());
    assert_eq!(values(prefix.hidden), values(&readout.token.hidden));
    assert_eq!(prefix.schedule, readout.token.schedule);
    assert_eq!(prefix.halting, readout.halting);
}

pub(super) fn compare_state(got: &DecoderState, want: &DecoderState) {
    assert_eq!(got.position(), want.position());
    match (got, want) {
        (DecoderState::Loop(got), DecoderState::Loop(want)) => {
            assert_eq!(got.request(), want.request());
        }
        (DecoderState::Halting(got), DecoderState::Halting(want)) => {
            assert_eq!(got.request(), want.request());
        }
        (DecoderState::Feedback(got), DecoderState::Feedback(want)) => {
            assert_eq!(got.request(), want.request());
            let summary = |state: &crate::looped::feedback::FeedbackState| {
                state.summary_payload().map(|(source, value)| (source, values(value)))
            };
            assert_eq!(summary(got), summary(want), "delayed feedback sidecar diverged");
        }
        (DecoderState::DepthMix(got), DecoderState::DepthMix(want)) => {
            assert_eq!(got.retained_kv_bytes(), want.retained_kv_bytes());
        }
        _ => panic!("state variant changed"),
    }
    let got = tokens(got);
    let want = tokens(want);
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(want) {
        same_token(got, want);
    }
}

fn tokens(state: &DecoderState) -> &VecDeque<CachedToken> {
    match state {
        DecoderState::Loop(state) => state.tokens(),
        DecoderState::Halting(state) => state.tokens(),
        DecoderState::Feedback(state) => state.tokens(),
        DecoderState::DepthMix(state) => state.tokens(),
    }
}

fn start(target: Target<'_>) -> (DecoderState, Readout) {
    let req = request(16);
    let mut state = target.new_state(req.id, req.max_positions).unwrap();
    let [first, rest @ ..] = PROMPT;
    let mut trace = target.step(&mut state, first).unwrap();
    for token in rest {
        trace = target.step(&mut state, token).unwrap();
    }
    (state, trace)
}

fn serial(
    target: Target<'_>,
    state: &mut DecoderState,
    next: &Readout,
    legal: &[bool],
) -> (usize, Readout) {
    let token = oracle_id(&values(&next.token.logits), legal);
    (token, target.step(state, token).unwrap())
}

fn replay_cut(target: Target<'_>, cut: usize, correct_ids: &[usize], legal: &[bool]) {
    let vocab = legal.len();
    let mut slot = Slot::new(target, request(16), Some(greedy_control(vocab)), &PROMPT).unwrap();
    let (mut reference, mut last) = start(target);
    let full = cut == HORIZON;
    let expected_len = cut + 1;
    let mut draft = correct_ids[..HORIZON].to_vec();
    if !full {
        draft[cut] = (draft[cut] + 1) % vocab;
        // If one of these IDs were ever inspected or applied, the branch would fail.
        draft[cut + 1..].fill(usize::MAX);
    }

    let revision = slot.revision();
    let branch = slot.begin(&revision).unwrap();
    let batch = slot.verify(&branch, &draft, options(HORIZON + 1, true)).unwrap();
    assert_eq!(batch.tokens, correct_ids[..expected_len]);
    assert_eq!(batch.accepted, cut);
    assert_eq!(batch.corrected, !full);
    assert_eq!(batch.bonus, full);
    assert_eq!(batch.end, if full { End::Exhausted } else { End::Rejection });
    compare_state(slot.state(), &reference);
    for expected in &correct_ids[..expected_len] {
        let (id, step) = serial(target, &mut reference, &last, legal);
        assert_eq!(&id, expected);
        last = step;
    }
    let pending = slot.pending(&branch).unwrap();
    compare_state(pending.state, &reference);
    compare_readout(pending, &last);
    assert_eq!(slot.commit(&branch).unwrap(), [batch]);
    compare_readout(slot.prefix(), &last);
    compare_state(slot.state(), &reference);

    for _ in 0..2 {
        let branch = slot.begin(&slot.revision()).unwrap();
        let (id, next) = serial(target, &mut reference, &last, legal);
        assert_eq!(slot.serial(&branch, 1).unwrap().tokens, [id]);
        slot.commit(&branch).unwrap();
        compare_readout(slot.prefix(), &next);
        compare_state(slot.state(), &reference);
        last = next;
    }

    // Probe attention sources after publication on the exact installed frame.
    let mut actual = slot.state().fork();
    let (_, expected_trace) = serial(target, &mut reference, &last, legal);
    let actual_trace = target.step(&mut actual, oracle_id(slot.next_logits(), legal)).unwrap();
    same_trace(&actual_trace.token, &expected_trace.token);
    assert_eq!(actual_trace.halting, expected_trace.halting);
}

fn replay(target: Target<'_>, vocab: usize) {
    let legal = vec![true; vocab];
    let (mut state, mut last) = start(target);
    let expected = (0..=HORIZON)
        .map(|_| {
            let (id, next) = serial(target, &mut state, &last, &legal);
            last = next;
            id
        })
        .collect::<Vec<_>>();
    for cut in 0..=HORIZON {
        replay_cut(target, cut, &expected, &legal);
    }
}

#[test]
fn fixed_loop_verifies_every_cut_at_the_shared_weight_and_work_shapes() {
    let device = Device::flex();
    let shared = loop_config();
    for cfg in [
        shared.clone(),
        LoopConfig { middle_weights: MiddleWeights::Untied, middle_passes: 1, ..shared.clone() },
        LoopConfig { middle_weights: MiddleWeights::Untied, ..shared },
    ] {
        let target = model(cfg.clone(), &device);
        replay(Target::Loop { model: &target, schedule: cfg.full_schedule() }, cfg.vocab);
        if cfg.middle_weights == MiddleWeights::Shared {
            let schedule = Schedule { readout: 1, executed: cfg.middle_passes };
            replay(Target::Loop { model: &target, schedule }, cfg.vocab);
        }
    }
}

#[test]
fn verifies_all_cuts_with_real_adaptive_stop_and_continue_routes() {
    let device = Device::flex();
    let cfg = LoopConfig { vocab: 4, width: 2, heads: 1, head_dim: 2, ff: 4, ..loop_config() };
    let target = model(cfg.clone(), &device);
    for (bias, decision) in [(0.0, Decision::Stop), (1.0, Decision::Continue)] {
        let head = |bias| AffineScore { weights: vec![0.0; cfg.width], bias };
        let mode = HaltingMode::Adaptive(AdaptivePolicy {
            bounds: DepthBounds { probe: 1, fallback: 2, continuation: cfg.middle_passes },
            rule: DecisionRule {
                estimator: GainEstimator::Signed,
                state_weight: 0.0,
                price_per_pass: 0.125,
            },
            scorer: FrozenScorer {
                signed: head(bias),
                repair: head(0.0),
                damage: head(0.0),
                later: head(0.0),
            },
        });
        let arm = HaltingArm::new(&target, mode).unwrap();
        let arm = Target::Halting(&arm);
        let (_, trace) = start(arm);
        assert_eq!(trace.halting, Some(Route::Adaptive(decision)));
        replay(arm, cfg.vocab);
    }
}

#[test]
fn verifies_a_deep_query_that_reads_a_retained_shallow_row() {
    let device = Device::flex();
    let model = axis_model(&device);
    let cfg = model.config();
    let zero = || AffineScore { weights: vec![0.0; cfg.width], bias: 0.0 };
    let mode = HaltingMode::Adaptive(AdaptivePolicy {
        bounds: DepthBounds { probe: 1, fallback: 2, continuation: cfg.middle_passes },
        rule: DecisionRule {
            estimator: GainEstimator::Signed,
            state_weight: 0.0,
            price_per_pass: 0.125,
        },
        scorer: FrozenScorer {
            signed: AffineScore { weights: vec![1.0, 0.0], bias: 0.0 },
            repair: zero(),
            damage: zero(),
            later: zero(),
        },
    });
    let arm = HaltingArm::new(&model, mode).unwrap();
    let target = Target::Halting(&arm);
    let (mut state, last) = start(target);
    assert_eq!(last.halting, Some(Route::Adaptive(Decision::Continue)));
    assert_eq!(
        tokens(&state).iter().map(|row| row.schedule.executed).collect::<Vec<_>>(),
        [3, 1, 3]
    );
    let legal = vec![true; cfg.vocab];
    let (id, next) = serial(target, &mut state, &last, &legal);
    assert_eq!(id, 3);
    assert_eq!(next.halting, Some(Route::Adaptive(Decision::Continue)));
    let deep = &next.token.blocks[cfg.middle_passes];
    let (source, visible) = deep
        .sources
        .iter()
        .zip(&deep.visible)
        .find(|(source, _)| source.tag.position == 1)
        .unwrap();
    assert_eq!(source.tag.depth, Depth::Middle(1));
    assert!(*visible);
    super::same_row(source, &tokens(&state)[0].middle[0]);
    replay(target, cfg.vocab);
}

fn feedback_weights(device: &Device, width: usize, bottleneck: usize) -> FeedbackWeights {
    let matrix = |scale, dim| {
        let values: Vec<_> =
            (0..width * bottleneck).map(|i| ((i * scale % 31) as f32 - 15.0) / 29.0).collect();
        Tensor::from_data(TensorData::new(values, dim), device)
    };
    FeedbackWeights { down: matrix(7, [width, bottleneck]), up: matrix(13, [bottleneck, width]) }
}

#[test]
fn verifies_feedback_sidecar_and_rollover_with_both_real_feedback_arms() {
    let device = Device::flex();
    let pair: Value = serde_json::from_str(FEEDBACK_SPEC).unwrap();
    let cfg: LoopConfig = serde_json::from_value(pair["backbone"].clone()).unwrap();
    let target = model(cfg.clone(), &device);
    check_feedback(&target, FeedbackMode::Disabled);
    for bottleneck in [&pair["bottleneck"], &pair["shared_weight_control"]["bottleneck"]] {
        let bottleneck = bottleneck.as_u64().unwrap() as usize;
        let weights = || feedback_weights(&device, cfg.width, bottleneck);
        check_feedback(&target, FeedbackMode::Delayed(weights()));
        check_feedback(&target, FeedbackMode::SingleCorrection(weights()));
    }

    let matched = [
        &pair["weight_control"],
        &pair["shared_weight_control"]["config"],
        &pair["delayed_work"]["config"],
        &pair["correction_work"]["config"],
    ];
    for control in matched {
        for middle_weights in [MiddleWeights::Shared, MiddleWeights::Untied] {
            let cfg = LoopConfig {
                middle_weights,
                middle_passes: control["middle_passes"].as_u64().unwrap() as usize,
                ff: control["ff"].as_u64().unwrap() as usize,
                ..cfg.clone()
            };
            let target = model(cfg.clone(), &device);
            replay(Target::Loop { model: &target, schedule: cfg.full_schedule() }, cfg.vocab);
        }
    }
}

fn check_feedback(model: &LoopLm, mode: FeedbackMode) {
    let active_delay = matches!(&mode, FeedbackMode::Delayed(_));
    let feedback = Feedback::new(model, mode).unwrap();
    let arm = Target::Feedback(&feedback);
    let (state, _) = start(arm);
    let DecoderState::Feedback(state) = state else {
        panic!("expected feedback state");
    };
    assert_eq!(state.summary_payload().is_some(), active_delay);
    replay(arm, model.config().vocab);
}

#[test]
fn verifies_depth_mix_cache_and_continuation_for_the_matched_fixture() {
    let device = Device::flex();
    let pair: Value = serde_json::from_str(MIX_SPEC).unwrap();
    let cfg = LoopConfig {
        middle_passes: pair["mixed_depth"].as_u64().unwrap() as usize,
        middle_weights: MiddleWeights::Untied,
        ..loop_config()
    };
    let target = model(cfg.clone(), &device);
    for mode in [MixMode::Disabled, MixMode::Identity, MixMode::PreviousAndCurrent, MixMode::Gated]
    {
        let arm = DepthMix::new(&target, mode);
        replay(Target::DepthMix(&arm), cfg.vocab);
    }
}

fn planted_leak(target: Target<'_>) -> (DecoderState, DecoderState, DecoderState) {
    let (base, _) = start(target);
    let mut serial = base.fork();
    let mut repaired = base.fork();
    let mut leaked = base;
    // The observed output is forced to one common ID. Only the contaminated
    // path has seen the rejected alternative immediately before that decision.
    target.step(&mut serial, 4).unwrap();
    target.step(&mut repaired, 4).unwrap();
    target.step(&mut leaked, 5).unwrap();
    for state in [&mut serial, &mut repaired, &mut leaked] {
        let readout = target.step(state, 3).unwrap();
        assert_eq!(readout.token.blocks[0].row.tag.position, 4);
    }
    (serial, repaired, leaked)
}

#[test]
fn equal_output_text_does_not_hide_a_rejected_delayed_summary() {
    let device = Device::flex();
    let cfg = LoopConfig { middle_weights: MiddleWeights::Untied, ..loop_config() };
    let model = model(cfg.clone(), &device);
    let arm = Feedback::new(&model, FeedbackMode::Delayed(feedback_weights(&device, cfg.width, 6)))
        .unwrap();
    let (serial, repaired, leaked) = planted_leak(Target::Feedback(&arm));
    compare_state(&repaired, &serial);
    require_drift("delayed feedback sidecar diverged", || compare_state(&leaked, &serial));
}

#[test]
fn equal_output_text_does_not_hide_a_rejected_mixed_projection() {
    let device = Device::flex();
    let cfg = LoopConfig { middle_weights: MiddleWeights::Untied, ..loop_config() };
    let model = model(cfg, &device);
    let arm = DepthMix::new(&model, MixMode::PreviousAndCurrent);
    let (serial, repaired, leaked) = planted_leak(Target::DepthMix(&arm));
    compare_state(&repaired, &serial);
    let serial = &tokens(&serial)[1].middle[0];
    let leaked = &tokens(&leaked)[1].middle[0];
    assert_eq!(serial.tag, leaked.tag);
    require_drift("retained key payload diverged", || super::same_row(leaked, serial));
}

fn require_drift(expected: &str, check: impl FnOnce()) {
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(check))
        .expect_err("the planted branch must fail the serial comparison");
    let message = failure
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| failure.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(message.contains(expected), "unexpected fixture failure: {message}");
}
