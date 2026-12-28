use burn::tensor::{Device, Tensor, TensorData};

use super::super::fixture::{assert_tensor, config, model, values, weights};
use super::super::{Feedback, FeedbackError, FeedbackMode, FeedbackWeights};

#[test]
fn rejects_a_future_summary_and_keeps_the_previous_commit_on_failed_restore() {
    let device = Device::flex();
    let model = model(config(Some(1)), &device);
    let feedback = Feedback::new(&model, FeedbackMode::Delayed(weights(&device, false))).unwrap();
    let mut state = feedback.new_state(2, 3).unwrap();
    feedback.step(&mut state, 1).unwrap();
    let saved = state.snapshot();
    let mut comparison = state.fork();
    let position = state.position();

    let mut corrupt = saved.clone();
    corrupt.summary.as_mut().unwrap().source.position = position;
    assert!(matches!(state.restore(&corrupt), Err(FeedbackError::Summary(1))));
    assert_eq!(state.position(), 1);
    assert_eq!(state.summary.as_ref().unwrap().source.position, 0);
    assert_tensor(&state.summary.as_ref().unwrap().value, &saved.summary.as_ref().unwrap().value);

    state.summary.as_mut().unwrap().source.position = position;
    assert!(matches!(feedback.stage(&state, 2), Err(FeedbackError::Summary(1))));
    assert_eq!(state.position(), 1);
    state.restore(&saved).unwrap();
    let actual = feedback.step(&mut state, 2).unwrap();
    let expected = feedback.step(&mut comparison, 2).unwrap();
    assert_tensor(&actual.trace.logits, &expected.trace.logits);
}

#[test]
fn feedback_overflow_leaves_committed_state_and_revision_intact() {
    let device = Device::flex();
    let model = model(config(Some(2)), &device);
    let mut matrices = weights(&device, false);
    matrices.up = Tensor::full([6, 8], 2.0, &device);
    let feedback = Feedback::new(&model, FeedbackMode::Delayed(matrices)).unwrap();
    let mut state = feedback.new_state(2, 3).unwrap();
    feedback.step(&mut state, 1).unwrap();
    let saved = state.snapshot();
    let valid_stage = feedback.stage(&state, 2).unwrap();

    // Keep the tag and shape legal while forcing a finite-input expansion overflow.
    state.summary.as_mut().unwrap().value = Tensor::full([1, 1, 6], f32::MAX, &device);
    assert!(matches!(feedback.stage(&state, 2), Err(FeedbackError::NonFiniteProjection)));
    assert!(matches!(
        feedback.prefill(&mut state, &[2, 3]),
        Err(FeedbackError::NonFiniteProjection)
    ));
    assert_eq!(state.position(), 1);
    assert_eq!(state.tokens().back().unwrap().lead.tag.position, 0);
    state.summary = saved.summary;
    feedback.commit(&mut state, valid_stage).unwrap();
    assert_eq!(state.position(), 2);
}

#[test]
fn second_token_projection_failure_rolls_back_a_prefill_chunk() {
    let device = Device::flex();
    let cfg = config(Some(2));
    let model = model(cfg.clone(), &device);
    let tokens = [2, 3];

    // With zero carry the first token has the ordinary tail residual. Project one
    // nonzero coordinate to roughly 2 so the next expansion overflows with finite weights.
    let mut plain = model.new_state(7, tokens.len()).unwrap();
    let first = model.step(&mut plain, tokens[0], cfg.full_schedule()).unwrap();
    let tail = values(&first.blocks.last().unwrap().activation);
    let (coordinate, residual) = tail
        .into_iter()
        .enumerate()
        .find(|(_, x)| x.is_finite() && x.abs() >= 1e-3)
        .expect("first tail residual has a usable coordinate");
    let mut down = vec![0.0; cfg.width];
    down[coordinate] = 2.0 / residual;
    let matrices = FeedbackWeights {
        down: Tensor::from_data(TensorData::new(down, [cfg.width, 1]), &device),
        up: Tensor::full([1, cfg.width], f32::MAX, &device),
    };
    let feedback = Feedback::new(&model, FeedbackMode::Delayed(matrices)).unwrap();
    let mut state = feedback.new_state(7, tokens.len()).unwrap();
    let staged = feedback.stage(&state, tokens[0]).unwrap();

    let mut fork = state.fork();
    let first = feedback.step(&mut fork, tokens[0]).unwrap();
    assert_eq!(fork.position(), 1);
    assert_eq!((first.work.compressions, first.work.expansions), (1, 0));
    let carry = &fork.summary.as_ref().unwrap().value;
    let compact = values(carry)[0];
    assert!(compact.is_finite() && compact > 1.0);
    let second = feedback.step(&mut fork, tokens[1]);
    assert!(matches!(second, Err(FeedbackError::NonFiniteProjection)));
    assert_eq!(fork.position(), 1);

    let chunk = feedback.prefill(&mut state, &tokens);
    assert!(matches!(chunk, Err(FeedbackError::NonFiniteProjection)));
    assert_eq!(state.position(), 0);
    assert_eq!(state.request(), 7);
    assert!(state.tokens().is_empty());
    assert!(state.summary.is_none());

    let committed = feedback.commit(&mut state, staged).unwrap();
    assert_eq!(state.position(), 1);
    assert_tensor(&committed.trace.logits, &first.trace.logits);
    let committed_summary = state.summary.as_ref().unwrap();
    let fork_summary = fork.summary.as_ref().unwrap();
    assert_eq!(committed_summary.source, fork_summary.source);
    assert_tensor(&committed_summary.value, &fork_summary.value);
}

#[test]
fn default_feedback_state_refuses_same_address_sibling_summary() {
    let device = Device::flex();
    let model = model(config(Some(2)), &device);
    let feedback = Feedback::new(&model, FeedbackMode::Delayed(weights(&device, false))).unwrap();
    let mut live = feedback.new_state(3, 3).unwrap();
    let mut sibling = live.fork();
    feedback.step(&mut live, 2).unwrap();
    feedback.step(&mut sibling, 2).unwrap();
    let mut mixed = live.snapshot();
    let stale = sibling.summary.unwrap();
    assert_eq!(live.summary.as_ref().unwrap().source, stale.source);
    assert_tensor(&live.summary.as_ref().unwrap().value, &stale.value);
    mixed.summary = Some(stale.clone());
    assert!(matches!(live.restore(&mixed), Err(FeedbackError::Summary(1))));
    let valid = live.snapshot();
    live.summary = Some(stale);
    assert!(matches!(feedback.stage(&live, 3), Err(FeedbackError::Summary(1))));
    live.restore(&valid).unwrap();
    assert!(feedback.step(&mut live, 3).is_ok());
}
