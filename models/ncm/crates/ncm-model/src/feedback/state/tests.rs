use burn::tensor::{Device, Tensor};

use super::super::fixture::{assert_tensor, config, model, weights};
use super::super::{Feedback, FeedbackError, FeedbackMode};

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
    assert!(matches!(feedback.prefill(&mut state, &[2, 3]), Err(FeedbackError::NonFiniteProjection)));
    assert_eq!(state.position(), 1);
    assert_eq!(state.tokens().back().unwrap().lead.tag.position, 0);
    state.summary = saved.summary;
    feedback.commit(&mut state, valid_stage).unwrap();
    assert_eq!(state.position(), 2);
}
