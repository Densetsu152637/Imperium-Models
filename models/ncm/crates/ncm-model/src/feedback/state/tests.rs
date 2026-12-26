use burn::tensor::Device;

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
