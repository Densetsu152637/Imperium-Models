use std::panic::{AssertUnwindSafe, catch_unwind};

use burn::tensor::{Device, Tensor, TensorData};

use crate::looped::feedback::{Feedback, FeedbackMode, FeedbackWeights};
use crate::looped::{LoopError, MiddleWeights};
use crate::verification::{Control, Error, Sampling, Slot, StepWork, Target, VerifyWork};

use super::fixture::{
    A, B, C, NEGATIVE, PROMPT, all, mask, model, options, request, same_slots, serial, target,
};

#[test]
fn failed_prefill_charges_attempted_and_completed_work_separately() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let request = request(Sampling::Greedy);
    let unrestricted = || Control::new(all(), None, None);
    let mut work = StepWork::default();
    let refused =
        Slot::new_metered(target, request, Some(unrestricted()), &[A, usize::MAX], &mut work);
    assert!(matches!(refused, Err(Error::Loop(LoopError::Token(usize::MAX)))));
    assert_eq!((work.attempted, work.completed, work.block_tokens, work.readouts), (2, 1, 4, 1));
    let actual =
        Slot::new_metered(target, request, Some(unrestricted()), &[A, B], &mut work).unwrap();
    let expected = Slot::new(target, request, Some(unrestricted()), &[A, B]).unwrap();
    same_slots(&actual, &expected);
    assert_eq!((work.attempted, work.completed, work.block_tokens, work.readouts), (4, 3, 12, 3));
}

#[test]
fn failed_and_cancelled_verification_charges_work_and_preserves_authoritative_state() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let request = request(Sampling::Greedy);
    let control = || Control::new(mask(&[A, C]), None, None);
    let mut slot = Slot::new(target, request, Some(control()), &PROMPT).unwrap();
    let mut oracle = Slot::new(target, request, Some(control()), &PROMPT).unwrap();
    let mut work = VerifyWork::default();
    let revision = slot.revision();
    let branch = slot.begin(&revision).unwrap();
    assert!(matches!(
        slot.verify_metered(&branch, &[A, usize::MAX], options(4, false), &mut work),
        Err(Error::Token(usize::MAX))
    ));
    assert!(matches!(slot.pending(&branch), Err(Error::Stale)));
    assert_eq!((work.examined, work.target.attempted, work.target.completed), (2, 1, 1));
    same_slots(&slot, &oracle);

    let cancelled = slot.begin(&revision).unwrap();
    let rejected =
        slot.verify_metered(&cancelled, &[A, C, B], options(4, false), &mut work).unwrap();
    assert_eq!(rejected.tokens, [A, A]);
    assert_eq!(rejected.accepted, 1);
    assert!(rejected.corrected);
    assert_eq!(slot.pending(&cancelled).unwrap().state.position(), 3);
    same_slots(&slot, &oracle);
    slot.cancel(&cancelled).unwrap();
    assert!(matches!(slot.pending(&cancelled), Err(Error::Stale)));
    assert_eq!((work.examined, work.target.completed, work.target.block_tokens), (4, 3, 12));
    same_slots(&slot, &oracle);

    let retried = slot.begin(&revision).unwrap();
    let batch = slot.verify_metered(&retried, &[A, C, B], options(4, false), &mut work).unwrap();
    assert_eq!(slot.commit(&retried).unwrap(), [batch]);
    assert!(matches!(slot.begin(&revision), Err(Error::Stale)));
    assert_eq!(serial(&mut oracle, 1).tokens, [A]);
    assert_eq!(serial(&mut oracle, 1).tokens, [A]);
    same_slots(&slot, &oracle);
    assert_eq!((work.examined, work.target.completed, work.target.block_tokens), (6, 5, 20));
}

#[test]
fn rejects_a_leaked_branch_even_when_output_logits_and_next_id_match() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let request = request(Sampling::Greedy);
    let control = || Control::new(mask(&[B]), None, None);
    let mut verified = Slot::new(target, request, Some(control()), &[A, A, B]).unwrap();
    let mut leaked = Slot::new(target, request, Some(control()), &[A, NEGATIVE, B]).unwrap();
    assert_eq!(leaked.next_logits(), verified.next_logits());
    assert_eq!(serial(&mut leaked, 1).tokens, serial(&mut verified, 1).tokens);
    assert_eq!(leaked.next_logits(), verified.next_logits());
    assert!(catch_unwind(AssertUnwindSafe(|| same_slots(&leaked, &verified))).is_err());
}

pub(super) fn feedback_weights(device: &Device) -> FeedbackWeights {
    FeedbackWeights {
        down: Tensor::from_data(TensorData::new(vec![0.1_f32, 0.2], [2, 1]), device),
        up: Tensor::from_data(TensorData::new(vec![0.3_f32, -0.1], [1, 2]), device),
    }
}

#[test]
fn feedback_meter_includes_provisional_blocks_absent_from_the_final_trace() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Untied);
    let arm =
        Feedback::new(&model, FeedbackMode::SingleCorrection(feedback_weights(&device))).unwrap();
    let target = Target::Feedback(&arm);
    let request = request(Sampling::Greedy);
    let control = || Control::new(mask(&[B]), None, None);
    let mut direct = arm.new_state(request.id, request.max_positions).unwrap();
    let prime = arm.step(&mut direct, A).unwrap();
    let next = arm.step(&mut direct, B).unwrap();
    assert_eq!(next.trace.blocks.len(), 4);
    assert_eq!(next.work.block_tokens, 7);
    let mut prefill = StepWork::default();
    let mut slot =
        Slot::new_metered(target, request, Some(control()), &PROMPT, &mut prefill).unwrap();
    let mut reference = Slot::new(target, request, Some(control()), &PROMPT).unwrap();
    let mut work = VerifyWork::default();
    let branch = slot.begin(&slot.revision()).unwrap();
    assert_eq!(
        slot.verify_metered(&branch, &[A], options(1, false), &mut work).unwrap().tokens,
        [B]
    );
    slot.commit(&branch).unwrap();
    assert_eq!(serial(&mut reference, 1).tokens, [B]);
    same_slots(&slot, &reference);
    assert_eq!(prefill.block_tokens, prime.work.block_tokens);
    assert_eq!(work.target.block_tokens, next.work.block_tokens);
    assert_eq!(work.target.feedback_projections, 2);
    assert_eq!(work.target.readouts, 1);
}

#[test]
fn rejects_different_state_variants_with_matching_outputs() {
    use crate::draft::parity::{ParityError, compare_slots};
    use crate::looped::depth_mix::{DepthMix, MixMode};

    let device = Device::flex();
    let model = model(&device, MiddleWeights::Untied);
    let mix = DepthMix::new(&model, MixMode::Disabled);
    let request = request(Sampling::Greedy);
    let control = || Some(Control::new(all(), None, None));
    let fixed = Slot::new(target(&model), request, control(), &PROMPT).unwrap();
    let same = Slot::new(target(&model), request, control(), &PROMPT).unwrap();
    let wrong = Slot::new(Target::DepthMix(&mix), request, control(), &PROMPT).unwrap();
    assert_eq!(fixed.next_logits(), wrong.next_logits());
    assert_eq!(fixed.state().position(), wrong.state().position());
    let crate::verification::DecoderState::Loop(fixed_state) = fixed.state() else {
        panic!("expected fixed-loop state");
    };
    let crate::verification::DecoderState::DepthMix(wrong_state) = wrong.state() else {
        panic!("expected depth-mix state");
    };
    let original = &fixed_state.tokens()[0].lead.key;
    let substitute = &wrong_state.tokens()[0].lead.key;
    assert_eq!(original.clone().into_data(), substitute.clone().into_data());
    assert_eq!(compare_slots(&fixed, &wrong), Err(ParityError::StateKind));
    same_slots(&fixed, &same);
}

#[test]
fn catches_transient_wrong_rows_before_they_roll_out() {
    use crate::draft::measurement::{Outcome, replay_boundary};
    use crate::draft::parity::ParityError;

    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let request = request(Sampling::Greedy);
    let control = || Some(Control::new(mask(&[B]), None, None));
    let mut oracle = Slot::new(target, request, control(), &PROMPT).unwrap();
    let mut contaminated = Slot::new(target, request, control(), &[NEGATIVE]).unwrap();
    let mut genuine = Slot::new(target, request, control(), &PROMPT).unwrap();
    let mut genuine_oracle = Slot::new(target, request, control(), &PROMPT).unwrap();
    assert_eq!(serial(&mut contaminated, 1).tokens, [B]);
    assert_eq!(serial(&mut genuine, 1).tokens, [B]);
    assert_eq!(
        replay_boundary(&contaminated, &mut oracle, &[B], &mut VerifyWork::default()),
        Err(Outcome::Diverged(ParityError::Cache))
    );
    assert_eq!(
        replay_boundary(&genuine, &mut genuine_oracle, &[B], &mut VerifyWork::default()),
        Ok(())
    );

    for _ in 0..3 {
        assert_eq!(serial(&mut contaminated, 1).tokens, serial(&mut oracle, 1).tokens);
    }
    same_slots(&contaminated, &oracle);
}

#[test]
fn interrupted_reference_replay_retains_attempted_target_work() {
    use crate::draft::measurement::{Outcome, replay_boundary};
    use crate::draft::parity::ParityError;

    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let request = request(Sampling::Greedy);
    let control = || Some(Control::new(mask(&[B]), None, None));
    let mut candidate = Slot::new(target, request, control(), &PROMPT).unwrap();
    let mut reference = Slot::new(target, request, control(), &PROMPT).unwrap();
    assert_eq!(serial(&mut candidate, 1).tokens, [B]);
    assert_eq!(serial(&mut candidate, 1).tokens, [B]);
    let initial_position = reference.state().position();
    let mut attempted = VerifyWork::default();
    assert_eq!(
        replay_boundary(&candidate, &mut reference, &[B, C, B], &mut attempted),
        Err(Outcome::Diverged(ParityError::Output))
    );
    assert_eq!(reference.state().position(), initial_position + 1);
    assert_eq!((attempted.target.attempted, attempted.target.completed), (2, 2));
    assert_eq!(attempted.target.readouts, 2);
    assert_eq!(candidate.state().position(), initial_position + 2);
}
