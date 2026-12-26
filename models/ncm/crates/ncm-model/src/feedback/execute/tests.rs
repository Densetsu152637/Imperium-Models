use burn::tensor::{Device, Tensor};

use super::super::fixture::{assert_tensor, close, config, model, values, weights};
use super::{Feedback, FeedbackError, FeedbackMode, Pass, TokenWork};
use crate::looped::Depth;

#[test]
fn rejects_intact_provisional_applications_and_stale_payloads() {
    let device = Device::flex();
    let model = model(config(Some(2)), &device);
    let feedback =
        Feedback::new(&model, FeedbackMode::SingleCorrection(weights(&device, false))).unwrap();
    let mut state = feedback.new_state(4, 3).unwrap();
    feedback.step(&mut state, 2).unwrap();
    let prefix = &state.prefix;
    let rope = model.rope(prefix.position(), 1, prefix.device());
    let input = model.embed(&[11], prefix.device());
    let lead = model.stream_block(&model.lead, Depth::Lead, input, prefix, &rope);
    let mut work = TokenWork::default();

    let original = prefix.tokens().back().unwrap().clone();
    let provisional =
        feedback.suffix(prefix, &rope, lead.activation.clone(), Pass::Provisional, &mut work);
    for depth in [Depth::Middle(1), Depth::Tail { readout: 2 }] {
        for corrupt_key in [true, false] {
            let corrected = lead.activation.clone() + 0.25;
            let mut final_pass = feedback.suffix(prefix, &rope, corrected, Pass::Final, &mut work);
            let (stale, target) = match depth {
                Depth::Middle(_) => (&provisional.middle[0], &mut final_pass.middle[0]),
                Depth::Tail { .. } => (&provisional.tail, &mut final_pass.tail),
                Depth::Lead => unreachable!(),
            };
            let before = target.trace().row.clone();
            assert_eq!(before.tag, stale.trace().row.tag);
            target.substitute_payload(stale, corrupt_key);
            let replacement = &target.trace().row;
            assert_eq!(replacement.tag, before.tag);
            if corrupt_key {
                assert_tensor(&replacement.key, &stale.trace().row.key);
                assert_ne!(values(&replacement.key), values(&before.key));
                assert_tensor(&replacement.value, &before.value);
            } else {
                assert_tensor(&replacement.value, &stale.trace().row.value);
                assert_ne!(values(&replacement.value), values(&before.value));
                assert_tensor(&replacement.key, &before.key);
            }
            assert!(matches!(
                final_pass.prepare(prefix, lead.clone()),
                Err(FeedbackError::RowOrigin(1))
            ));
        }
    }
    // The original provisional suffix still has valid receipts and row tags.
    assert!(matches!(provisional.prepare(prefix, lead), Err(FeedbackError::RowOrigin(1))));
    assert_eq!(state.position(), 1);
    let retained = state.tokens().back().unwrap();
    assert_eq!(retained.middle[0].tag, original.middle[0].tag);
    assert_tensor(&retained.middle[0].key, &original.middle[0].key);
    assert_tensor(&retained.middle[0].value, &original.middle[0].value);
    assert_eq!(retained.tail.tag, original.tail.tag);
    assert_tensor(&retained.tail.key, &original.tail.key);
    assert_tensor(&retained.tail.value, &original.tail.value);
}

#[test]
fn scalar_signals_have_the_ordered_values_and_gradients() {
    let device = Device::flex().autodiff();
    let w = Tensor::<1>::full([1], 2.0, &device).require_grad();
    let one = Tensor::<1>::ones([1], &device);
    let first = w.clone() * one.clone();
    let carry = (first * 0.25).clamp(-1.0, 1.0);
    let delayed = w.clone() * (Tensor::zeros([1], &device) + carry);
    close(&values(&delayed), &[1.0], 0.0, 0.0, "delay");
    let grad = w.grad(&delayed.backward()).unwrap();
    close(&values(&grad), &[1.0], 0.0, 0.0, "delayed derivative");

    let w = Tensor::<1>::full([1], 2.0, &device).require_grad();
    let provisional = w.clone() * one.clone();
    let corrected = w.clone() * (one + (provisional * 0.25).clamp(-1.0, 1.0));
    close(&values(&corrected), &[3.0], 0.0, 0.0, "correction");
    let grad = w.grad(&corrected.backward()).unwrap();
    close(&values(&grad), &[2.0], 0.0, 0.0, "correction derivative");
}

#[test]
fn finite_expansions_clip_both_signs_and_overflowing_summaries_fail() {
    let device = Device::flex();
    let mut matrices = weights(&device, false);
    matrices.down = Tensor::full([8, 6], 2.0, &device);
    matrices.up = Tensor::full([6, 8], 2.0, &device);
    for sign in [-1.0, 1.0] {
        let compact = Tensor::full([1, 1, 6], sign, &device);
        let injection = matrices.expand(compact).unwrap();
        close(&values(&injection), &[sign; 8], 0.0, 0.0, "clipped injection");
    }
    let residual = Tensor::full([1, 1, 8], f32::MAX, &device);
    assert!(matches!(matrices.compress(&residual), Err(FeedbackError::NonFiniteProjection)));
}
