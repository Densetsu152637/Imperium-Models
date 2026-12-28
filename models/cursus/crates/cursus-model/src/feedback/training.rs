use burn::tensor::Tensor;

use super::super::{ArmBatchOutput, ArmTrainingBatch};
use super::{Feedback, FeedbackError, TokenWork};

impl Feedback<'_> {
    /// Runs this feedback mode on validated lanes, keeping only final-pass rows.
    /// Each segment owns its carry. The dense loss discards padding and masked targets.
    pub fn forward_training(
        &self,
        batch: &ArmTrainingBatch<'_>,
    ) -> Result<ArmBatchOutput<Vec<TokenWork>>, FeedbackError> {
        batch.forward_segments(self.model, |segment| {
            let mut state =
                self.new_segment_state(segment.lane as u64, segment.segment, segment.tokens.len())?;
            let mut logits = Vec::with_capacity(segment.tokens.len());
            let mut work = Vec::with_capacity(segment.tokens.len());
            for &id in segment.tokens {
                let output = self.step(&mut state, id)?;
                // The differentiable graph remains attached to the logits.
                // Drop the descriptive source list before staging the next token.
                logits.push(output.trace.logits);
                work.push(output.work);
            }
            Ok((Tensor::cat(logits, 1), work))
        })
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Device, TensorData, activation::log_softmax};

    use super::super::{FeedbackMode, FeedbackWeights, fixture, oracle};
    use super::*;
    use crate::looped::TrainingLane;

    #[test]
    fn arm_training_parity_explicit_feedback_unroll() {
        let device = Device::flex().autodiff();
        let cfg = fixture::config(Some(2));
        let model = fixture::model(cfg.clone(), &device);
        let examples = [
            TrainingLane {
                tokens: &[1, 4, 2, 9, 6],
                observed: &[true, false, true, true],
                segment_starts: &[2],
            },
            TrainingLane::single(&[2, 11, 5], &[true, false]),
        ];
        let batch = ArmTrainingBatch::new(&cfg, &examples).unwrap();
        for mechanism in [oracle::Arm::Delayed, oracle::Arm::Correction] {
            let fixed = fixture::weights(&device, false);
            let make_weights = || FeedbackWeights {
                down: fixed.down.clone().require_grad(),
                up: fixed.up.clone().require_grad(),
            };
            let native = make_weights();
            let reference = make_weights();
            let from = |weights: &FeedbackWeights| FeedbackWeights {
                down: weights.down.clone(),
                up: weights.up.clone(),
            };
            let mode = match mechanism {
                oracle::Arm::Delayed => FeedbackMode::Delayed(from(&native)),
                oracle::Arm::Correction => FeedbackMode::SingleCorrection(from(&native)),
            };
            let replay = Feedback::new(&model, mode).unwrap();
            let forward = replay.forward_training(&batch).unwrap();
            let mut losses = Vec::new();
            for segment in batch.segments() {
                let mapping =
                    (0..segment.tokens.len()).map(|_| from(&reference)).collect::<Vec<_>>();
                let rows = oracle::unroll(&model, None, mechanism, &mapping, segment.tokens);
                for (index, row) in rows.into_iter().enumerate() {
                    let actual = forward.training.logits.clone().narrow(0, segment.lane, 1).narrow(
                        1,
                        segment.start + index,
                        1,
                    );
                    fixture::close(
                        &fixture::values(&actual),
                        &fixture::values(&row.logits),
                        1e-4,
                        0.0,
                        "feedback unrolled logit",
                    );
                    if let Some(target) = segment.target(index) {
                        let ids = Tensor::from_data(
                            TensorData::new(vec![target as i32], [1, 1, 1]),
                            &device,
                        );
                        losses.push(-log_softmax(row.logits, 2).gather(2, ids).sum());
                    }
                }
            }
            let ids = [2, 11, 5, 7];
            let mapping = (0..ids.len()).map(|_| from(&reference)).collect::<Vec<_>>();
            let explicit = oracle::unroll(&model, None, mechanism, &mapping, &ids);
            for cut in 0..=ids.len() {
                let mut state = replay.new_state(10, ids.len() + 1).unwrap();
                let first = replay.prefill(&mut state, &ids[..cut]).unwrap();
                let snapshot = state.snapshot();
                let edit = replay.step(&mut state, 1).unwrap();
                let mut edited = ids[..cut].to_vec();
                edited.push(1);
                let mapping = (0..edited.len()).map(|_| from(&reference)).collect::<Vec<_>>();
                let alternative = oracle::unroll(&model, None, mechanism, &mapping, &edited);
                fixture::close(
                    &fixture::values(&edit.trace.logits),
                    &fixture::values(&alternative.last().unwrap().logits),
                    1e-4,
                    0.0,
                    "edited feedback",
                );
                state.restore(&snapshot).unwrap();
                let rest = replay.prefill(&mut state, &ids[cut..]).unwrap();
                assert_eq!(first.len() + rest.len(), explicit.len());
                for (actual, expected) in first.into_iter().chain(rest).zip(&explicit) {
                    fixture::close(
                        &fixture::values(&actual.trace.logits),
                        &fixture::values(&expected.logits),
                        1e-4,
                        0.0,
                        "restored feedback",
                    );
                }
            }
            let actual = forward.training.loss_sum.backward();
            let reference_sum = losses.into_iter().reduce(|a, b| a + b).unwrap().backward();
            crate::looped::assert_named_gradients(&model, &actual, &reference_sum);
            for (arm_param, oracle_param) in
                [(&native.up, &reference.up), (&native.down, &reference.down)]
            {
                let actual = arm_param.grad(&actual).unwrap();
                let want = oracle_param.grad(&reference_sum).unwrap();
                fixture::close(
                    &fixture::values(&actual),
                    &fixture::values(&want),
                    1e-4,
                    0.0,
                    "feedback unrolled summed gradients",
                );
            }
        }
    }
}
