use burn::tensor::Tensor;

use crate::looped::{ArmBatchOutput, ArmTrainingBatch};

use super::{HaltingArm, HaltingError, PredictedGains, Route, TokenWork};

/// Selected depth, route and work at one real training position.
#[derive(Clone, Copy, Debug)]
pub struct ExitWork {
    pub route: Route,
    pub depth: usize,
    /// Observed gate prediction, if the scorer completed successfully.
    pub predictions: Option<PredictedGains>,
    pub work: TokenWork,
}

impl HaltingArm<'_> {
    /// Replays the selected depths with autodiff and without differentiating the decision.
    pub fn forward_training(
        &self,
        batch: &ArmTrainingBatch<'_>,
    ) -> Result<ArmBatchOutput<Vec<ExitWork>>, HaltingError> {
        batch.forward_segments(self.model(), |segment| {
            let mut state =
                self.new_segment_state(segment.lane as u64, segment.segment, segment.tokens.len())?;
            let mut logits = Vec::with_capacity(segment.tokens.len());
            let mut work = Vec::with_capacity(segment.tokens.len());
            for &id in segment.tokens {
                let trace = self.step(&mut state, id)?;
                work.push(ExitWork {
                    route: trace.route,
                    depth: trace.token.schedule.executed,
                    predictions: trace.predictions,
                    work: trace.work,
                });
                // Keep differentiable logits and compact receipts. Source history
                // handles belong only to this token and its active cache.
                logits.push(trace.token.logits);
            }
            Ok((Tensor::cat(logits, 1), work))
        })
    }
}
