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
            let (logits, work) = self
                .prefill(&mut state, segment.tokens)?
                .into_iter()
                .map(|trace| {
                    let entry = ExitWork {
                        route: trace.route,
                        depth: trace.token.schedule.executed,
                        predictions: trace.predictions,
                        work: trace.work,
                    };
                    (trace.token.logits, entry)
                })
                .unzip();
            Ok((Tensor::cat(logits, 1), work))
        })
    }
}
