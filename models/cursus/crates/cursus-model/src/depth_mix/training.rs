use super::super::{ArmBatchOutput, ArmTrainingBatch, LoopError};
use super::{DepthMix, MixWork};

impl DepthMix<'_> {
    /// Runs the differentiable mixer on independent valid segments and sums the shifted loss.
    pub fn forward_training(
        &self,
        batch: &ArmTrainingBatch<'_>,
    ) -> Result<ArmBatchOutput<MixWork>, LoopError> {
        batch.forward_segments(self.model, |segment| {
            let output = self.forward(segment.tokens)?;
            Ok((output.output.logits, output.mix))
        })
    }
}
