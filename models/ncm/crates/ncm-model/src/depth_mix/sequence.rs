use crate::cache::build_mask;

use super::super::{LoopError, SequenceOutput};
use super::mixer::InputMixer;
use super::{DepthMix, InputUse, MixWork, TrainingSourceRetention};

/// One parallel forward pass with per-layer input provenance.
#[derive(Debug)]
pub struct MixSequence {
    /// Logits, residuals and projected K/V for the valid prefix, in position order.
    pub output: SequenceOutput,
    /// Number of valid positions executed and returned.
    pub valid: usize,
    /// Selected and available layer inputs, ordered from lead to tail.
    pub inputs: Vec<InputUse>,
    /// Extra projection, rotation and transient source payload attributable to mixing.
    pub mix: MixWork,
    /// Logical mixer-source payload under the training replay policy.
    pub training_sources: TrainingSourceRetention,
}

impl DepthMix<'_> {
    /// Executes the fixed schedule in layer order, in parallel across positions.
    ///
    /// This path is differentiable on an autodiff device.
    pub fn forward(&self, tokens: &[usize]) -> Result<MixSequence, LoopError> {
        let valid = tokens.len();
        if valid == 0 || valid > i32::MAX as usize {
            return Err(LoopError::Bounds);
        }
        self.check_tokens(tokens)?;
        let config = self.model.config();
        let device = self.model.embedding_weight().device();
        let positions: Vec<_> = (0..valid as i32).collect();
        let mask = build_mask(&device, &positions, &positions, config.window);
        let rope = self.model.rope(0, valid, &device);
        let mut residual = self.model.embed(tokens, &device);
        let item_bytes = residual.dtype().size();
        let blocks = config.middle_passes + 2;
        let mut mixer = InputMixer::new(self.mode, blocks);
        let mut activations = Vec::with_capacity(blocks);
        let mut rows = Vec::with_capacity(blocks);
        for (_, block) in self.blocks() {
            let (projection, key, value) = mixer.project(block, &residual, &rope, config);
            residual =
                block.apply(residual, projection, key.clone(), value.clone(), Some(mask.clone()));
            activations.push(residual.clone());
            rows.push((key, value));
        }
        let (hidden, logits) = self.model.readout(residual);
        let (inputs, mix) = mixer.finish();
        let training_sources = mix.training_sources(config.width, item_bytes);
        let output = SequenceOutput { activations, rows, hidden, logits };
        Ok(MixSequence { output, valid, inputs, mix, training_sources })
    }

    /// Runs only the first `valid` positions of one right-padded lane.
    ///
    /// The prefix must be nonempty, in bounds and in vocabulary. Suffix entries are
    /// padding placeholders and may contain any ID. All tensors, work and payload
    /// counts cover only the prefix.
    pub fn forward_padded(&self, tokens: &[usize], valid: usize) -> Result<MixSequence, LoopError> {
        self.forward(tokens.get(..valid).ok_or(LoopError::Bounds)?)
    }
}
