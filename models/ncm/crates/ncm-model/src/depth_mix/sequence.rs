use burn::tensor::{Bool, Device, Tensor, TensorData};

use crate::cache::build_mask;

use super::super::{LoopError, SequenceOutput};
use super::mixer::InputMixer;
use super::{DepthMix, InputUse, MixWork};

/// One parallel forward pass with per-layer input provenance.
#[derive(Debug)]
pub struct MixSequence {
    /// Logits, residuals and projected K/V in physical position order.
    pub output: SequenceOutput,
    /// Number of unpadded positions eligible for readout or loss.
    pub valid: usize,
    /// Selected and available layer inputs, ordered from lead to tail.
    pub inputs: Vec<InputUse>,
    /// Extra projection, rotation and source payload attributable to mixing.
    pub mix: MixWork,
}

impl DepthMix<'_> {
    /// Executes the fixed schedule in layer order, in parallel across positions.
    ///
    /// This path is differentiable on an autodiff device.
    pub fn forward(&self, tokens: &[usize]) -> Result<MixSequence, LoopError> {
        self.forward_padded(tokens, tokens.len())
    }

    /// Runs one right-padded lane with `valid` nonempty prefix positions.
    ///
    /// All IDs, including padding, must be in vocabulary. Each padding query
    /// attends only to itself, and no prefix query can see a padding key.
    /// Callers must restrict readout and loss to the first `valid` positions.
    pub fn forward_padded(&self, tokens: &[usize], valid: usize) -> Result<MixSequence, LoopError> {
        if valid == 0 || valid > tokens.len() || tokens.len() > i32::MAX as usize {
            return Err(LoopError::Bounds);
        }
        self.check_tokens(tokens)?;
        let config = self.model.config();
        let device = self.model.embedding_weight().device();
        let mask = sequence_mask(&device, tokens.len(), valid, config.window);
        let rope = self.model.rope(0, tokens.len(), &device);
        let mut residual = self.model.embed(tokens, &device);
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
        let output = SequenceOutput { activations, rows, hidden, logits };
        Ok(MixSequence { output, valid, inputs, mix })
    }
}

fn sequence_mask(
    device: &Device,
    len: usize,
    valid: usize,
    window: Option<usize>,
) -> Tensor<2, Bool> {
    if len == valid {
        let positions: Vec<_> = (0..len as i32).collect();
        return build_mask(device, &positions, &positions, window);
    }
    let window = window.unwrap_or(len);
    let bits: Vec<_> = (0..len)
        .flat_map(|query| {
            (0..len).map(move |key| {
                if query >= valid {
                    key != query
                } else {
                    key > query || query - key >= window
                }
            })
        })
        .collect();
    Tensor::from_data(TensorData::new(bits, [len, len]), device)
}
