use burn::tensor::Tensor;
use burn::tensor::activation::sigmoid;

use crate::layers::Rope;

use super::super::LoopConfig;
use super::super::block::{DenseBlock, Projection};
use super::{InputUse, MixControl, MixMode};

/// Additional work and live tensor payload attributable to the mixer.
///
/// Counts cover active mixer operations, including the otherwise unused query
/// from the second full projection. Allocator and autodiff graph lifetimes are
/// outside the payload estimates. The ordinary block and cache costs are separate.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MixWork {
    /// Position rows fed into the second full QKV projection.
    pub extra_qkv_rows: u128,
    /// Extra multiplies with accumulation in the full QKV linear.
    pub extra_qkv_macs: u128,
    /// Extra multiplies with accumulation in query and key rotation.
    pub extra_rope_macs: u128,
    /// Scalar additions and scales used to form the extra projection's input.
    pub mix_element_ops: u128,
    /// Scalar reductions and scales to compute the gate's mean input difference.
    pub gate_mean_ops: u128,
    /// Scalar sigmoid evaluations for routing.
    pub gate_sigmoids: u128,
    /// Payload bytes for the gate weights returned in the output trace.
    pub gate_trace_bytes: u128,
    /// Largest previous-input payload carried between logical blocks, in bytes.
    pub peak_carried_source_bytes: u128,
    /// Largest pre-projection mixed-input payload, in bytes.
    pub peak_mixed_input_bytes: u128,
}

/// Logical mixer-source payload for replaying a parallel training pass.
///
/// Save one feature delta and one gate weight per active gated layer and valid
/// position. Reuse the ordinary forward's block inputs and recompute the blend and
/// extra projection. For the fixed mean, replay needs only the ordinary inputs.
/// These are shape counts for this policy, independent of backend allocations,
/// ordinary activations and the rest of the backward graph.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TrainingSourceRetention {
    /// Saved feature deltas across all gated positions and logical layers, in bytes.
    pub saved_delta_bytes: u128,
    /// Saved gate weights, in bytes. These are also reported as gate trace payload.
    pub saved_gate_bytes: u128,
}

impl MixWork {
    pub(super) fn training_sources(
        self,
        width: usize,
        item_bytes: usize,
    ) -> TrainingSourceRetention {
        TrainingSourceRetention {
            saved_delta_bytes: self.gate_sigmoids * width as u128 * item_bytes as u128,
            saved_gate_bytes: self.gate_trace_bytes,
        }
    }

    /// Adds work from disjoint inputs and keeps the maximum payload of either run.
    pub(super) fn append(&mut self, other: Self) {
        self.extra_qkv_rows += other.extra_qkv_rows;
        self.extra_qkv_macs += other.extra_qkv_macs;
        self.extra_rope_macs += other.extra_rope_macs;
        self.mix_element_ops += other.mix_element_ops;
        self.gate_mean_ops += other.gate_mean_ops;
        self.gate_sigmoids += other.gate_sigmoids;
        self.gate_trace_bytes += other.gate_trace_bytes;
        self.peak_carried_source_bytes =
            self.peak_carried_source_bytes.max(other.peak_carried_source_bytes);
        self.peak_mixed_input_bytes = self.peak_mixed_input_bytes.max(other.peak_mixed_input_bytes);
    }
}

pub(super) struct InputMixer {
    mode: MixMode,
    gain: Option<Tensor<1>>,
    control: Option<MixControl>,
    previous_input: Option<Tensor<3>>,
    uses: Vec<InputUse>,
    work: MixWork,
}

impl InputMixer {
    pub(super) fn new(
        mode: MixMode,
        gain: Option<Tensor<1>>,
        control: Option<MixControl>,
        capacity: usize,
    ) -> Self {
        Self {
            mode,
            gain,
            control,
            previous_input: None,
            uses: Vec::with_capacity(capacity),
            work: MixWork::default(),
        }
    }

    pub(super) fn project(
        &mut self,
        block: &DenseBlock,
        input: &Tensor<3>,
        rope: &Rope,
        config: &LoopConfig,
    ) -> (Projection, Tensor<4>, Tensor<4>) {
        let index = self.uses.len();
        let prior = self.previous_input.take();
        // Capture the ordinary input before applying the block. Carry no source past the tail.
        if matches!(self.mode, MixMode::PreviousAndCurrent | MixMode::Gated)
            && index <= config.middle_passes
        {
            self.previous_input = Some(input.clone());
            self.work.peak_carried_source_bytes =
                self.work.peak_carried_source_bytes.max(payload_bytes(input));
        }

        let original = block.project(input, rope);
        let (selected, key, value, current_weight) = if let Some(prior) = prior {
            let (gated, weight) = self.blend(prior.clone(), input);
            let kv_input = match self.control {
                Some(MixControl::Identity) => input.clone(),
                Some(MixControl::EarlierInputWeights) => prior,
                None | Some(MixControl::ComputeAndDiscard) => gated,
            };
            self.account_projection(&kv_input, config);
            let mixed = block.project(&kv_input, rope);
            match self.control {
                None => (index - 1..=index, mixed.key, mixed.value, weight),
                Some(MixControl::Identity) => (index..=index, mixed.key, mixed.value, None),
                Some(MixControl::EarlierInputWeights) => {
                    (index - 1..=index - 1, mixed.key, mixed.value, None)
                }
                Some(MixControl::ComputeAndDiscard) => {
                    (index..=index, original.key.clone(), original.value.clone(), None)
                }
            }
        } else {
            (index..=index, original.key.clone(), original.value.clone(), None)
        };
        self.uses.push(InputUse { available: index + 1, selected, current_weight });
        (original, key, value)
    }

    fn blend(&mut self, prior: Tensor<3>, input: &Tensor<3>) -> (Tensor<3>, Option<Tensor<3>>) {
        let [batch, positions, width] = input.dims().map(|dim| dim as u128);
        let elements = batch * positions * width;
        if self.mode == MixMode::Gated {
            let delta = input.clone() - prior.clone();
            let mean = delta.clone().mean_dim(2);
            let score = if let Some(gain) = &self.gain {
                self.work.mix_element_ops += batch * positions;
                mean * gain.clone().reshape([1, 1, 1])
            } else {
                mean
            };
            let weight = sigmoid(score);
            self.work.mix_element_ops += 3 * elements;
            self.work.gate_mean_ops += elements;
            self.work.gate_sigmoids += batch * positions;
            self.work.gate_trace_bytes += payload_bytes(&weight);
            (prior + delta * weight.clone(), Some(weight))
        } else {
            self.work.mix_element_ops += 2 * elements;
            ((prior + input.clone()) * 0.5, None)
        }
    }

    fn account_projection(&mut self, mixed_input: &Tensor<3>, config: &LoopConfig) {
        let [batch, positions, width] = mixed_input.dims().map(|dim| dim as u128);
        let rows = batch * positions;
        let head_dim = config.head_dim as u128;
        let kv_width = config.kv_heads as u128 * head_dim;
        self.work.extra_qkv_rows += rows;
        self.work.extra_qkv_macs += rows * width * (width + 2 * kv_width);
        self.work.extra_rope_macs +=
            rows * (config.heads + config.kv_heads) as u128 * head_dim * head_dim;
        self.work.peak_mixed_input_bytes =
            self.work.peak_mixed_input_bytes.max(payload_bytes(mixed_input));
    }

    pub(super) fn finish(self) -> (Vec<InputUse>, MixWork) {
        (self.uses, self.work)
    }
}

pub(super) fn payload_bytes<const D: usize>(tensor: &Tensor<D>) -> u128 {
    let elements = tensor.dims().into_iter().map(|dim| dim as u128).product::<u128>();
    elements * tensor.dtype().size() as u128
}
