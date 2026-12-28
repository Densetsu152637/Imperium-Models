use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear};
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::{Device, Int, Tensor};
use serde::{Deserialize, Serialize};

use crate::layers::{dense_linear, init_normal};

use super::Error;

/// Version of the standalone draft-head safetensors descriptor.
pub const WEIGHTS_VERSION: u32 = 1;

/// Native head dimensions, with the same input width and vocabulary as the target.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DraftConfig {
    /// Width of the target's normalized hidden row.
    pub target_width: usize,
    /// Width of the recurrent draft state, at most the target width.
    pub state_width: usize,
    /// Shared token vocabulary size.
    pub vocab: usize,
}

impl DraftConfig {
    /// Counts stored scalars. Rejects zero, oversized or inconsistent dimensions.
    pub fn parameter_count(self) -> Result<usize, Error> {
        let Self { target_width, state_width, vocab } = self;
        if state_width == 0
            || state_width > target_width
            || target_width > i32::MAX as usize
            || !(1..=i32::MAX as usize).contains(&vocab)
        {
            return Err(Error::Config);
        }
        let count =
            state_width as u128 * (target_width as u128 + state_width as u128 + 2 * vocab as u128);
        usize::try_from(count).ok().filter(|&count| count <= i32::MAX as usize).ok_or(Error::Config)
    }
}

/// Standalone head descriptor and safetensors payload.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DraftWeights {
    /// The format version guarding the recurrent parameter layout.
    pub version: u32,
    /// Exact head dimensions.
    pub config: DraftConfig,
    /// The four trainable matrices in one safetensors payload.
    pub tensors: Vec<u8>,
}

/// A single recurrent auxiliary head. Target weights are owned by the decoder.
#[derive(Module, Debug)]
pub struct DraftHead {
    input: Linear,
    token: Embedding,
    recurrent: Linear,
    output: Linear,
    #[module(skip)]
    config: DraftConfig,
}

impl DraftHead {
    /// Initializes the head on a Burn device. Use an autodiff device for training.
    pub fn new(config: DraftConfig, device: &Device) -> Result<Self, Error> {
        config.parameter_count()?;
        let width = config.state_width;
        Ok(Self {
            input: dense_linear(config.target_width, width, device),
            token: EmbeddingConfig::new(config.vocab, width)
                .with_initializer(init_normal())
                .init(device),
            recurrent: dense_linear(width, width, device),
            output: dense_linear(width, config.vocab, device),
            config,
        })
    }

    /// Dimensions bound to these parameters.
    pub fn config(&self) -> DraftConfig {
        self.config
    }

    /// Exports this head without modifying or copying the target checkpoint.
    pub fn save_weights(&self) -> Result<DraftWeights, Error> {
        let mut store = SafetensorsStore::from_bytes(None);
        self.save_into(&mut store).map_err(weight_error)?;
        let tensors = store.get_bytes().map_err(weight_error)?;
        Ok(DraftWeights { version: WEIGHTS_VERSION, config: self.config, tensors })
    }

    /// Loads all head tensors after checking the expected architecture and format.
    pub fn restore_weights(
        config: DraftConfig,
        checkpoint: DraftWeights,
        device: &Device,
    ) -> Result<Self, Error> {
        if checkpoint.version != WEIGHTS_VERSION || checkpoint.config != config {
            return Err(Error::WeightDescriptor);
        }
        let mut head = Self::new(config, device)?;
        let mut store = SafetensorsStore::from_bytes(Some(checkpoint.tensors));
        let result = head.load_from(&mut store).map_err(weight_error)?;
        if !result.is_success() || !result.unused.is_empty() {
            return Err(weight_error(result));
        }
        Ok(head)
    }

    pub(super) fn check_hidden(&self, hidden: &Tensor<3>) -> Result<(), Error> {
        let [batch, rows, width] = hidden.dims();
        let weight = self.input.weight.val();
        if batch != 1
            || rows == 0
            || width != self.config.target_width
            || hidden.device() != weight.device()
            || hidden.dtype() != weight.dtype()
        {
            return Err(Error::Shape);
        }
        Ok(())
    }

    pub(super) fn start(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.input.forward(hidden).tanh()
    }

    pub(super) fn logits(&self, state: Tensor<3>) -> Tensor<3> {
        self.output.forward(state)
    }

    pub(super) fn advance(&self, state: Tensor<3>, previous: Tensor<2, Int>) -> Tensor<3> {
        (self.recurrent.forward(state) + self.token.forward(previous)).tanh()
    }
}

fn weight_error(error: impl std::fmt::Display) -> Error {
    Error::Weights(error.to_string())
}
