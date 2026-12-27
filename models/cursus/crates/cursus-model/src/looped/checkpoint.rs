use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use super::{LoopConfig, LoopError, LoopLm};

/// Current descriptor version for dense loop weights.
pub const LOOP_WEIGHTS_VERSION: u32 = 1;

/// Checkpoint descriptor and safetensors payload, separate from live decode state.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoopWeights {
    /// Version of this descriptor.
    pub version: u32,
    /// Exact configuration including the logical schedule.
    pub config: LoopConfig,
    /// All unique stored tensors, including the tied embedding once.
    pub tensors: Vec<u8>,
}

impl LoopLm {
    /// Exports the model's weights and the versioned descriptor required to reload them.
    pub fn save_weights(&self) -> Result<LoopWeights, LoopError> {
        let mut store = SafetensorsStore::from_bytes(None);
        self.save_into(&mut store).map_err(|error| LoopError::Weights(error.to_string()))?;
        let tensors = store.get_bytes().map_err(|error| LoopError::Weights(error.to_string()))?;
        Ok(LoopWeights { version: LOOP_WEIGHTS_VERSION, config: self.config.clone(), tensors })
    }

    /// Loads all tensors into a fresh model after exact descriptor validation.
    pub fn restore_weights(
        config: LoopConfig,
        checkpoint: LoopWeights,
        device: &Device,
    ) -> Result<Self, LoopError> {
        if checkpoint.version != LOOP_WEIGHTS_VERSION || checkpoint.config != config {
            return Err(LoopError::WeightDescriptor);
        }
        let mut model = Self::new(config, device)?;
        let mut store = SafetensorsStore::from_bytes(Some(checkpoint.tensors));
        let result =
            model.load_from(&mut store).map_err(|error| LoopError::Weights(error.to_string()))?;
        if !result.is_success() || !result.unused.is_empty() {
            return Err(LoopError::Weights(result.to_string()));
        }
        Ok(model)
    }
}
