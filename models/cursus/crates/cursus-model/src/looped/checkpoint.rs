use std::path::Path;

use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::{Device, FloatDType};
use serde::{Deserialize, Serialize};

use crate::weights;

use super::{LoopConfig, LoopError, LoopLm};

/// Current descriptor version for dense loop weights.
pub const LOOP_WEIGHTS_VERSION: u32 = 1;

/// Safetensors header key holding the format tag, `cursus-loop-v<version>`.
const FORMAT_KEY: &str = "cursus_format";
/// Safetensors header key holding the [`LoopConfig`] as JSON.
const CONFIG_KEY: &str = "cursus_config";
/// The format tag before its [`LOOP_WEIGHTS_VERSION`].
const FORMAT_PREFIX: &str = "cursus-loop-v";
/// Most middle passes a checkpoint header may declare: shared middle weights have no tensor per
/// pass to bound them.
const MAX_FILE_MIDDLE_PASSES: usize = 4096;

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

fn file_error(error: impl std::fmt::Display) -> LoopError {
    LoopError::Weights(error.to_string())
}

impl LoopLm {
    /// The configuration in a loop checkpoint's header, without reading the tensors. `None` when
    /// the header carries neither loop key; one key without the other, another version or a
    /// configuration that does not parse is refused. So is one whose sizes the file cannot back:
    /// more parameters than its bytes hold, or over 4096 middle passes. Building a model
    /// allocates by these sizes.
    pub fn read_checkpoint_config(path: &Path) -> Result<Option<LoopConfig>, LoopError> {
        let metadata = weights::read_metadata(path).map_err(file_error)?;
        let (format, config) = match (metadata.get(FORMAT_KEY), metadata.get(CONFIG_KEY)) {
            (None, None) => return Ok(None),
            (Some(format), Some(config)) => (format, config),
            (None, Some(_)) => return Err(file_error(format!("the header has no `{FORMAT_KEY}`"))),
            (Some(_), None) => return Err(file_error(format!("the header has no `{CONFIG_KEY}`"))),
        };
        let version = format.strip_prefix(FORMAT_PREFIX).and_then(|v| v.parse::<u32>().ok());
        if version != Some(LOOP_WEIGHTS_VERSION) {
            return Err(LoopError::WeightDescriptor);
        }
        let config: LoopConfig = serde_json::from_str(config).map_err(file_error)?;
        // Two bytes is the narrowest float a weight file stores.
        let needed = config.weights()?.unique as u128 * 2;
        let held = std::fs::metadata(path).map_err(file_error)?.len();
        if needed > u128::from(held) {
            return Err(file_error(format!(
                "the header's config needs {needed} bytes of tensors but the file has {held}"
            )));
        }
        if config.middle_passes > MAX_FILE_MIDDLE_PASSES {
            return Err(file_error(format!(
                "the header's config has {} middle passes, over the {MAX_FILE_MIDDLE_PASSES} a \
                 checkpoint may declare",
                config.middle_passes
            )));
        }
        Ok(Some(config))
    }

    /// Writes the weights to one safetensors file with the format tag and configuration in its
    /// header. An existing file is replaced.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), LoopError> {
        let config = serde_json::to_string(&self.config).map_err(file_error)?;
        let mut store = SafetensorsStore::from_file(path)
            .overwrite(true)
            .metadata(FORMAT_KEY, format!("{FORMAT_PREFIX}{LOOP_WEIGHTS_VERSION}"))
            .metadata(CONFIG_KEY, config);
        self.save_into(&mut store).map_err(file_error)
    }

    /// Loads a file written by [`Self::save_checkpoint`], casting its floats to `dtype`. Every tensor
    /// must match the configuration in the header.
    pub fn load_checkpoint(
        path: &Path,
        dtype: FloatDType,
        device: &Device,
    ) -> Result<Self, LoopError> {
        let config = Self::read_checkpoint_config(path)?
            .ok_or_else(|| file_error(format!("the header has no `{FORMAT_KEY}`")))?;
        weights::load_weights(Self::new(config, device)?, path, dtype).map_err(file_error)
    }
}

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
