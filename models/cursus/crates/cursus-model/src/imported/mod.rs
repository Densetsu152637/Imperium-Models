//! Unconverted native Cursus-loop checkpoint controls.

use burn::tensor::Device;

use crate::looped::{LoopConfig, LoopError, LoopLm, LoopWeights};

/// The label belongs to the admitted source. Initialized controls cannot substitute for imports.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeStatus {
    Initialized,
    Pretrained,
    Unavailable,
}

impl NativeStatus {
    pub fn available(source: Option<Self>) -> Self {
        source.unwrap_or(Self::Unavailable)
    }
}

/// The native-v1 mapping is an exact, complete, name-preserving Cursus loop layout.
pub struct NativeControl {
    model: LoopLm,
}

impl NativeControl {
    /// Loads the N-SOURCE-checked, unchanged tensor payload for the selected configuration.
    pub fn restore(
        config: LoopConfig,
        weights: LoopWeights,
        device: &Device,
    ) -> Result<Self, LoopError> {
        let model = LoopLm::restore_weights(config, weights, device)?;
        Ok(Self { model })
    }

    pub fn model(&self) -> &LoopLm {
        &self.model
    }
}
