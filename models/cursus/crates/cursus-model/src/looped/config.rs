use serde::{Deserialize, Serialize};

/// Storage for the middle block parameters.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MiddleWeights {
    /// A single learned block is applied at each middle depth.
    Shared,
    /// Each middle depth has its own learned block.
    Untied,
}

/// Uniform dense-attention decoder. Lead and tail always have separate weights.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoopConfig {
    /// Size of both the input vocabulary and the tied next-token head.
    pub vocab: usize,
    /// Residual stream width.
    pub width: usize,
    /// Number of query heads.
    pub heads: usize,
    /// Number of key and value heads.
    pub kv_heads: usize,
    /// Even number of values per head.
    pub head_dim: usize,
    /// SwiGLU intermediate width.
    pub ff: usize,
    /// Maximum number of middle passes. Logical depth includes two outer blocks.
    pub middle_passes: usize,
    /// Middle parameter storage.
    pub middle_weights: MiddleWeights,
    /// Visible positions, including the current token. None selects full attention.
    pub window: Option<usize>,
    /// RoPE frequency base.
    pub rope_base: f64,
    /// Divisor for absolute positions in RoPE.
    pub rope_scale: f64,
    /// Epsilon used by each RMS norm.
    pub norm_eps: f64,
}

/// Number of unique scalar parameters. The embedding is counted once.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeightCounts {
    /// Shared input embedding and output head.
    pub embedding: usize,
    /// One transformer block, including two norms.
    pub block: usize,
    /// Unique stored blocks, including the lead and tail.
    pub stored_blocks: usize,
    /// Norm immediately before the output head.
    pub final_norm: usize,
    /// Sum of unique parameters.
    pub unique: usize,
}

impl LoopConfig {
    /// Returns the exact dense parameter count, without allocating a model.
    pub fn weights(&self) -> Result<WeightCounts, LoopError> {
        self.validate()?;
        let width = self.width as u128;
        let query = self.heads as u128 * self.head_dim as u128;
        let kv = self.kv_heads as u128 * self.head_dim as u128;
        let block = width * (2 * query + 2 * kv + 3 * self.ff as u128 + 2);
        let embedding = self.vocab as u128 * width;
        let stored_blocks = match self.middle_weights {
            MiddleWeights::Shared => 3,
            MiddleWeights::Untied => self.middle_passes + 2,
        };
        let unique = embedding + block * stored_blocks as u128 + width;
        Ok(WeightCounts {
            embedding: usize::try_from(embedding).map_err(|_| LoopError::Bounds)?,
            block: usize::try_from(block).map_err(|_| LoopError::Bounds)?,
            stored_blocks,
            final_norm: self.width,
            unique: usize::try_from(unique).map_err(|_| LoopError::Bounds)?,
        })
    }

    fn validate(&self) -> Result<(), LoopError> {
        if [
            self.vocab,
            self.width,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.ff,
            self.middle_passes,
            self.window.unwrap_or(1),
        ]
        .into_iter()
        .any(|size| size == 0 || size > i32::MAX as usize)
        {
            return Err(LoopError::Bounds);
        }
        if !self.heads.is_multiple_of(self.kv_heads)
            || !self.head_dim.is_multiple_of(2)
            || self.heads.checked_mul(self.head_dim) != Some(self.width)
            || [self.rope_base, self.rope_scale, self.norm_eps]
                .into_iter()
                .any(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(LoopError::Config);
        }
        Ok(())
    }

    /// Whether these dimensions can run at `schedule`: untied weights run only the full depth.
    pub fn check_schedule(&self, schedule: Schedule) -> Result<(), LoopError> {
        self.validate()?;
        schedule.validate(self)
    }

    /// The full-depth schedule used by the uncached sequence path.
    pub fn full_schedule(&self) -> Schedule {
        Schedule { readout: self.middle_passes, executed: self.middle_passes }
    }

    pub(super) fn check_token(&self, token: usize) -> Result<(), LoopError> {
        if token >= self.vocab {
            return Err(LoopError::Token(token));
        }
        Ok(())
    }
}

/// A fixed execution request for a single token.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Schedule {
    /// Middle activation passed to the tail, numbered from one.
    pub readout: usize,
    /// Number of middle passes to execute and commit.
    pub executed: usize,
}

impl Schedule {
    pub(super) fn validate(self, config: &LoopConfig) -> Result<(), LoopError> {
        if self.readout == 0
            || self.readout > self.executed
            || self.executed > config.middle_passes
            || (config.middle_weights == MiddleWeights::Untied && self != config.full_schedule())
        {
            return Err(LoopError::Schedule(self));
        }
        Ok(())
    }
}

/// Invalid model input, streaming state, or weight checkpoint.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoopError {
    /// Zero size, excessive position count, or arithmetic overflow.
    #[error("decoder dimensions or positions are out of bounds")]
    Bounds,
    /// Heads, normalization or positional encoding settings are incompatible.
    #[error("invalid dense decoder configuration")]
    Config,
    /// The input is outside the configured vocabulary.
    #[error("token {0} is outside the configured vocabulary")]
    Token(usize),
    /// Depth selection is out of range or unsupported by the weights.
    #[error("unsupported decoder schedule {0:?}")]
    Schedule(Schedule),
    /// The cache belongs to a different model, device, or request.
    #[error("state belongs to a different decoder or request")]
    ForeignState,
    /// The snapshot has no K/V contents.
    #[error("a position alone cannot restore cache contents")]
    PositionOnly,
    /// A retained row has an unexpected tag, shape or position.
    #[error("incompatible cache rows at position {0}")]
    CacheRows(usize),
    /// Checkpoint version or architecture is incompatible.
    #[error("checkpoint version or decoder configuration differs")]
    WeightDescriptor,
    /// One or more saved tensors are invalid.
    #[error("invalid decoder checkpoint tensors: {0}")]
    Weights(String),
}
