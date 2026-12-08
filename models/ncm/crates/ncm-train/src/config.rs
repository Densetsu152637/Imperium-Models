//! The run configuration: one TOML file per run.
//!
//! ```toml
//! kind = "tok"          # model kind (`ncm-train kinds` lists them)
//! seed = 1              # model init and data order; the held-out windows have their own seed
//! out_dir = "runs/tok-20m-s1"
//!
//! [arch]                # the model's config, as in configs/*.toml (or `arch_file = "..."`)
//! model = "tok"
//! # ...
//!
//! [data]
//! dir = "data/tokens"
//! seq = 4096
//!
//! [batch]
//! micro_batch = 2
//! accum = 8             # sequences per optimiser step = micro_batch * accum
//!
//! [budget]
//! tokens = 300_000_000  # or: seconds = 3600.0 (GPU wall-clock in training steps)
//!
//! [schedule]            # WSD by progress
//! peak = 1e-3
//!
//! [mode]
//! name = "none"         # a registered train mode; [mode.params] is handed to it
//! ```

use std::path::{Path, PathBuf};

use burn::tensor::FloatDType;
use ncm_model::Config;
use serde::{Deserialize, Serialize};

use crate::data::DataConfig;
use crate::error::{Error, IoContext, Result};
use crate::schedule::{Budget, Wsd};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub seed: u64,
    pub out_dir: PathBuf,
    /// The model config inline (a `configs/*.toml` file's keys, including `model = "tok"`).
    #[serde(default)]
    pub arch: Option<toml::Table>,
    /// Or the path of one.
    #[serde(default)]
    pub arch_file: Option<PathBuf>,
    #[serde(default)]
    pub data: DataConfig,
    #[serde(default)]
    pub optim: OptimConfig,
    #[serde(default)]
    pub schedule: Wsd,
    #[serde(default)]
    pub batch: BatchConfig,
    #[serde(default)]
    pub precision: PrecisionConfig,
    pub budget: Budget,
    #[serde(default)]
    pub mode: ModeConfig,
    /// Parameters of the kind itself (`hybrid`: `tokenizer_weights`).
    #[serde(default)]
    pub kind_params: toml::Table,
    #[serde(default)]
    pub log: LogConfig,
}

fn default_kind() -> String {
    "tok".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct OptimConfig {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Per-parameter-tensor gradient-norm clip (Burn's `GradientClippingConfig::Norm`).
    pub grad_clip: Option<f32>,
}

impl Default for OptimConfig {
    fn default() -> Self {
        Self { beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1, grad_clip: Some(1.0) }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BatchConfig {
    /// Sequences per forward pass.
    pub micro_batch: usize,
    /// Micro-batches per optimiser step (gradient accumulation).
    pub accum: usize,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self { micro_batch: 1, accum: 1 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PrecisionConfig {
    /// `bf16` or `f32`: the dtype of weights and activations.
    pub dtype: String,
    /// Recompute memory-bound activations in the backward pass.
    pub checkpointing: bool,
    /// With `dtype = "bf16"`: keep f32 parameters and optimiser state and compute in bf16
    /// ([`crate::precision`]). Ignored for f32.
    pub master_weights: bool,
}

impl Default for PrecisionConfig {
    fn default() -> Self {
        Self { dtype: "bf16".into(), checkpointing: true, master_weights: true }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ModeConfig {
    pub name: String,
    pub params: toml::Table,
}

impl Default for ModeConfig {
    fn default() -> Self {
        Self { name: "none".into(), params: toml::Table::new() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LogConfig {
    /// A `step` line every this many optimiser steps.
    pub log_every: u64,
    /// Held-out evaluation (and a `best` checkpoint on improvement) every this many steps; 0
    /// evaluates only at the end.
    pub eval_every: u64,
    /// Windows of each evaluated slice scored in training-time evaluation (all when 0).
    pub eval_windows: usize,
    /// Windows per evaluation forward pass. 1 by default: the loss is a bf16 number, so many
    /// small batches average out its rounding where a few large ones do not.
    pub eval_batch: usize,
    /// Slices evaluated; `best` follows the first.
    pub eval_slices: Vec<String>,
    /// `last` checkpoint every this many steps (and at every stop).
    pub ckpt_every: u64,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            log_every: 10,
            eval_every: 0,
            eval_windows: 16,
            eval_batch: 1,
            eval_slices: vec!["overall".into()],
            ckpt_every: 100,
        }
    }
}

impl RunConfig {
    pub fn parse(text: &str) -> Result<Self> {
        toml::from_str(text).map_err(|e| Error::Config(e.to_string()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).ctx(format!("reading {}", path.display()))?;
        Self::parse(&text)
    }

    /// The model config, from `arch` or `arch_file`.
    pub fn arch(&self) -> Result<Config> {
        let text = match (&self.arch, &self.arch_file) {
            (Some(table), None) => {
                toml::to_string(table).map_err(|e| Error::Config(e.to_string()))?
            }
            (None, Some(path)) => {
                std::fs::read_to_string(path).ctx(format!("reading {}", path.display()))?
            }
            _ => return Err(Error::Config("set exactly one of `arch` and `arch_file`".into())),
        };
        Config::parse(&text).map_err(|e| Error::Config(e.to_string()))
    }

    pub fn float_dtype(&self) -> Result<FloatDType> {
        match self.precision.dtype.as_str() {
            "bf16" => Ok(FloatDType::BF16),
            "f32" => Ok(FloatDType::F32),
            other => Err(Error::Config(format!("dtype `{other}` is not bf16 or f32"))),
        }
    }

    /// Whether the run keeps f32 master weights beside a bf16 compute copy.
    pub fn mixed_precision(&self) -> Result<bool> {
        Ok(self.precision.master_weights && self.float_dtype()? == FloatDType::BF16)
    }

    /// Training tokens per optimiser step.
    pub fn tokens_per_step(&self) -> u64 {
        (self.batch.micro_batch * self.batch.accum * self.data.seq) as u64
    }

    /// Sequences per optimiser step.
    pub fn sequences_per_step(&self) -> u64 {
        (self.batch.micro_batch * self.batch.accum) as u64
    }

    pub fn validate(&self) -> Result<()> {
        self.budget.validate()?;
        self.schedule.validate()?;
        self.float_dtype()?;
        if self.batch.micro_batch == 0 || self.batch.accum == 0 {
            return Err(Error::Config("batch.micro_batch and batch.accum must be positive".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_run_file() {
        let cfg = RunConfig::parse(
            r#"
            out_dir = "runs/x"
            seed = 3
            [arch]
            model = "tok"
            vocab_size = 256
            [budget]
            tokens = 1000
            [batch]
            micro_batch = 2
            accum = 4
            [data]
            seq = 64
            [mode]
            name = "noop"
            "#,
        )
        .unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.tokens_per_step(), 2 * 4 * 64);
        assert!(matches!(cfg.arch().unwrap(), Config::Tok(_)));
        assert_eq!(cfg.mode.name, "noop");
    }

    #[test]
    fn rejects_unknown_keys_and_a_missing_budget() {
        assert!(RunConfig::parse("out_dir = \"x\"\nbogus = 1\n[budget]\ntokens = 1").is_err());
        let cfg = RunConfig::parse("out_dir = \"x\"\n[budget]\n").unwrap();
        assert!(cfg.validate().is_err());
    }
}
