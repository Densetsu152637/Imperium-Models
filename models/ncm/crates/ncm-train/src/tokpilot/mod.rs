//! The tokenizer pilot (local test plan step 7): trains the block VQ-VAE at stage 3a's shape on
//! 32-token blocks cut from the stage 2 shards the way the hybrid sees them (from each training
//! sequence's start), reports reconstruction quality on the held-out slices, and freezes the
//! result with [`save_weights`].
//!
//! The pilot has its own loop (`train`) rather than a [`crate::TrainMode`]: the codebooks learn
//! by EMA after each optimiser step, a state no per-batch hook carries. It reuses the corpus, the
//! held-out slices, the WSD schedule and budget, and the JSONL metrics of the main driver.
//!
//! - [`PilotConfig`]: the run file (`ncm-train tokenizer-pilot --config pilot.toml`).
//! - [`PilotModel`]: what is trained and exported, the tokenizer plus the shared token embedding
//!   its decoder head projects onto (`emb.weight` and `tokenizer.*` in the weight file, so the
//!   hybrid-joint kind can load it with [`load_pilot`] and take both).
//! - [`train::run`]: train, evaluate and export; [`eval::evaluate_slice`]: the step 7 metrics.
//!
//! Outputs under `out_dir`: `tokenizer.safetensors` (the frozen export; the `ncm_config` header
//! carries the architecture), `report.json` (the metrics below, per slice), `metrics.jsonl`
//! (the training trail), `config.json` (the run file as parsed).

pub mod diag;
pub mod eval;
pub mod train;

use std::path::{Path, PathBuf};

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig};
use burn::tensor::{Device, FloatDType, Int, Tensor};
use ncm_model::Config;
use ncm_model::config::NcmConfig;
use ncm_model::hybrid::BlockTokenizer;
use ncm_model::layers::init_normal;
use ncm_model::weights::{load_weights, save_weights};
use serde::{Deserialize, Serialize};

use crate::data::DataConfig;
use crate::error::{Error, IoContext, Result};
use crate::schedule::{Budget, Wsd};

pub use eval::{CodebookUse, SliceReport, evaluate_slice};
pub use train::{PilotSummary, run, run_keeping};

/// The file the frozen tokenizer is exported to, under `out_dir`.
pub const EXPORT_FILE: &str = "tokenizer.safetensors";
/// The report file, under `out_dir`.
pub const REPORT_FILE: &str = "report.json";

/// AdamW for the encoder embedding, positions, φ convolutions, decoder and shared embedding
/// (the codebooks take no gradient; they move by EMA).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PilotOptim {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Per-parameter-tensor gradient-norm clip.
    pub grad_clip: Option<f32>,
}

impl Default for PilotOptim {
    fn default() -> Self {
        Self { beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.0, grad_clip: Some(1.0) }
    }
}

/// How much each optimiser step reads.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PilotBatch {
    /// Training sequences per step; each is `data.seq` tokens, cut into `seq / block` blocks.
    pub sequences: usize,
}

impl Default for PilotBatch {
    fn default() -> Self {
        Self { sequences: 16 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PilotLog {
    /// A `step` line every this many steps.
    pub log_every: u64,
    /// A training-time `eval` line (the first window of `eval_slices` per slice, up to
    /// `eval_windows`) every this many steps; 0: none.
    pub eval_every: u64,
    pub eval_windows: usize,
    /// The slices reported (training-time and final). The final report scores all their windows.
    pub eval_slices: Vec<String>,
    /// Write `out_dir/tokenizer-<N>M.safetensors` each time this many training tokens have been
    /// consumed (0: only the final export), so the diagnostic can track progress.
    pub export_every: u64,
}

/// An EMA decay annealed linearly over training progress, from `decay_start` to `decay_end`
/// (either one alone holds the other at the arch's `ema_decay`). None of them: the arch's
/// constant decay, so existing run files are unchanged.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PilotEma {
    pub decay_start: Option<f64>,
    pub decay_end: Option<f64>,
}

impl PilotEma {
    /// The decay at `progress` (clamped to [0, 1]) given the arch's constant decay.
    pub fn at(&self, progress: f64, arch: f64) -> f64 {
        let (a, b) = (self.decay_start.unwrap_or(arch), self.decay_end.unwrap_or(arch));
        a + (b - a) * progress.clamp(0.0, 1.0)
    }
}

/// Dead-codebook-entry revival (`Ema::revive`), against the collapse EMA codebooks show early.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PilotRevive {
    /// Check every this many steps; 0 turns revival off.
    pub every: u64,
    /// An entry whose smoothed count is below this is dead.
    pub below: f64,
}

impl Default for PilotRevive {
    fn default() -> Self {
        Self { every: 5, below: 0.05 }
    }
}

impl Default for PilotLog {
    fn default() -> Self {
        Self {
            log_every: 20,
            eval_every: 0,
            eval_windows: 32,
            eval_slices: vec!["overall".into(), "code".into(), "json".into()],
            export_every: 0,
        }
    }
}

/// The pilot's run file.
///
/// ```toml
/// out_dir = "runs/tokpilot"
/// seed = 1
/// dtype = "f32"                 # f32 or bf16 (bf16 also rounds the EMA statistics)
/// arch_file = "configs/ncm-250m-hybrid.toml"   # [hybrid] gives stage 3a's shape
///
/// [data]
/// dir = "data/tokens"
/// seq = 512                     # a multiple of the block (32)
/// [data.heldout]                # optional: larger slices make codebook use readable
///
/// [batch]
/// sequences = 16
/// [budget]
/// tokens = 200_000_000
/// [schedule]
/// peak = 1e-3
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PilotConfig {
    #[serde(default)]
    pub seed: u64,
    pub out_dir: PathBuf,
    /// The model config inline (a `configs/*.toml` file's keys with `model = "ncm"` and a
    /// `[hybrid]` table); only the tokenizer's part is used.
    #[serde(default)]
    pub arch: Option<toml::Table>,
    /// Or the path of one.
    #[serde(default)]
    pub arch_file: Option<PathBuf>,
    #[serde(default = "default_dtype")]
    pub dtype: String,
    #[serde(default = "default_data")]
    pub data: DataConfig,
    #[serde(default)]
    pub optim: PilotOptim,
    #[serde(default = "default_schedule")]
    pub schedule: Wsd,
    #[serde(default)]
    pub batch: PilotBatch,
    pub budget: Budget,
    #[serde(default)]
    pub log: PilotLog,
    #[serde(default)]
    pub revive: PilotRevive,
    #[serde(default)]
    pub ema: PilotEma,
    /// Share of blocks per batch whose decoder input is the exact, unquantised latent (no
    /// straight-through), so the decoder learns the token map directly. 0: none.
    #[serde(default)]
    pub exact_share: f64,
}

fn default_dtype() -> String {
    "f32".into()
}

fn default_data() -> DataConfig {
    DataConfig { seq: 512, ..DataConfig::default() }
}

fn default_schedule() -> Wsd {
    Wsd { peak: 1e-3, ..Wsd::default() }
}

impl PilotConfig {
    pub fn parse(text: &str) -> Result<Self> {
        toml::from_str(text).map_err(|e| Error::Config(e.to_string()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).ctx(format!("reading {}", path.display()))?;
        Self::parse(&text)
    }

    /// The hybrid model config the tokenizer is shaped by.
    pub fn arch(&self) -> Result<NcmConfig> {
        let text = match (&self.arch, &self.arch_file) {
            (Some(table), None) => {
                toml::to_string(table).map_err(|e| Error::Config(e.to_string()))?
            }
            (None, Some(path)) => {
                std::fs::read_to_string(path).ctx(format!("reading {}", path.display()))?
            }
            _ => return Err(Error::Config("set exactly one of `arch` and `arch_file`".into())),
        };
        match Config::parse(&text).map_err(|e| Error::Config(e.to_string()))? {
            Config::Ncm(c) if c.hybrid.is_some() => Ok(c),
            _ => {
                Err(Error::Config("the pilot needs a `model = \"ncm\"` arch with [hybrid]".into()))
            }
        }
    }

    pub fn float_dtype(&self) -> Result<FloatDType> {
        match self.dtype.as_str() {
            "bf16" => Ok(FloatDType::BF16),
            "f32" => Ok(FloatDType::F32),
            other => Err(Error::Config(format!("dtype `{other}` is not bf16 or f32"))),
        }
    }

    /// Training tokens per optimiser step.
    pub fn tokens_per_step(&self) -> u64 {
        (self.batch.sequences * self.data.seq) as u64
    }

    pub fn validate(&self) -> Result<()> {
        self.budget.validate()?;
        self.schedule.validate()?;
        self.float_dtype()?;
        if !(0.0..=1.0).contains(&self.exact_share) {
            return Err(Error::Config("exact_share must be within 0..=1".into()));
        }
        for d in [self.ema.decay_start, self.ema.decay_end].into_iter().flatten() {
            if !(0.0..1.0).contains(&d) {
                return Err(Error::Config(format!("ema decay {d} must be in [0, 1)")));
            }
        }
        let arch = self.arch()?;
        let block = arch.hybrid.as_ref().map_or(0, |h| h.block);
        if self.batch.sequences == 0 {
            return Err(Error::Config("batch.sequences must be positive".into()));
        }
        if block == 0 || self.data.seq == 0 || !self.data.seq.is_multiple_of(block) {
            return Err(Error::Config(format!(
                "data.seq ({}) must be a positive multiple of the block ({block})",
                self.data.seq
            )));
        }
        Ok(())
    }
}

/// The tokenizer and the shared token embedding its decoder head projects onto: what the pilot
/// trains and exports. `emb.weight` and `tokenizer.*` are the tensor names, matching
/// `HybridLm`'s `emb` and `tokenizer`.
#[derive(Module, Debug)]
pub struct PilotModel {
    emb: Embedding,
    tokenizer: BlockTokenizer,
}

impl PilotModel {
    /// A fresh pilot at `cfg`'s shape (`cfg.hybrid` must be set).
    pub fn new(cfg: &NcmConfig, device: &Device) -> Self {
        let h = cfg.hybrid.as_ref().expect("a hybrid config has a [hybrid] table");
        Self {
            emb: EmbeddingConfig::new(cfg.vocab_size, cfg.local_dim)
                .with_initializer(init_normal())
                .init(device),
            tokenizer: BlockTokenizer::new(h, cfg.vocab_size, cfg.local_dim, cfg.norm_eps, device),
        }
    }

    pub fn tokenizer(&self) -> &BlockTokenizer {
        &self.tokenizer
    }

    /// The shared token embedding `[V, d]`.
    pub fn embedding(&self) -> Tensor<2> {
        self.emb.weight.val()
    }

    /// The tokenizer with `f` applied (the EMA codebook swap).
    pub fn map_tokenizer(self, f: impl FnOnce(BlockTokenizer) -> BlockTokenizer) -> Self {
        Self { emb: self.emb, tokenizer: f(self.tokenizer) }
    }

    /// The tokenizer's codes of blocks `[B, L]`, then the decoder's argmax tokens `[B, L]`
    /// from them: what the frozen tokenizer reconstructs.
    pub fn reconstruct_tokens(&self, blocks: Tensor<2, Int>) -> (Tensor<2, Int>, Tensor<2, Int>) {
        let codes = self.tokenizer.encode(blocks);
        let zhat = self.tokenizer.reconstruct(codes.clone());
        let tokens = self.tokenizer.draft(zhat, self.embedding());
        (codes, tokens)
    }
}

/// Freezes `model` to `path` (a safetensors file with `cfg` in the header).
pub fn export(model: &PilotModel, cfg: &NcmConfig, path: &Path) -> Result<()> {
    save_weights(model, &Config::Ncm(cfg.clone()), path)
        .map_err(|e| Error::Checkpoint(e.to_string()))
}

/// Loads an export into a fresh pilot of the shape its header names, cast to `dtype`. This is
/// the entry the hybrid-joint kind uses for the frozen tokenizer (`tokenizer()` and
/// `embedding()`).
pub fn load_pilot(
    path: &Path,
    device: &Device,
    dtype: FloatDType,
) -> Result<(PilotModel, NcmConfig)> {
    let cfg = ncm_model::weights::read_config(path)
        .map_err(|e| Error::Checkpoint(e.to_string()))?
        .and_then(|c| match c {
            Config::Ncm(c) if c.hybrid.is_some() => Some(c),
            _ => None,
        })
        .ok_or_else(|| Error::Checkpoint(format!("{} carries no hybrid config", path.display())))?;
    let model = load_weights(PilotModel::new(&cfg, device), path, dtype)
        .map_err(|e| Error::Checkpoint(e.to_string()))?;
    Ok((model, cfg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ema_decay_anneals_linearly_and_defaults_to_the_arch() {
        let none = PilotEma::default();
        assert_eq!(none.at(0.3, 0.99), 0.99);
        let e = PilotEma { decay_start: Some(0.95), decay_end: Some(0.99) };
        assert!((e.at(0.0, 0.5) - 0.95).abs() < 1e-12 && (e.at(1.0, 0.5) - 0.99).abs() < 1e-12);
        assert!((e.at(0.5, 0.5) - 0.97).abs() < 1e-12);
        assert!((e.at(2.0, 0.5) - 0.99).abs() < 1e-12);
    }

    #[test]
    fn parses_and_validates_a_pilot_file() {
        let text = r#"
            out_dir = "x"
            arch_file = "a.toml"
            [budget]
            tokens = 1000
        "#;
        let cfg = PilotConfig::parse(text).unwrap();
        assert_eq!(cfg.data.seq, 512);
        assert_eq!(cfg.tokens_per_step(), 16 * 512);
        assert!(cfg.validate().is_err(), "the arch file does not exist");
        assert!(PilotConfig::parse("out_dir = \"x\"\nbogus = 1\n[budget]\ntokens = 1").is_err());
    }
}
