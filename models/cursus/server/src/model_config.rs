//! A served model's configuration: the retired designs' `Config`, or a looped decoder's.

use std::path::Path;

use cursus_model::Config;
use cursus_model::looped::{LoopConfig, Schedule};

use crate::cli::ArchArg;

/// `configs/loop-tiny.toml`: what `--random-weights` builds with no `--config` or `--arch`.
const LOOP_TINY: &str = include_str!("../../configs/loop-tiny.toml");

/// The configuration of a model to serve.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // A few per launch.
pub enum ModelConfig {
    Legacy(Config),
    Looped {
        config: LoopConfig,
        /// The fixed depth every token runs at.
        schedule: Schedule,
    },
}

impl ModelConfig {
    /// A looped configuration at its full depth.
    pub fn looped(config: LoopConfig) -> Self {
        let schedule = config.full_schedule();
        Self::Looped { config, schedule }
    }

    /// Reads a config TOML: `model = "looped"` names a looped decoder, anything else is left to
    /// [`Config::load`].
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        match parse_looped(&text) {
            Some(config) => {
                config.map(Self::looped).map_err(|e| format!("{}: {e}", path.display()))
            }
            None => Config::load(path).map(Self::Legacy).map_err(|e| e.to_string()),
        }
    }

    pub fn loop_tiny() -> Self {
        let config = parse_looped(LOOP_TINY).expect("loop-tiny names a looped model");
        Self::looped(config.expect("loop-tiny is valid"))
    }

    pub fn arch(&self) -> ArchArg {
        match self {
            Self::Legacy(Config::Tok(_)) => ArchArg::Tok,
            Self::Legacy(Config::Ncm(_)) => ArchArg::Ncm,
            Self::Looped { .. } => ArchArg::Looped,
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Legacy(config) => config.vocab_size(),
            Self::Looped { config, .. } => config.vocab,
        }
    }
}

/// The looped configuration in `text`, or `None` when it does not say `model = "looped"`.
fn parse_looped(text: &str) -> Option<Result<LoopConfig, String>> {
    let mut table: toml::Table = text.parse().ok()?;
    if table.remove("model")?.as_str() != Some("looped") {
        return None;
    }
    let config = table.try_into::<LoopConfig>().map_err(|e| e.to_string());
    Some(config.and_then(|config| {
        config.weights().map_err(|e| e.to_string())?;
        Ok(config)
    }))
}
