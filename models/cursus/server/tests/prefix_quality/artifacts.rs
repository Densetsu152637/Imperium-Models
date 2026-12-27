use std::env;
use std::fs::File;
use std::io::Read;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::tensor::FloatDType;
use cursus_model::{Config, quant, weights};
use cursus_server::engine::{DeviceChoice, Engine, EngineOptions, make_device};
use cursus_server::vocab::Vocab;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

pub(super) const CONTEXT: usize = 16_384;

const MANIFEST_ENV: &str = "CURSUS_PREFIX_MANIFEST";
const WEIGHTS_ENV: &str = "CURSUS_PREFIX_WEIGHTS";
const TOKENIZER_ENV: &str = "CURSUS_PREFIX_TOKENIZER";
const CONFIG_ENV: &str = "CURSUS_PREFIX_CONFIG";

pub(super) const ARTIFACT_ENV: [&str; 4] = [MANIFEST_ENV, WEIGHTS_ENV, TOKENIZER_ENV, CONFIG_ENV];

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    pub revision: String,
    pub training_step: NonZeroU64,
    pub weights_sha256: String,
    pub tokenizer_sha256: String,
    pub config_sha256: String,
}

pub(super) struct Artifacts {
    pub manifest: Manifest,
    weights: PathBuf,
    tokenizer: PathBuf,
    config: PathBuf,
}

fn input_path(name: &str) -> Result<PathBuf, String> {
    cursus_guard::env::renamed(name, |n| env::var_os(n).filter(|path| !path.is_empty()))
        .map(PathBuf::from)
        .ok_or_else(|| format!("missing {name}"))
}

fn open_artifact(path: &Path, label: &str) -> Result<File, String> {
    // Refuse explicit UNC paths before opening an operator-provided path.
    #[cfg(windows)]
    if path.as_os_str().to_string_lossy().starts_with(['\\', '/']) {
        return Err(format!("{label} must use a local drive or relative path"));
    }
    let file = File::open(path).map_err(|_| format!("cannot open {label}"))?;
    if !file.metadata().is_ok_and(|meta| meta.is_file()) {
        return Err(format!("{label} must be a regular local file"));
    }
    Ok(file)
}

fn verify(path: &Path, label: &str, expected: &str) -> Result<(), String> {
    let mut file = open_artifact(path, label)?;
    let mut digest = Sha256::new();
    let mut buffer = [0; 16_384];
    loop {
        let count = file.read(&mut buffer).map_err(|_| format!("cannot read {label}"))?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    if format!("{:x}", digest.finalize()) != expected {
        return Err(format!("{label} SHA-256 does not match the trained artifact manifest"));
    }
    Ok(())
}

fn parse_manifest(bytes: &[u8]) -> Result<Manifest, String> {
    if bytes.len() > 4096 {
        return Err("manifest exceeds 4096 bytes".into());
    }
    let manifest: Manifest = serde_json::from_slice(bytes)
        .map_err(|_| "manifest needs a revision, positive training step and SHA-256 pins")?;
    let is_hex = |value: &str, len| {
        value.len() == len && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    };
    if !is_hex(&manifest.revision, 40)
        || !is_hex(&manifest.weights_sha256, 64)
        || !is_hex(&manifest.tokenizer_sha256, 64)
        || !is_hex(&manifest.config_sha256, 64)
    {
        return Err("manifest needs a 40-digit Git revision and lowercase SHA-256 pins".into());
    }
    Ok(manifest)
}

impl Artifacts {
    pub(super) fn from_env() -> Result<Self, String> {
        let path = input_path(MANIFEST_ENV)?;
        let file = open_artifact(&path, "manifest")?;
        let mut bytes = Vec::new();
        file.take(4097).read_to_end(&mut bytes).map_err(|_| "cannot read manifest")?;
        let manifest = parse_manifest(&bytes)?;

        Ok(Self {
            manifest,
            weights: input_path(WEIGHTS_ENV)?,
            tokenizer: input_path(TOKENIZER_ENV)?,
            config: input_path(CONFIG_ENV)?,
        })
    }

    pub(super) fn verify(&self) -> Result<(), String> {
        verify(&self.weights, "weights", &self.manifest.weights_sha256)?;
        verify(&self.tokenizer, "tokenizer", &self.manifest.tokenizer_sha256)?;
        verify(&self.config, "config", &self.manifest.config_sha256)
    }

    pub(super) fn load_inputs(&self) -> Result<(Config, Arc<Vocab>), String> {
        self.verify()?;
        let config = Config::load(&self.config).map_err(|_| "cannot load explicit model config")?;
        if !matches!(&config, Config::Ncm(ncm) if ncm.hybrid.is_none() && ncm.k > 1) {
            return Err("quality comparison requires the ordinary concept-based NCM".into());
        }
        let metadata =
            weights::read_metadata(&self.weights).map_err(|_| "invalid weights header")?;
        let embedded = metadata.get(weights::CONFIG_KEY).and_then(|text| Config::parse(text).ok());
        let quant = quant::read_spec(&self.weights).map_err(|_| "invalid quantization metadata")?;
        if metadata.get(weights::FORMAT_KEY).map(String::as_str) != Some(weights::FORMAT)
            || embedded.as_ref() != Some(&config)
            || quant.is_some()
        {
            return Err("weights must be dense NCM safetensors with a matching config".into());
        }
        let tokenizer = Tokenizer::from_file(&self.tokenizer)
            .map_err(|_| "cannot load explicit model tokenizer")?;
        if tokenizer.get_truncation().is_some() || tokenizer.get_padding().is_some() {
            return Err("the tokenizer must disable automatic truncation and padding".into());
        }
        let vocab = Vocab::new(tokenizer, config.vocab_size())
            .map_err(|_| "incompatible model tokenizer")?;
        Ok((config, Arc::new(vocab)))
    }

    pub(super) fn engine(&self, config: Config, vocab: Arc<Vocab>) -> Result<Engine, String> {
        let options = EngineOptions {
            config,
            ctx: CONTEXT,
            device: make_device(DeviceChoice::Cpu, FloatDType::F32)
                .map_err(|_| "cannot initialize CPU backend")?,
            device_name: "cpu".into(),
            dtype: FloatDType::F32,
            weights: Some(self.weights.clone()),
            seed: 0,
            prefill_chunk: 512,
            speculate: false,
            prefix_reuse: false,
            warmup: false,
            slots: 1,
            quant: None,
        };
        Engine::new(options, vocab).map_err(|_| "cannot load trained CPU engine".into())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::parse_manifest;

    #[test]
    fn manifest_requires_pinned_artifacts_and_positive_training_step() {
        let mut manifest = json!({
            "revision": "a".repeat(40),
            "training_step": 20,
            "weights_sha256": "b".repeat(64),
            "tokenizer_sha256": "c".repeat(64),
            "config_sha256": "d".repeat(64)
        });
        assert!(parse_manifest(manifest.to_string().as_bytes()).is_ok());
        manifest["training_step"] = json!(0);
        assert!(parse_manifest(manifest.to_string().as_bytes()).is_err());
        manifest["training_step"] = json!(20);
        manifest["tokenizer_sha256"] = json!("unverified");
        assert!(parse_manifest(manifest.to_string().as_bytes()).is_err());
    }
}
