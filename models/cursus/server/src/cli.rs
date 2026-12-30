//! Command line: the llama-server flags Imperium passes, plus `--arch`, `--random-weights` and
//! a few Cursus options.
//!
//! Imperium starts `llama-server` as
//! `--model <path> --host 127.0.0.1 --ctx-size <n> --parallel <slots> --n-gpu-layers <n>
//! --cache-type-k <t> --cache-type-v <t> --jinja [--mmproj <path>] <extra args> --port <port>`.
//! `cursus-server` takes all of those. Flags that only make sense for llama.cpp (cache types, thread
//! counts, `--jinja`) are accepted and ignored, with a note on stderr when they ask for
//! something this runtime does not do.

use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use cursus_guard::start::GpuArgs;
use cursus_model::quant::QuantSpec;

use crate::registry::ModelSpec;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ArchArg {
    /// The token baseline of the retired Next Concept Model design.
    #[value(name = "legacy-tok", alias = "tok")]
    Tok,
    /// The retired Next Concept Model.
    #[value(name = "legacy-ncm", alias = "ncm")]
    Ncm,
    /// The looped decoder.
    #[value(name = "looped")]
    Looped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum DeviceArg {
    Cpu,
    /// Needs a build with `--features cuda`.
    Cuda,
}

/// Weight-only quantisation of the linear layers (see `cursus_model::quant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum QuantArg {
    /// Dense weights at the run dtype.
    None,
    /// 8-bit codes, one scale per output channel (W8A16).
    Q8,
    /// 4-bit codes, one scale per `--quant-group` inputs (W4A16).
    Q4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum DtypeArg {
    Bf16,
    #[value(alias = "fp32")]
    F32,
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "cursus-server",
    version,
    about = "The Cursus runtime: an OpenAI-compatible server, started like llama-server.",
    after_help = "Weights: a safetensors file written by cursus_model::weights (the config is in its header)."
)]
pub struct Cli {
    /// Weight file (safetensors, as `cursus_model::weights::save_weights` writes).
    #[arg(short = 'm', long, value_name = "PATH")]
    pub model: Option<PathBuf>,
    /// Hugging Face tokenizer.json. Defaults to `tokenizer.json` next to the model; with
    /// `--random-weights` a built-in byte-level tokenizer is used when none is given.
    #[arg(long, value_name = "PATH")]
    pub tokenizer: Option<PathBuf>,
    /// Model config TOML. Defaults to the one in the weight file's header, then `config.toml`
    /// beside it, then the 250M config of a legacy `--arch` (`loop-tiny` for random looped
    /// weights).
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,
    /// Architecture; read from the config when there is one, else looped.
    #[arg(long, value_enum)]
    pub arch: Option<ArchArg>,
    /// Looped models: middle passes every token runs. Defaults to all of them, the only depth
    /// untied weights allow.
    #[arg(long, value_name = "N")]
    pub depth: Option<usize>,
    /// Looped models: the middle pass the output block reads, at most `--depth` (its default).
    #[arg(long, value_name = "N")]
    pub readout: Option<usize>,
    /// Serve randomly initialised weights (for tests and speed runs); `--model` is not needed.
    #[arg(long)]
    pub random_weights: bool,
    /// Seed for `--random-weights`.
    #[arg(long, default_value_t = 0)]
    pub weights_seed: u64,

    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// Port to listen on; 0 picks a free one.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// Context tokens in total, allocated at launch (the key/value cache is sized for it).
    /// With `--parallel N`, each request gets `ctx-size / N`.
    #[arg(short = 'c', long, default_value_t = 4096)]
    pub ctx_size: usize,
    /// Slots: up to this many requests decode together (continuous batching), each with
    /// `ctx-size / N` context tokens and caches of its own, as in llama-server. 1 serves
    /// requests one at a time.
    #[arg(long, default_value_t = 1)]
    pub parallel: usize,
    /// Serves one more model beside `--model`: `ALIAS=SOURCE[,slots=N][,ctx=N][,config=PATH]`, where
    /// SOURCE is a weight file or `random:loop-tiny` / `random:tok` / `random:ncm`. Repeat for several. A request picks a model
    /// by its `model` field (the main model's `--alias` or file name, or an added alias).
    #[arg(long = "add-model", value_name = "SPEC")]
    pub add_models: Vec<ModelSpec>,
    /// Device memory in MiB that all models together (weights plus caches) may reserve; a model
    /// that does not fit is refused at launch. On CUDA never more than what is free at launch
    /// less `--vram-reserve`; otherwise unlimited by default.
    #[arg(long = "vram-budget", value_name = "MIB")]
    pub vram_budget_mib: Option<usize>,
    #[command(flatten)]
    pub gpu: GpuArgs,
    /// `cuda` when built with it and `--n-gpu-layers` is not 0, else `cpu`.
    #[arg(long, value_enum)]
    pub device: Option<DeviceArg>,
    /// `bf16` on CUDA, `f32` on CPU.
    #[arg(long, value_enum)]
    pub dtype: Option<DtypeArg>,
    /// Model name in responses; defaults to the weight file's name.
    #[arg(short = 'a', long)]
    pub alias: Option<String>,
    /// Default temperature (0 is greedy); a request may override it.
    #[arg(long, default_value_t = 0.8)]
    pub temp: f32,
    #[arg(long, default_value_t = 40)]
    pub top_k: usize,
    #[arg(long, default_value_t = 0.95)]
    pub top_p: f32,
    /// Prompt tokens fed to the model per step (default 8192 for the v2 design, 512 for the
    /// fallback).
    #[arg(long)]
    pub prefill_chunk: Option<usize>,
    /// Decode greedy, unconstrained NCM requests by self-speculation (draft and verify passes)
    /// when the model has a draft head; CUDA only. Off by default: in bf16 the parallel verify
    /// pass may resolve a near tie differently from step-by-step greedy decoding.
    #[arg(long)]
    pub speculate: bool,
    /// Prefill every prompt from scratch instead of reusing the previous request's cache when
    /// the prompt extends the previous prompt.
    #[arg(long)]
    pub no_prefix_reuse: bool,
    /// Skip the warm-up requests at launch (the first request then compiles the kernels and
    /// captures the decode graphs).
    #[arg(long)]
    pub no_warmup: bool,
    /// Directory of the on-disk CUDA kernel cache (default: the user cache directory's
    /// `cursus/kernels`): a restarted server skips compiling the kernels a previous run compiled.
    #[arg(long, value_name = "DIR")]
    pub kernel_cache_dir: Option<PathBuf>,
    /// Compile every kernel anew instead of keeping them on disk.
    #[arg(long)]
    pub no_kernel_cache: bool,
    /// Quantise the linear layers' weights at load. A quantised weight file loads as it is.
    #[arg(long, value_enum, default_value = "none")]
    pub quant: QuantArg,
    /// Inputs per scale for `--quant q4` (a multiple of 32).
    #[arg(long, default_value_t = 64)]
    pub quant_group: usize,
    /// Keep the tied output head dense when quantising.
    #[arg(long)]
    pub dense_head: bool,

    /// Label visible colours and shapes from image pixels. Off by default.
    #[arg(long)]
    pub vision_components: bool,
    /// Loopback HTTP /v1/chat/completions endpoint of an image-capable local model.
    /// Requires --vision-expert-model and cannot be combined with --vision-components.
    #[arg(long, value_name = "URL")]
    pub vision_expert_url: Option<String>,
    /// Model to request from --vision-expert-url.
    #[arg(long, value_name = "MODEL")]
    pub vision_expert_model: Option<String>,

    // llama-server flags: accepted so Imperium's launch line works unchanged.
    /// Layers on the GPU; 0 means CPU. Anything else uses the GPU when the build has one.
    #[arg(long = "n-gpu-layers", alias = "gpu-layers", value_name = "N")]
    pub n_gpu_layers: Option<String>,
    /// Key/value cache dtype; this runtime keeps the model's dtype (quantised caches are TODO).
    #[arg(long = "cache-type-k", value_name = "TYPE")]
    pub cache_type_k: Option<String>,
    #[arg(long = "cache-type-v", value_name = "TYPE")]
    pub cache_type_v: Option<String>,
    /// Ignored: the chat format is fixed.
    #[arg(long)]
    pub jinja: bool,
    /// Ignored: native multimodal projectors are unsupported.
    #[arg(long, value_name = "PATH")]
    pub mmproj: Option<PathBuf>,
    #[arg(short = 't', long)]
    pub threads: Option<usize>,
    #[arg(long = "threads-batch")]
    pub threads_batch: Option<usize>,
    #[arg(short = 'b', long = "batch-size")]
    pub batch_size: Option<usize>,
    #[arg(long = "ubatch-size")]
    pub ubatch_size: Option<usize>,
    #[arg(long = "flash-attn", num_args = 0..=1, default_missing_value = "on")]
    pub flash_attn: Option<String>,
    #[arg(long = "no-mmap")]
    pub no_mmap: bool,
    #[arg(long)]
    pub mlock: bool,
    #[arg(long = "no-webui")]
    pub no_webui: bool,
    #[arg(long = "cont-batching")]
    pub cont_batching: bool,
    #[arg(long = "no-context-shift")]
    pub no_context_shift: bool,
    #[arg(long)]
    pub metrics: bool,
}

/// Vocabulary placement selected independently of the legacy server options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ServingPlacement {
    /// Existing unsplit serving.
    #[default]
    Ordinary,
    /// An explicit CPU vocabulary suffix. Production currently refuses this placement.
    SplitVocabulary { cpu_suffix: NonZeroUsize },
}

/// Process arguments for selecting a serving placement.
#[derive(Parser, Debug)]
#[command(
    name = "cursus-server",
    version,
    about = "The Cursus runtime: an OpenAI-compatible server, started like llama-server.",
    after_help = "Weights: a safetensors file written by cursus_model::weights (the config is in its header)."
)]
pub struct ServingArgs {
    #[command(flatten)]
    pub cli: Cli,
    /// Request a CPU vocabulary suffix. Split serving is unavailable.
    #[arg(long, value_name = "ROWS")]
    pub cpu_vocab_suffix: Option<NonZeroUsize>,
}

impl ServingArgs {
    /// The explicit placement corresponding to the parsed argument.
    pub fn placement(&self) -> ServingPlacement {
        self.cpu_vocab_suffix.map_or(ServingPlacement::Ordinary, |cpu_suffix| {
            ServingPlacement::SplitVocabulary { cpu_suffix }
        })
    }
}

/// llama.cpp's single-dash long flags, which clap cannot express as short options.
pub fn normalize_args<I: IntoIterator<Item = String>>(args: I) -> Vec<String> {
    args.into_iter()
        .map(|arg| match arg.as_str() {
            "-ngl" => "--n-gpu-layers".into(),
            "-ctk" => "--cache-type-k".into(),
            "-ctv" => "--cache-type-v".into(),
            "-np" => "--parallel".into(),
            "-fa" => "--flash-attn".into(),
            "-ub" => "--ubatch-size".into(),
            "-tb" => "--threads-batch".into(),
            "-cb" => "--cont-batching".into(),
            _ => arg,
        })
        .collect()
}

impl Cli {
    /// The quantisation `--quant`, `--quant-group` and `--dense-head` ask for.
    pub fn quant_spec(&self) -> Result<Option<QuantSpec>, String> {
        let mode = match self.quant {
            QuantArg::None => "none",
            QuantArg::Q8 => "q8",
            QuantArg::Q4 => "q4",
        };
        QuantSpec::parse(mode, self.quant_group, !self.dense_head)
    }

    pub fn parse_normalized() -> Self {
        Self::parse_from(normalize_args(std::env::args()))
    }

    /// Notes on flags that ask for something this runtime does not do.
    pub fn warnings(&self) -> Vec<String> {
        let mut notes = Vec::new();
        for (name, value) in
            [("--cache-type-k", &self.cache_type_k), ("--cache-type-v", &self.cache_type_v)]
        {
            if let Some(kind) = value.as_deref()
                && !matches!(kind, "f16" | "bf16" | "f32")
            {
                notes.push(format!(
                    "{name} {kind}: quantised caches are not implemented; the cache keeps the model dtype"
                ));
            }
        }
        if self.mmproj.is_some() {
            notes.push("--mmproj ignored: native multimodal projectors are unsupported".into());
        }
        notes
    }
}

#[cfg(test)]
mod tests {
    use clap::ValueEnum;

    use super::ArchArg;

    #[test]
    fn arch_values_and_their_pre_rename_aliases_parse() {
        for (text, arch) in [
            ("legacy-tok", ArchArg::Tok),
            ("tok", ArchArg::Tok),
            ("legacy-ncm", ArchArg::Ncm),
            ("ncm", ArchArg::Ncm),
        ] {
            assert_eq!(ArchArg::from_str(text, false), Ok(arch), "{text}");
        }
    }
}
