//! `ncm-train`: trains a model kind from a run file.
//!
//! ```text
//! ncm-train run --config run.toml [--resume] [--mode NAME] [--stop-after-tokens N]
//! ncm-train kinds
//! ncm-train tokenizer-pilot --config pilot.toml [--seed N] [--out-dir DIR]
//! ncm-train slices --config run.toml
//! ncm-train distill-cache --config run.toml --teacher tok.safetensors --sequences N [--out F]
//! ncm-train rollouts --config run.toml --base CKPT --sequences N [--first N] [--out F]
//! ncm-train self-draft --config run.toml --checkpoint CKPT [--slices S...] [--out-dir DIR]
//! ncm-train spread report.json... [--markdown]
//! ```

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use ncm_train::data::{Corpus, HeldOut};
use ncm_train::registry::{KINDS, run};
use ncm_train::schedule::SystemClock;
use ncm_train::{RunConfig, RunOptions};

#[derive(Parser)]
#[command(name = "ncm-train", about = "Train an NCM model kind from a run file.")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Train to the run file's budget.
    Run {
        #[arg(long)]
        config: PathBuf,
        /// Continue from `out_dir/last`.
        #[arg(long)]
        resume: bool,
        /// Train mode, overriding the run file's `[mode] name`.
        #[arg(long)]
        mode: Option<String>,
        /// Seed, overriding the run file's.
        #[arg(long)]
        seed: Option<u64>,
        /// Output directory, overriding the run file's.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Stop and checkpoint after this many training tokens, before the budget is spent.
        #[arg(long)]
        stop_after_tokens: Option<u64>,
    },
    /// Step 7: train the block VQ-VAE, report reconstruction and codebook use per held-out
    /// slice, and freeze it to `out_dir/tokenizer.safetensors`.
    TokenizerPilot {
        #[arg(long)]
        config: PathBuf,
        /// Seed, overriding the pilot file's.
        #[arg(long)]
        seed: Option<u64>,
        /// Output directory, overriding the pilot file's.
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Per-level diagnostic of a pilot export: the decoder's token accuracy from the unquantised
    /// latents and after each quantiser level, with the residual each leaves.
    TokenizerDiag {
        /// The pilot's run file (for the data and the held-out slices).
        #[arg(long)]
        config: PathBuf,
        /// The export (`tokenizer.safetensors` or an intermediate `tokenizer-<N>M.safetensors`).
        #[arg(long)]
        export: PathBuf,
        /// Held-out slices to score.
        #[arg(long, value_delimiter = ',', default_value = "overall,code,json")]
        slices: Vec<String>,
        /// Windows of each slice.
        #[arg(long, default_value_t = 32)]
        windows: usize,
    },
    /// List the kinds and their modes.
    Kinds,
    /// The seed-spread report over saved `EvalReport` JSON files (one per arm and seed).
    Spread {
        reports: Vec<PathBuf>,
        /// A Markdown table instead of JSON.
        #[arg(long)]
        markdown: bool,
    },
    /// 8i: score the run's training sequences with a frozen token baseline and cache `k`
    /// teacher entries per position (`out_dir/teacher-cache.bin` by default).
    DistillCache {
        /// The student's run file (its data, seed and sequence length).
        #[arg(long)]
        config: PathBuf,
        /// The teacher's weight file (a token baseline saved with `save_weights`).
        #[arg(long)]
        teacher: PathBuf,
        /// Sequences to cache, from `--first`: at least the run's sequences.
        #[arg(long)]
        sequences: u64,
        #[arg(long, default_value_t = 0)]
        first: u64,
        /// Entries per position.
        #[arg(long, default_value_t = 16)]
        k: usize,
        /// `topk` or `sampled`.
        #[arg(long, default_value = "topk")]
        selection: String,
        /// Seed of the `sampled` draws.
        #[arg(long, default_value_t = 0)]
        draw_seed: u64,
        /// Sequences per teacher forward pass.
        #[arg(long, default_value_t = 1)]
        micro_batch: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 8f: greedy rollouts of a base checkpoint's autoregressive path over the run's training
    /// sequences (the self-draft kind's data; the eager session makes it slow).
    Rollouts {
        #[arg(long)]
        config: PathBuf,
        /// A checkpoint directory of a model without a draft adapter (`runs/.../last`).
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        sequences: u64,
        #[arg(long, default_value_t = 0)]
        first: u64,
        /// Seed of the known prefix lengths.
        #[arg(long, default_value_t = 0)]
        draw_seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 8f: self-drafting acceptance of a draft checkpoint on held-out slices; writes the rounds
    /// and histogram files `ncm-bench predict --self-draft/--histogram` read.
    SelfDraft {
        /// The run file whose arch (with `draft_rank`) and data the checkpoint was trained with.
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, num_args = 1.., default_values_t = ["prose".to_string(), "code".to_string(), "tool_call".to_string()])]
        slices: Vec<String>,
        /// Held-out windows per slice (0: all).
        #[arg(long, default_value_t = 32)]
        windows: usize,
        #[arg(long, default_value_t = 8)]
        prompt_blocks: usize,
        #[arg(long, default_value_t = 8)]
        reply_blocks: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Print the held-out slices a run file defines (windows per slice).
    Slices {
        #[arg(long)]
        config: PathBuf,
    },
}

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ncm-train: {e}");
            ExitCode::FAILURE
        }
    }
}

fn real_main() -> ncm_train::Result<()> {
    match Cli::parse().command {
        Cmd::Kinds => {
            for k in KINDS {
                println!("{}: modes none, {}", k.name, (k.modes)().join(", "));
            }
        }
        Cmd::TokenizerPilot { config, seed, out_dir } => {
            let mut cfg = ncm_train::tokpilot::PilotConfig::load(&config)?;
            if let Some(seed) = seed {
                cfg.seed = seed;
            }
            if let Some(dir) = out_dir {
                cfg.out_dir = dir;
            }
            let summary = ncm_train::tokpilot::run(&cfg, &SystemClock::new())?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Cmd::TokenizerDiag { config, export, slices, windows } => {
            use ncm_train::tokpilot;
            let cfg = tokpilot::PilotConfig::load(&config)?;
            let device = tokpilot::train::float_device(burn::tensor::FloatDType::F32);
            let (model, _) = tokpilot::load_pilot(&export, &device, burn::tensor::FloatDType::F32)?;
            let corpus = Corpus::open(&cfg.data)?;
            let held = HeldOut::build(&corpus, &cfg.data.heldout);
            let mut out = serde_json::Map::new();
            for name in &slices {
                let slice = held.slice(name).ok_or_else(|| {
                    ncm_train::Error::Config(format!("no held-out slice `{name}`"))
                })?;
                let table =
                    tokpilot::diag::level_table(&model, &corpus, slice, windows, 8, &device)?;
                out.insert(name.clone(), serde_json::to_value(table)?);
            }
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::Spread { reports, markdown } => {
            let mut all = Vec::new();
            for path in &reports {
                let text = std::fs::read_to_string(path).map_err(|source| {
                    ncm_train::Error::Io { context: format!("reading {}", path.display()), source }
                })?;
                all.push(serde_json::from_str::<ncm_train::eval::report::EvalReport>(&text)?);
            }
            let report = ncm_train::eval::report::seed_spread(&all);
            if markdown {
                print!("{}", report.to_markdown());
            } else {
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
        }
        Cmd::DistillCache {
            config,
            teacher,
            sequences,
            first,
            k,
            selection,
            draw_seed,
            micro_batch,
            out,
        } => {
            let cfg = RunConfig::load(&config)?;
            let corpus = Corpus::open(&cfg.data)?;
            let device = ncm_train::trainer::base_device(cfg.float_dtype()?);
            let (model, vocab) =
                ncm_train::distill::teacher::load_teacher(&teacher, &device, cfg.float_dtype()?)?;
            let job = ncm_train::distill::teacher::CacheJob {
                teacher: &model,
                vocab,
                corpus: &corpus,
                data_seed: cfg.seed,
                first,
                sequences,
                seq: cfg.data.seq,
                micro_batch,
                k,
                selection: ncm_train::distill::Selection::parse(&selection)?,
                draw_seed,
                chunk_positions: 256,
            };
            let out = out.unwrap_or_else(|| cfg.out_dir.join("teacher-cache.bin"));
            let header = ncm_train::distill::teacher::build_cache(&job, &device, &out)?;
            println!("{}", serde_json::to_string_pretty(&header)?);
        }
        Cmd::Rollouts { config, base, sequences, first, draw_seed, out } => {
            let cfg = RunConfig::load(&config)?;
            let out = out.unwrap_or_else(|| cfg.out_dir.join("rollouts.bin"));
            let header =
                ncm_train::drafting::rollouts(&cfg, &base, first, sequences, draw_seed, &out)?;
            println!("{}", serde_json::to_string_pretty(&header)?);
        }
        Cmd::SelfDraft {
            config,
            checkpoint,
            slices,
            windows,
            prompt_blocks,
            reply_blocks,
            temperature,
            seed,
            out_dir,
        } => {
            let cfg = RunConfig::load(&config)?;
            let job = ncm_train::drafting::SelfDraftJob {
                slices,
                windows,
                decode: ncm_train::eval::decode::SelfDraftConfig {
                    prompt_blocks,
                    reply_blocks,
                    temperature,
                    seed,
                },
                out_dir: out_dir.unwrap_or_else(|| cfg.out_dir.join("self-draft")),
            };
            let summary = ncm_train::drafting::self_draft(&cfg, &checkpoint, &job)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Cmd::Slices { config } => {
            let cfg = RunConfig::load(&config)?;
            let corpus = Corpus::open(&cfg.data)?;
            let held = HeldOut::build(&corpus, &cfg.data.heldout);
            for s in &held.slices {
                println!("{}: {} windows, {} tokens", s.name, s.len(), s.tokens(held.seq));
            }
        }
        Cmd::Run { config, resume, mode, seed, out_dir, stop_after_tokens } => {
            let mut cfg = RunConfig::load(&config)?;
            if let Some(mode) = mode {
                cfg.mode.name = mode;
            }
            if let Some(seed) = seed {
                cfg.seed = seed;
            }
            if let Some(dir) = out_dir {
                cfg.out_dir = dir;
            }
            let opts = RunOptions { resume, stop_after_tokens };
            let summary = run(&cfg, &opts, &SystemClock::new())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "kind": summary.kind, "steps": summary.steps, "tokens": summary.tokens,
                    "seconds": summary.seconds, "train_loss": summary.final_train_loss,
                    "eval": summary.eval, "stopped_early": summary.stopped_early,
                }))?
            );
        }
    }
    Ok(())
}
