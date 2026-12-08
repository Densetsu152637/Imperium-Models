//! `ncm-train`: trains a model kind from a run file.
//!
//! ```text
//! ncm-train run --config run.toml [--resume] [--mode NAME] [--stop-after-tokens N]
//! ncm-train kinds
//! ncm-train tokenizer-pilot --config pilot.toml [--seed N] [--out-dir DIR]
//! ncm-train slices --config run.toml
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
    /// List the kinds and their modes.
    Kinds,
    /// The seed-spread report over saved `EvalReport` JSON files (one per arm and seed).
    Spread {
        reports: Vec<PathBuf>,
        /// A Markdown table instead of JSON.
        #[arg(long)]
        markdown: bool,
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
