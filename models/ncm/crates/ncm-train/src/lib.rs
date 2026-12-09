//! Training driver for the NCM test arms.
//!
//! The pieces, each in its own module so later nodes add modules, not edits:
//!
//! - [`data`]: the stage 2 shards as a seeded training stream (the data cursor is one counter)
//!   and the held-out set with its named slices.
//! - [`schedule`]: the WSD learning-rate schedule and the token or GPU-seconds budget, both
//!   functions of progress.
//! - [`kind`], [`kinds`]: what a run trains (`tok` here; the hybrid and fallback kinds are
//!   next). [`registry`] maps names to kinds.
//! - [`mode`], [`modes`]: the [`mode::TrainMode`] hooks arms use to change a step, the mode
//!   registry, and the arms' modes.
//! - [`eval`]: the held-out and task metrics the arms are scored by, and the seed-spread report.
//! - [`checkpoint`]: weights, optimiser, schedule position, data cursor and RNG, written from
//!   host memory and read back to resume.
//! - [`trainer`]: the loop (accumulation, AdamW, evaluation, checkpoints, JSONL metrics).
//! - [`config`]: the run file.
//! - [`guard`]: the per-step finite check, code range check, step watchdog, timeout and VRAM cap
//!   (`NCM_STEP_BUDGET_MS`, `NCM_TEST_TIMEOUT_S`, `NCM_VRAM_CAP_GB`).
//! - [`tokpilot`]: the tokenizer pilot (step 7): train, report and freeze the block VQ-VAE.
//!
//! See `docs/training.md` in the crate's workspace for the layout and how a kind or a mode plugs
//! in.

pub mod checkpoint;
pub mod config;
pub mod data;
pub mod distill;
pub mod drafting;
pub mod error;
pub mod eval;
pub mod guard;
pub mod kind;
pub mod kinds;
pub mod metrics;
pub mod mode;
pub mod modes;
pub mod precision;
pub mod registry;
pub mod rng;
pub mod rollout;
pub mod schedule;
pub mod tokpilot;
pub mod trainer;

pub use config::RunConfig;
pub use error::{Error, Result};
pub use kind::TrainKind;
pub use mode::{Batch, BlockMask, ModeCx, ModeRegistry, NoopMode, PhaseAction, TrainMode};
pub use trainer::{RunOptions, Summary, Trainer};
