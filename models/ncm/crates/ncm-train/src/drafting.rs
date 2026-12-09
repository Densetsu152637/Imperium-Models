//! The self-drafting tools behind `ncm-train rollouts` and `ncm-train self-draft` (arm 8f).

use std::path::{Path, PathBuf};

use burn::tensor::Device;
use ncm_model::hybrid::HybridLm;
use serde_json::{Value, json};

use crate::checkpoint::HostCheckpoint;
use crate::config::RunConfig;
use crate::data::{Corpus, HeldOut};
use crate::error::{Error, IoContext, Result};
use crate::eval::decode::{SelfDraftConfig, run_self_draft};
use crate::kinds::hybrid::{build_hybrid, ncm_config};
use crate::rollout::{RolloutJob, build_rollouts};

/// The model of the checkpoint at `dir` as the run file's arch builds it (a `hybrid` or
/// `selfdraft` checkpoint; strict, so a checkpoint with a draft adapter needs an arch with one
/// of the same rank, and one without needs an arch without).
pub fn load_model(
    cfg: &RunConfig,
    dir: &Path,
    device: &Device,
    draft_rank: Option<usize>,
) -> Result<HybridLm> {
    let mut ncm = ncm_config(cfg)?;
    if let Some(rank) = draft_rank {
        ncm.hybrid.as_mut().expect("a hybrid arch").draft_rank = rank;
    }
    let model = build_hybrid(&ncm, cfg, device)?;
    Ok(HostCheckpoint::load_weights_into(dir, model)?.lm)
}

/// `ncm-train rollouts`: the greedy rollouts of the base checkpoint's autoregressive path over
/// the run's training sequences `first..first + sequences`, to `out`. The base is a checkpoint
/// of a model without a draft adapter.
pub fn rollouts(
    cfg: &RunConfig,
    base: &Path,
    first: u64,
    sequences: u64,
    draw_seed: u64,
    out: &Path,
) -> Result<Value> {
    let device = crate::trainer::base_device(cfg.float_dtype()?);
    let model = load_model(cfg, base, &device, Some(0))?;
    let corpus = Corpus::open(&cfg.data)?;
    let job = RolloutJob {
        model: &model,
        corpus: &corpus,
        data_seed: cfg.seed,
        first,
        sequences,
        seq: cfg.data.seq,
        draw_seed,
    };
    let header = build_rollouts(&job, &device, out)?;
    Ok(serde_json::to_value(header)?)
}

/// What `ncm-train self-draft` measures.
#[derive(Debug, Clone)]
pub struct SelfDraftJob {
    pub slices: Vec<String>,
    /// Held-out windows per slice (0: all of them).
    pub windows: usize,
    pub decode: SelfDraftConfig,
    pub out_dir: PathBuf,
}

/// `ncm-train self-draft`: runs [`run_self_draft`] over held-out slices of a self-draft
/// checkpoint and writes, per slice, `self-draft-<slice>.rounds.json` (the rounds, the input of
/// `ncm-bench predict --self-draft`) and `self-draft-<slice>.histogram.json` (N2b's `block` and
/// `first` form, the input of `--histogram`). Returns a summary per slice.
pub fn self_draft(cfg: &RunConfig, checkpoint: &Path, job: &SelfDraftJob) -> Result<Value> {
    let device = crate::trainer::base_device(cfg.float_dtype()?);
    let model = load_model(cfg, checkpoint, &device, None)?;
    if !model.has_draft() {
        return Err(Error::Config("the run file's arch has no `[hybrid] draft_rank`".into()));
    }
    let corpus = Corpus::open(&cfg.data)?;
    let held = HeldOut::build(&corpus, &cfg.data.heldout);
    std::fs::create_dir_all(&job.out_dir).ctx(format!("creating {}", job.out_dir.display()))?;
    let mut summary = serde_json::Map::new();
    for name in &job.slices {
        let slice =
            held.slice(name).ok_or_else(|| Error::Config(format!("no held-out slice `{name}`")))?;
        let n = if job.windows == 0 { slice.len() } else { job.windows.min(slice.len()) };
        if n == 0 {
            return Err(Error::Config(format!("held-out slice `{name}` is empty")));
        }
        let windows = corpus.read_windows(&slice.windows[..n])?;
        let report = run_self_draft(&model, &device, &windows, &job.decode)?;
        let rounds = job.out_dir.join(format!("self-draft-{name}.rounds.json"));
        let histogram = job.out_dir.join(format!("self-draft-{name}.histogram.json"));
        std::fs::write(&rounds, serde_json::to_vec_pretty(&report.histogram_json())?)
            .ctx(format!("writing {}", rounds.display()))?;
        std::fs::write(
            &histogram,
            serde_json::to_vec_pretty(&json!({ "block": report.block, "first": report.first }))?,
        )
        .ctx(format!("writing {}", histogram.display()))?;
        summary.insert(
            name.clone(),
            json!({
                "windows": n, "blocks": report.blocks,
                "mean_accepted": report.mean_accepted,
                "mean_accepted_drafts": report.mean_accepted_drafts,
                "mean_rounds": report.mean_rounds,
                "rounds_file": rounds, "histogram_file": histogram,
            }),
        );
    }
    Ok(Value::Object(summary))
}
