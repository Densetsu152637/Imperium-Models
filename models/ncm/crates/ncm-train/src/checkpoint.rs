//! Checkpoints, written from host memory (harness check 5).
//!
//! A checkpoint is a directory of three files: `weights.burnpack` (the module record, which
//! keeps each parameter's id and dtype), `optim.burnpack` (the optimiser's moments and step
//! counts, keyed by those ids) and `state.json` ([`RunState`]: schedule position, data cursor,
//! the run's RNG, the budget spent, the mode's state). Saving first serialises weights and
//! optimiser into host byte buffers, then writes them; loading reads the files into host
//! buffers, builds the records from them and applies them, and the buffers are dropped when
//! [`HostCheckpoint::apply`] returns, so a resume never holds a second copy of the weights next
//! to the model's. The directory is written beside the target and renamed over it, so `last`
//! is always a whole checkpoint.

use std::path::Path;

use burn::module::Module;
use burn::optim::ModuleOptimizer;
use burn::store::ModuleRecord;
use burn::tensor::Bytes;
use serde::{Deserialize, Serialize};

use crate::error::{Error, IoContext, Result};

const WEIGHTS: &str = "weights.burnpack";
const OPTIM: &str = "optim.burnpack";
const STATE: &str = "state.json";
const VERSION: u32 = 1;

/// Everything but the tensors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunState {
    pub version: u32,
    pub kind: String,
    pub mode: String,
    pub seed: u64,
    pub seq: usize,
    pub sequences_per_step: u64,
    /// Optimiser steps done.
    pub step: u64,
    /// Training tokens consumed.
    pub tokens: u64,
    /// Train seconds spent (steps only).
    pub seconds: f64,
    /// Sequences consumed: the data cursor.
    pub cursor: u64,
    /// The run generator's state ([`crate::rng::Rng`]).
    pub rng: u64,
    /// Where the learning-rate schedule (re)started, as progress.
    pub schedule_origin: f64,
    /// The best score of the first evaluation slice so far.
    pub best_eval: Option<f64>,
    pub mode_state: Option<serde_json::Value>,
}

impl RunState {
    pub fn fresh(
        kind: &str,
        mode: &str,
        seed: u64,
        seq: usize,
        sequences_per_step: u64,
        rng: u64,
    ) -> Self {
        Self {
            version: VERSION,
            kind: kind.into(),
            mode: mode.into(),
            seed,
            seq,
            sequences_per_step,
            step: 0,
            tokens: 0,
            seconds: 0.0,
            cursor: 0,
            rng,
            schedule_origin: 0.0,
            best_eval: None,
            mode_state: None,
        }
    }
}

/// A checkpoint held as host byte buffers.
pub struct HostCheckpoint {
    weights: Bytes,
    optim: Bytes,
    pub state: RunState,
}

fn record_err(what: &str, e: impl std::fmt::Debug) -> Error {
    Error::Checkpoint(format!("{what}: {e:?}"))
}

impl HostCheckpoint {
    /// Serialises `model` and `optim` into host memory.
    pub fn capture<M: Module>(model: &M, optim: &ModuleOptimizer, state: RunState) -> Result<Self> {
        let weights = model
            .clone()
            .into_record()
            .into_bytes()
            .map_err(|e| record_err("serialising the weights", e))?;
        let optim = optim.into_bytes().map_err(|e| record_err("serialising the optimiser", e))?;
        Ok(Self { weights, optim, state })
    }

    /// Writes the checkpoint to `dir`, replacing a checkpoint already there.
    pub fn write(&self, dir: &Path) -> Result<()> {
        let tmp = dir.with_extension("tmp");
        if tmp.exists() {
            std::fs::remove_dir_all(&tmp).ctx(format!("clearing {}", tmp.display()))?;
        }
        std::fs::create_dir_all(&tmp).ctx(format!("creating {}", tmp.display()))?;
        std::fs::write(tmp.join(WEIGHTS), &*self.weights).ctx("writing the weights")?;
        std::fs::write(tmp.join(OPTIM), &*self.optim).ctx("writing the optimiser state")?;
        std::fs::write(tmp.join(STATE), serde_json::to_vec_pretty(&self.state)?)
            .ctx("writing the run state")?;
        if dir.exists() {
            std::fs::remove_dir_all(dir).ctx(format!("replacing {}", dir.display()))?;
        }
        std::fs::rename(&tmp, dir).ctx(format!("renaming into {}", dir.display()))
    }

    /// Reads a checkpoint into host memory.
    pub fn read(dir: &Path) -> Result<Self> {
        let read = |name: &str| {
            std::fs::read(dir.join(name)).ctx(format!("reading {}", dir.join(name).display()))
        };
        let state: RunState = serde_json::from_slice(&read(STATE)?)?;
        if state.version != VERSION {
            return Err(Error::Checkpoint(format!(
                "{} is version {}, this build reads {VERSION}",
                dir.display(),
                state.version
            )));
        }
        Ok(Self {
            weights: Bytes::from_bytes_vec(read(WEIGHTS)?),
            optim: Bytes::from_bytes_vec(read(OPTIM)?),
            state,
        })
    }

    /// Loads only the weights of the checkpoint at `dir` into `model` (built with the same
    /// architecture), leaving the optimiser state and the run state aside. The load is strict: a
    /// tensor the model lacks or the file lacks is an error, so a checkpoint written with a
    /// draft adapter does not load into a model without one, or the other way round.
    pub fn load_weights_into<M: Module>(dir: &Path, model: M) -> Result<M> {
        let path = dir.join(WEIGHTS);
        let bytes = std::fs::read(&path).ctx(format!("reading {}", path.display()))?;
        let record = ModuleRecord::from_bytes(Bytes::from_bytes_vec(bytes))
            .map_err(|e| record_err("reading the weights", e))?;
        model
            .try_load_record(record)
            .map_err(|e| record_err("loading the weights into the model", e))
    }

    /// Loads the weights into `model` (built with the same config) and the moments into
    /// `optim`, and returns them with the run state. The host buffers are dropped here.
    pub fn apply<M: Module>(
        self,
        model: M,
        optim: ModuleOptimizer,
    ) -> Result<(M, ModuleOptimizer, RunState)> {
        let Self { weights, optim: optim_bytes, state } = self;
        let record =
            ModuleRecord::from_bytes(weights).map_err(|e| record_err("reading the weights", e))?;
        let model = model
            .try_load_record(record)
            .map_err(|e| record_err("loading the weights into the model", e))?;
        let optim = optim
            .from_bytes(optim_bytes)
            .map_err(|e| record_err("reading the optimiser state", e))?;
        Ok((model, optim, state))
    }
}
