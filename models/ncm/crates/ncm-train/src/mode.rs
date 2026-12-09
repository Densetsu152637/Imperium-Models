//! Train modes: how a later arm changes what a training step does, without changing the loop.
//!
//! A step, in order: [`TrainMode::on_phase_switch`] (once, before the step), then for each
//! micro-batch [`TrainMode::transform_inputs`], [`TrainMode::block_mask`], the kind's forward
//! pass, the loss (the kind's, or [`TrainMode::loss_override`]'s when it returns one) plus any
//! [`TrainMode::extra_loss`]. Every hook has a default that leaves the step unchanged, so a
//! mode implements only what its arm needs, and a mode that implements nothing changes nothing.

use std::collections::BTreeMap;

use burn::tensor::{Bool, Device, Int, Tensor, TensorData};

use crate::error::{Error, Result};
use crate::kind::TrainKind;
use crate::rng::Rng;

/// A micro-batch: `input` `[b, seq]` and the next-token `target` `[b, seq]`.
#[derive(Clone)]
pub struct Batch {
    pub input: Tensor<2, Int>,
    pub target: Tensor<2, Int>,
    /// The run's sequence number of the first row (rows follow in order).
    pub first_sequence: u64,
    /// The optimiser step this micro-batch belongs to.
    pub step: u64,
    /// Tokens per input patch (8e): 1 is token level. A mode's `transform_inputs` sets it; the
    /// kinds read it in `forward`. Evaluation always runs at 1.
    pub patch: usize,
    /// Token ids `[b, seq, k]` whose log-probabilities the hybrid's forward gathers (8i): set by a
    /// mode's `transform_inputs`; kinds that cannot gather ignore it.
    pub sparse_ids: Option<Tensor<3, Int>>,
    /// Greedy block rollouts of the autoregressive path for the self-draft kind (8f), set by the
    /// `rollouts` mode; kinds that do not draft ignore it.
    pub rollout: Option<DraftRollout>,
}

/// The rollouts of a micro-batch: `tokens` `[b, seq]` (each block's rollout, block after block)
/// and the known prefix length of every block, row-major `[b * seq / block]`.
#[derive(Clone)]
pub struct DraftRollout {
    pub tokens: Tensor<2, Int>,
    pub known: Vec<usize>,
}

impl Batch {
    /// A batch from windows of `seq + 1` tokens (see [`crate::data`]).
    pub fn from_windows(
        rows: &[Vec<u16>],
        device: &Device,
        first_sequence: u64,
        step: u64,
    ) -> Self {
        let b = rows.len();
        let n = rows.first().map_or(0, |r| r.len() - 1);
        let mut input = Vec::with_capacity(b * n);
        let mut target = Vec::with_capacity(b * n);
        for r in rows {
            input.extend(r[..n].iter().map(|&t| t as i32));
            target.extend(r[1..].iter().map(|&t| t as i32));
        }
        Self {
            input: Tensor::<2, Int>::from_data(TensorData::new(input, [b, n]), device),
            target: Tensor::<2, Int>::from_data(TensorData::new(target, [b, n]), device),
            first_sequence,
            step,
            patch: 1,
            sparse_ids: None,
            rollout: None,
        }
    }

    pub fn rows(&self) -> usize {
        self.input.dims()[0]
    }
}

/// Which blocks (or positions) of a micro-batch the kind trains its token decoder on (8j):
/// `[b, n]`, true = trained. A kind that has no use for it ignores it.
pub type BlockMask = Tensor<2, Bool>;

/// What a mode sees of the run.
pub struct ModeCx<'a> {
    /// Optimiser steps done so far.
    pub step: u64,
    /// Fraction of the budget spent.
    pub progress: f64,
    /// Training tokens consumed so far.
    pub tokens: u64,
    /// The run's generator; its state is saved in checkpoints.
    pub rng: &'a mut Rng,
    pub device: &'a Device,
}

/// What a phase switch asks of the loop (8e: a new phase resets the optimiser and the schedule).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PhaseAction {
    /// Drop the optimiser's moments and step count.
    pub reset_optimiser: bool,
    /// Restart the learning-rate schedule at the current progress (warmup begins again).
    pub restart_schedule: bool,
}

impl PhaseAction {
    pub const NONE: Self = Self { reset_optimiser: false, restart_schedule: false };
    pub const RESET_BOTH: Self = Self { reset_optimiser: true, restart_schedule: true };
}

pub trait TrainMode<K: TrainKind> {
    fn name(&self) -> &str;

    /// Rewrites the micro-batch before the forward pass (8e patching).
    fn transform_inputs(&mut self, _cx: &mut ModeCx<'_>, batch: Batch) -> Batch {
        batch
    }

    /// An extra loss term, added to the loss (8i's KL).
    fn extra_loss(
        &mut self,
        _cx: &mut ModeCx<'_>,
        _out: &K::Out,
        _batch: &Batch,
    ) -> Option<Tensor<1>> {
        None
    }

    /// The mask handed to the forward pass (8j's block subset).
    fn block_mask(&mut self, _cx: &mut ModeCx<'_>, _batch: &Batch) -> Option<BlockMask> {
        None
    }

    /// Called once before each optimiser step.
    fn on_phase_switch(&mut self, _cx: &mut ModeCx<'_>) -> PhaseAction {
        PhaseAction::NONE
    }

    /// Replaces the kind's loss (8e's next-patch loss).
    fn loss_override(
        &mut self,
        _cx: &mut ModeCx<'_>,
        _out: &K::Out,
        _batch: &Batch,
    ) -> Option<Tensor<1>> {
        None
    }

    /// Fields the mode adds to each logged `step` line (8e: the phase and patch size).
    fn step_fields(&self) -> Option<serde_json::Value> {
        None
    }

    /// State the mode needs back after a resume (phase reached, caches' cursors).
    fn state(&self) -> Option<serde_json::Value> {
        None
    }

    fn restore(&mut self, _state: &serde_json::Value) -> Result<()> {
        Ok(())
    }
}

/// A mode that implements no hook: the step is the kind's own. Registered as `noop`; it exists
/// to show a hook-carrying run equals a plain one.
pub struct NoopMode;

impl<K: TrainKind> TrainMode<K> for NoopMode {
    fn name(&self) -> &str {
        "noop"
    }
}

/// Builds a mode from the `[mode]` table's parameters.
pub type ModeCtor<K> = fn(&toml::Table) -> Result<Box<dyn TrainMode<K>>>;

/// The modes a kind accepts, by name. Selected by `--mode` or `[mode] name`.
pub struct ModeRegistry<K: TrainKind> {
    entries: BTreeMap<&'static str, ModeCtor<K>>,
}

impl<K: TrainKind> Default for ModeRegistry<K> {
    fn default() -> Self {
        Self { entries: BTreeMap::new() }
    }
}

impl<K: TrainKind> ModeRegistry<K> {
    pub fn register(&mut self, name: &'static str, ctor: ModeCtor<K>) {
        self.entries.insert(name, ctor);
    }

    pub fn names(&self) -> Vec<&'static str> {
        self.entries.keys().copied().collect()
    }

    /// The named mode; `none` is no mode at all.
    pub fn create(
        &self,
        name: &str,
        params: &toml::Table,
    ) -> Result<Option<Box<dyn TrainMode<K>>>> {
        if name == "none" {
            return Ok(None);
        }
        let ctor = self.entries.get(name).ok_or_else(|| {
            Error::Config(format!(
                "kind {} has no mode `{name}` (modes: none, {})",
                K::NAME,
                self.names().join(", ")
            ))
        })?;
        ctor(params).map(Some)
    }
}

/// The modes every kind has.
pub fn register_common<K: TrainKind>(reg: &mut ModeRegistry<K>) {
    reg.register("noop", |_| Ok(Box::new(NoopMode)));
}
