//! Arm 8e, the patch-level pre-phase: for the first `share` of the run every `k` consecutive
//! token embeddings are averaged into one input position and each position predicts the next
//! patch's `k` tokens; then training continues at token level with the same weights, the
//! optimiser reset and the schedule restarted.
//!
//! `[mode] name = "patch"`, `[mode.params] k = 4, share = 0.6667`.
//!
//! * **Token baseline** ([`TokKind`](crate::kinds::tok::TokKind)): the patch input path is
//!   [`TokenLm::forward_patched`](ncm_model::TokenLm::forward_patched), the loss
//!   [`next_patch_loss`] (the mean of the `k` cross-entropies of the next patch's tokens under
//!   one distribution, a per-token figure; `k = 1` is the token-level loss).
//! * **Hybrid** ([`HybridKind`](crate::kinds::hybrid::HybridKind), also the block-AR hybrid):
//!   the averaging enters at the local encoder's input through the training forward's input
//!   hook ([`patch_average`](ncm_model::hybrid::patch_average)); the backbone keeps one position
//!   per block, and the loss is the kind's own (the token decoder predicts the block's tokens).
//!   `k` must divide the block length.
//!
//! The switch is the mode's [`TrainMode::on_phase_switch`]: once the progress reaches `share` it
//! returns [`PhaseAction::RESET_BOTH`] and the batches go back to token level. The weights are
//! not touched. The fact that the switch happened is part of the mode's checkpointed state, so
//! a resume past it does not switch again. Evaluation always runs at token level.

use serde_json::{Value, json};

use crate::error::{Error, Result};
use crate::kind::TrainKind;
use crate::kinds::hybrid::{HybridKind, HybridOut};
use crate::kinds::tok::TokKind;
use crate::mode::{Batch, ModeCx, PhaseAction, TrainMode};
use burn::tensor::Tensor;
use ncm_model::next_patch_loss;

pub struct PatchMode {
    k: usize,
    share: f64,
    switched: bool,
}

impl PatchMode {
    pub fn new(k: usize, share: f64) -> Result<Self> {
        if k == 0 {
            return Err(Error::Config("patch mode: k must be at least 1".into()));
        }
        if !(0.0..=1.0).contains(&share) {
            return Err(Error::Config("patch mode: share must be within 0..=1".into()));
        }
        Ok(Self { k, share, switched: false })
    }

    fn from_params(params: &toml::Table) -> Result<Self> {
        let k = match params.get("k") {
            None => 4,
            Some(v) => v
                .as_integer()
                .filter(|&k| k >= 1)
                .ok_or_else(|| Error::Config("patch mode: k must be an integer >= 1".into()))?
                as usize,
        };
        let share = match params.get("share") {
            None => 2.0 / 3.0,
            Some(v) => v
                .as_float()
                .or_else(|| v.as_integer().map(|i| i as f64))
                .ok_or_else(|| Error::Config("patch mode: share must be a number".into()))?,
        };
        Self::new(k, share)
    }

    /// Tokens per patch of the current phase: `k` before the switch, 1 after.
    pub fn current_k(&self) -> usize {
        if self.switched { 1 } else { self.k }
    }

    fn switch(&mut self, progress: f64) -> PhaseAction {
        // `k = 1` has no patch phase, so there is nothing to switch from.
        if self.k > 1 && !self.switched && progress >= self.share {
            self.switched = true;
            PhaseAction::RESET_BOTH
        } else {
            PhaseAction::NONE
        }
    }

    fn fields(&self) -> Value {
        json!({
            "phase": if self.switched || self.k == 1 { "token" } else { "patch" },
            "patch_k": self.current_k(),
        })
    }

    fn restore_state(&mut self, state: &Value) -> Result<()> {
        self.switched = state
            .get("switched")
            .and_then(Value::as_bool)
            .ok_or_else(|| Error::Checkpoint("patch mode state has no `switched`".into()))?;
        Ok(())
    }
}

/// The constructor registered for the kinds that accept the mode.
pub fn ctor<K: TrainKind>(params: &toml::Table) -> Result<Box<dyn TrainMode<K>>>
where
    PatchMode: TrainMode<K>,
{
    Ok(Box::new(PatchMode::from_params(params)?))
}

impl TrainMode<TokKind> for PatchMode {
    fn name(&self) -> &str {
        "patch"
    }

    fn transform_inputs(&mut self, _cx: &mut ModeCx<'_>, mut batch: Batch) -> Batch {
        batch.patch = self.current_k();
        batch
    }

    fn loss_override(
        &mut self,
        _cx: &mut ModeCx<'_>,
        out: &Tensor<3>,
        batch: &Batch,
    ) -> Option<Tensor<1>> {
        (batch.patch > 1).then(|| {
            next_patch_loss(out.clone(), batch.input.clone(), batch.target.clone(), batch.patch)
        })
    }

    fn on_phase_switch(&mut self, cx: &mut ModeCx<'_>) -> PhaseAction {
        self.switch(cx.progress)
    }

    fn step_fields(&self) -> Option<Value> {
        Some(self.fields())
    }

    fn state(&self) -> Option<Value> {
        Some(json!({ "switched": self.switched }))
    }

    fn restore(&mut self, state: &Value) -> Result<()> {
        self.restore_state(state)
    }
}

impl TrainMode<HybridKind> for PatchMode {
    fn name(&self) -> &str {
        "patch"
    }

    fn transform_inputs(&mut self, _cx: &mut ModeCx<'_>, mut batch: Batch) -> Batch {
        batch.patch = self.current_k();
        batch
    }

    fn loss_override(
        &mut self,
        _cx: &mut ModeCx<'_>,
        _out: &HybridOut,
        _batch: &Batch,
    ) -> Option<Tensor<1>> {
        None
    }

    fn on_phase_switch(&mut self, cx: &mut ModeCx<'_>) -> PhaseAction {
        self.switch(cx.progress)
    }

    fn step_fields(&self) -> Option<Value> {
        Some(self.fields())
    }

    fn state(&self) -> Option<Value> {
        Some(json!({ "switched": self.switched }))
    }

    fn restore(&mut self, state: &Value) -> Result<()> {
        self.restore_state(state)
    }
}
