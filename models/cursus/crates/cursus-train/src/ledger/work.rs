use cursus_model::looped::{LoopConfig, MiddleWeights, SequenceLayout, TrainingBatch};
use serde::{Deserialize, Serialize};

use crate::Result;

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Executed baseline work and effective optimizer changes.
pub struct Work {
    pub target_tokens: u128,
    pub padded_positions: u128,
    pub applied_blocks: u128,
    pub legal_attention_pairs: u128,
    pub executed_attention_slots: u128,
    pub projection_macs: u128,
    pub forward_macs: u128,
    pub backward_macs: u128,
    pub replay_macs: u128,
    pub changed_values: u128,
    pub optimizer_states: u128,
    pub optimizer_steps: u128,
    pub skipped_steps: u128,
    pub auxiliary_targets: u128,
    pub auxiliary_loss_bits: u64,
}

impl Work {
    /// Exact sum of the recorded forward, backward and replay MACs.
    pub fn macs(self) -> u128 {
        self.forward_macs.saturating_add(self.backward_macs).saturating_add(self.replay_macs)
    }

    pub(crate) fn add_batch(&mut self, batch: &TrainingBatch) -> Result<()> {
        let work = batch.work()?;
        self.add(Self {
            target_tokens: batch.observed() as u128,
            padded_positions: work.tokens as u128,
            applied_blocks: work.block_tokens,
            legal_attention_pairs: work.legal_pairs,
            executed_attention_slots: work.score_slots,
            projection_macs: work.projection_macs,
            forward_macs: work.forward_macs(),
            backward_macs: work.backward_macs.unwrap_or_default(),
            ..Self::default()
        });
        Ok(())
    }

    pub(crate) fn add(&mut self, next: Self) {
        self.target_tokens = self.target_tokens.saturating_add(next.target_tokens);
        self.padded_positions = self.padded_positions.saturating_add(next.padded_positions);
        self.applied_blocks = self.applied_blocks.saturating_add(next.applied_blocks);
        self.legal_attention_pairs =
            self.legal_attention_pairs.saturating_add(next.legal_attention_pairs);
        self.executed_attention_slots =
            self.executed_attention_slots.saturating_add(next.executed_attention_slots);
        self.projection_macs = self.projection_macs.saturating_add(next.projection_macs);
        self.forward_macs = self.forward_macs.saturating_add(next.forward_macs);
        self.backward_macs = self.backward_macs.saturating_add(next.backward_macs);
        self.replay_macs = self.replay_macs.saturating_add(next.replay_macs);
        self.changed_values = self.changed_values.saturating_add(next.changed_values);
        self.optimizer_states = self.optimizer_states.saturating_add(next.optimizer_states);
        self.optimizer_steps = self.optimizer_steps.saturating_add(next.optimizer_steps);
        self.skipped_steps = self.skipped_steps.saturating_add(next.skipped_steps);
        self.auxiliary_targets = self.auxiliary_targets.saturating_add(next.auxiliary_targets);
        self.auxiliary_loss_bits = (f64::from_bits(self.auxiliary_loss_bits)
            + f64::from_bits(next.auxiliary_loss_bits))
        .to_bits();
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
/// Analytical matched-control work and retained KV payload.
pub struct ShapeCost {
    pub weights: usize,
    pub work: u128,
    pub retained_state_bytes: u128,
    pub retained_positions: usize,
}

impl ShapeCost {
    fn calculate(model: &LoopConfig) -> Result<Self> {
        let schedule = model.full_schedule();
        let work = model.work(&[schedule; 2048], SequenceLayout::Uncached, 4)?;
        // Full attention retains every position for the dense baseline. This is a payload
        // projection with 1,000,000 input positions and 8,192 answer positions.
        let retained_positions = 1_008_192;
        let retained = model.window.unwrap_or(retained_positions).min(retained_positions);
        let values_per_position =
            2 * model.kv_heads as u128 * model.head_dim as u128 * (model.middle_passes + 2) as u128;
        Ok(Self {
            weights: model.weights()?.unique,
            work: work.forward_macs() + work.backward_macs.unwrap_or(0),
            retained_state_bytes: retained as u128 * values_per_position * 4,
            retained_positions,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
/// Matched baseline, equal-weight and equal-work control costs.
pub struct ControlLedger {
    pub baseline: ShapeCost,
    pub equal_weights: ShapeCost,
    pub equal_work: ShapeCost,
}

impl ControlLedger {
    /// Relative discrepancy on the matched weight axis.
    pub fn weight_deviation(self) -> f64 {
        self.equal_weights.weights.abs_diff(self.baseline.weights) as f64
            / self.baseline.weights as f64
    }

    /// Relative discrepancy on the matched work axis.
    pub fn work_deviation(self) -> f64 {
        self.equal_work.work.abs_diff(self.baseline.work) as f64 / self.baseline.work as f64
    }

    /// Reports whether either prescribed comparison misses its bound.
    pub fn attribution_withheld(self) -> bool {
        self.baseline.weights == 0
            || self.baseline.work == 0
            || self.weight_deviation() > 0.02
            || self.work_deviation() > 0.05
    }
}

/// Analytical 250M-class dense controls. No model or tokenizer is allocated.
pub fn dense_250m() -> Result<ControlLedger> {
    let shared = LoopConfig {
        vocab: 32768,
        width: 1536,
        heads: 24,
        kv_heads: 8,
        head_dim: 64,
        ff: 13056,
        middle_passes: 4,
        middle_weights: MiddleWeights::Shared,
        window: None,
        rope_base: 10_000_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-5,
    };
    let equal_weights =
        LoopConfig { middle_passes: 1, middle_weights: MiddleWeights::Untied, ..shared.clone() };
    let equal_work = LoopConfig { middle_weights: MiddleWeights::Untied, ..shared.clone() };
    Ok(ControlLedger {
        baseline: ShapeCost::calculate(&shared)?,
        equal_weights: ShapeCost::calculate(&equal_weights)?,
        equal_work: ShapeCost::calculate(&equal_work)?,
    })
}
