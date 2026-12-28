use cursus_model::looped::{LoopConfig, MiddleWeights, SequenceLayout, TrainingBatch};
use serde::{Deserialize, Serialize};

use crate::Result;

pub(crate) const HEADER_LIMIT: u64 = 256 << 10;
pub(crate) const JOURNAL_LIMIT: u64 = 1 << 20;
pub(crate) const JOURNAL_TRAILER_BYTES: usize = 41;
const PILOT_VOCAB: usize = 32_000;
const NATIVE_INPUT_TOKENS: usize = 1_000_000;
const ANSWER_TOKENS: usize = 32_768;

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Charged time, work, storage and monetary totals.
pub struct Cost {
    pub wall_ms: u64,
    pub allocation_ms: u64,
    pub work_macs: u128,
    pub spend_microusd: u64,
    pub ssd_write_bytes: u64,
    pub reserved_write_bytes: u64,
    /// Durable cumulative debit after accounting for writes outside the last observation.
    pub write_debit_bytes: u64,
    pub input_read_bytes: u64,
    pub staged_bytes: u64,
}

impl Cost {
    pub(crate) fn covered_by(self, settled: Self) -> bool {
        self.wall_ms <= settled.wall_ms
            && self.allocation_ms <= settled.allocation_ms
            && self.work_macs <= settled.work_macs
            && self.spend_microusd <= settled.spend_microusd
            && self.ssd_write_bytes <= settled.ssd_write_bytes
            && self.reserved_write_bytes == settled.reserved_write_bytes
            && self.write_debit_bytes <= settled.write_debit_bytes
            && self.input_read_bytes <= settled.input_read_bytes
            && self.staged_bytes <= settled.staged_bytes
    }

    pub(crate) fn total(self, next: Self) -> Self {
        Self {
            wall_ms: self.wall_ms.saturating_add(next.wall_ms),
            allocation_ms: self.allocation_ms.saturating_add(next.allocation_ms),
            work_macs: self.work_macs.saturating_add(next.work_macs),
            spend_microusd: self.spend_microusd.saturating_add(next.spend_microusd),
            ssd_write_bytes: self.ssd_write_bytes.saturating_add(next.ssd_write_bytes),
            write_debit_bytes: self.write_debit_bytes.saturating_add(next.write_debit_bytes),
            input_read_bytes: self.input_read_bytes.saturating_add(next.input_read_bytes),
            staged_bytes: self.staged_bytes.saturating_add(next.staged_bytes),
            reserved_write_bytes: self
                .reserved_write_bytes
                .saturating_add(next.reserved_write_bytes),
        }
    }
}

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
    pub vocabulary: usize,
    pub work: u128,
    pub retained_state_bytes: u128,
    pub retained_positions: usize,
}

impl ShapeCost {
    fn calculate(model: &LoopConfig) -> Result<Self> {
        let schedule = model.full_schedule();
        let work = model.work(&[schedule; 2048], SequenceLayout::Uncached, 4)?;
        // Full attention retains every position for the dense baseline. This is a payload
        // projection at the committed context and answer limits.
        let retained_positions = NATIVE_INPUT_TOKENS + ANSWER_TOKENS;
        let retained = model.window.unwrap_or(retained_positions).min(retained_positions);
        let values_per_position =
            2 * model.kv_heads as u128 * model.head_dim as u128 * (model.middle_passes + 2) as u128;
        Ok(Self {
            weights: model.weights()?.unique,
            vocabulary: model.vocab,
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
        vocab: PILOT_VOCAB,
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
