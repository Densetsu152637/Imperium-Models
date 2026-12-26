use super::{LoopConfig, LoopError, MiddleWeights, Schedule};

/// Tensor layout used for accounting the same causal input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SequenceLayout {
    /// One square score tensor per full-depth block application.
    Uncached,
    /// One query per application over retained rows and the current row.
    Streaming,
}

/// Exact counts by shape for batch-one dense attention. Memory fields count tensor payloads.
///
/// Matrix arithmetic counts one multiply-accumulate (MAC) as one unit and follows the
/// CPU reference path. Backward counts both input derivatives of matrix products
/// with two tracked operands and the single input derivative of the fixed RoPE
/// rotation. Elementwise operations, allocator overhead, optimizer arithmetic,
/// activation retention and wall time are outside these counts.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorkLedger {
    /// Input positions, each exposing one token and producing one readout.
    pub tokens: usize,
    /// Number of executed block-token applications, including both outer blocks.
    pub block_tokens: u128,
    /// Configured middle slots that were skipped.
    pub inactive_middle: u128,
    /// Unique block parameter scalars applied, counted again at every executed pass.
    pub block_weight_applications: u128,
    /// Final norm parameter scalars applied across all tokens.
    pub final_norm_applications: u128,
    /// Scalars read from the embedding for token lookup.
    pub embedding_lookup_values: u128,
    /// Scalars used by the tied output head per readout, summed over positions.
    pub readout_weight_applications: u128,
    /// Causally visible query-head/key pairs.
    pub legal_pairs: u128,
    /// Score tensor entries including masked slots.
    pub score_slots: u128,
    /// QKV, attention output and SwiGLU matrix MACs.
    pub projection_macs: u128,
    /// MACs for the reference query and key rotation by the fixed RoPE matrix.
    pub rotation_macs: u128,
    /// Score and attention/value matrix MACs, including masked entries of the tensors.
    pub attention_macs: u128,
    /// Matrix MACs for the tied vocabulary head.
    pub readout_macs: u128,
    /// Matrix MACs for both input derivatives in the full uncached backward pass.
    pub backward_macs: Option<u128>,
    /// Scalar additions implied by summing independent middle-pass parameter gradients.
    pub backward_shared_parameter_adds: Option<u128>,
    /// Persistent K/V row payload after a streaming run, including every retained depth.
    pub retained_kv_bytes: u128,
    /// Maximum score tensor payload for a single application.
    pub score_scratch_bytes: u128,
    /// Maximum concatenated K/V input payload for a single application.
    pub kv_scratch_bytes: u128,
}

impl WorkLedger {
    /// Total forward matrix MACs in the CPU reference, including the fixed rotation.
    pub fn forward_macs(&self) -> u128 {
        self.projection_macs + self.rotation_macs + self.attention_macs + self.readout_macs
    }
}

impl LoopConfig {
    /// Accounts executed work for a nonempty batch-one run.
    ///
    /// `item_bytes` is the scalar storage width (2, 4 or 8). Streaming includes the
    /// oldest retained row in the score extent even when it has just fallen out of view.
    pub fn work(
        &self,
        schedules: &[Schedule],
        layout: SequenceLayout,
        item_bytes: usize,
    ) -> Result<WorkLedger, LoopError> {
        let weights = self.weights()?;
        let tokens = schedules.len();
        if tokens == 0 || tokens > i32::MAX as usize || !matches!(item_bytes, 2 | 4 | 8) {
            return Err(LoopError::Bounds);
        }
        let mut ledger = WorkLedger { tokens, ..WorkLedger::default() };
        let window = self.window.unwrap_or(tokens);
        let mut max_keys = 0;
        let retain_from = tokens.saturating_sub(window);
        let mut retained_rows = 0;
        for (position, &schedule) in schedules.iter().enumerate() {
            schedule.validate(self)?;
            if layout == SequenceLayout::Uncached && schedule != self.full_schedule() {
                return Err(LoopError::Schedule(schedule));
            }
            let blocks = (schedule.executed + 2) as u128;
            let keys = match layout {
                SequenceLayout::Uncached => tokens,
                SequenceLayout::Streaming => position.min(window) + 1,
            };
            max_keys = max_keys.max(keys);
            ledger.block_tokens += blocks;
            ledger.inactive_middle += (self.middle_passes - schedule.executed) as u128;
            ledger.legal_pairs += blocks * self.heads as u128 * (position + 1).min(window) as u128;
            ledger.score_slots += blocks * self.heads as u128 * keys as u128;
            if layout == SequenceLayout::Streaming && position >= retain_from {
                retained_rows += blocks;
            }
        }
        let width = self.width as u128;
        let kv_width = self.kv_heads as u128 * self.head_dim as u128;
        let bytes = item_bytes as u128;
        ledger.block_weight_applications = ledger.block_tokens * weights.block as u128;
        ledger.final_norm_applications = tokens as u128 * width;
        ledger.embedding_lookup_values = tokens as u128 * width;
        ledger.readout_weight_applications = tokens as u128 * weights.embedding as u128;
        ledger.projection_macs = ledger.block_tokens * (weights.block as u128 - 2 * width);
        let rotated_heads = (self.heads + self.kv_heads) as u128;
        ledger.rotation_macs = ledger.block_tokens * rotated_heads * (self.head_dim as u128).pow(2);
        ledger.attention_macs = ledger.score_slots * 2 * self.head_dim as u128;
        ledger.readout_macs = ledger.readout_weight_applications;
        if layout == SequenceLayout::Uncached {
            let two_input_macs = ledger.forward_macs() - ledger.rotation_macs;
            ledger.backward_macs = Some(2 * two_input_macs + ledger.rotation_macs);
            let extra_passes = match self.middle_weights {
                MiddleWeights::Shared => self.middle_passes - 1,
                MiddleWeights::Untied => 0,
            };
            ledger.backward_shared_parameter_adds =
                Some(extra_passes as u128 * weights.block as u128);
        }
        ledger.retained_kv_bytes = retained_rows * 2 * kv_width * bytes;
        let queries = if layout == SequenceLayout::Uncached { tokens } else { 1 };
        let score_items = queries as u128 * self.heads as u128 * max_keys as u128;
        ledger.score_scratch_bytes = score_items * bytes;
        ledger.kv_scratch_bytes = max_keys as u128 * 2 * kv_width * bytes;
        Ok(ledger)
    }
}
