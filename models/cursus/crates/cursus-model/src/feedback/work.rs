use super::super::{BlockTrace, LoopConfig};

/// Accounting for one successfully committed token.
///
/// Byte counts describe logical tensor payloads and traffic, with aliased storage counted
/// once per logical slot. They exclude allocator work, framework metadata, gradient graph
/// retention, device traffic, and elapsed time. Matrix counts use the CPU reference shapes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TokenWork {
    /// Byte width of one scalar.
    pub scalar_bytes: u128,
    /// Every executed block application, including provisional applications.
    pub block_tokens: usize,
    /// Block applications that are executed again in the final pass.
    pub provisional_blocks: usize,
    /// Matrix work of the provisional suffix, which may be disconnected from the loss.
    pub provisional_macs: u128,
    /// Fixed rotations within the provisional suffix.
    pub provisional_rotation_macs: u128,
    /// Number of final vocabulary reads.
    pub readouts: usize,
    /// Executed compressions, including a delayed summary written after the final token.
    pub compressions: usize,
    /// Executed expansions. A delayed request starts without an expansion.
    pub expansions: usize,
    /// Query-head/key pairs permitted by the causal mask, including both passes.
    pub legal_pairs: u128,
    /// Entries in all attention score tensors, including those masked out.
    pub score_slots: u128,
    /// Matrix MACs for QKV, attention output and SwiGLU.
    pub projection_macs: u128,
    /// Matrix MACs for fixed RoPE rotation.
    pub rotation_macs: u128,
    /// Matrix MACs for Q/K and probabilities/value products, including masked slots.
    pub attention_macs: u128,
    /// Matrix MACs for the tied vocabulary head.
    pub readout_macs: u128,
    /// Matrix MACs in the two feedback projections.
    pub feedback_macs: u128,
    /// Scalar norm and rank-one projection costs in a matched treatment.
    pub control_element_ops: u128,
    /// Scalar Boolean readbacks used to verify finite projection results.
    pub validation_readbacks: usize,
    /// Payload of the compact projection produced for this token, when evaluated.
    pub compression_bytes: u128,
    /// Historical K/V payload supplied to attention, charged for each application even if masked.
    pub cache_read_bytes: u128,
    /// Final K/V row payload appended to the request cache.
    pub cache_write_bytes: u128,
    /// Final K/V row payload still in the stream after the commit.
    pub retained_kv_bytes: u128,
    /// Payload of the preceding delayed summary, consumed by the expansion.
    pub sidecar_read_bytes: u128,
    /// Payload of the new delayed summary, retained until the next commit or reset.
    pub sidecar_write_bytes: u128,
    /// Current-position K/V payload materialized during the provisional pass.
    pub provisional_kv_bytes: u128,
    /// Current-position residual payload produced during the provisional pass.
    pub provisional_residual_bytes: u128,
    /// Logical payload of one expanded injection, when evaluated.
    pub injection_bytes: u128,
    /// Largest score payload over the applications of this token.
    pub score_scratch_bytes: u128,
    /// Largest concatenated attention K/V payload over the applications of this token.
    pub kv_scratch_bytes: u128,
}

impl TokenWork {
    /// Total forward matrix MACs. Elementwise operations and the optimizer are outside the count.
    pub fn forward_macs(&self) -> u128 {
        self.projection_macs
            + self.rotation_macs
            + self.attention_macs
            + self.readout_macs
            + self.feedback_macs
    }

    pub(super) fn observe_block(
        &mut self,
        cfg: &LoopConfig,
        block: &BlockTrace,
        provisional: bool,
    ) {
        self.scalar_bytes = block.row.key.dtype().size() as u128;
        let width = cfg.width as u128;
        let kv_width = cfg.kv_heads as u128 * cfg.head_dim as u128;
        let row_bytes = 2 * kv_width * self.scalar_bytes;
        let keys = block.sources.len() as u128;
        let scores = block.score_shape.into_iter().map(|extent| extent as u128).product::<u128>();
        let visible = block.visible.iter().filter(|&&allowed| allowed).count() as u128;
        self.block_tokens += 1;
        self.legal_pairs += visible * cfg.heads as u128;
        self.score_slots += scores;
        let projection = width * (2 * width + 2 * kv_width + 3 * cfg.ff as u128);
        let rotation = (cfg.heads + cfg.kv_heads) as u128 * (cfg.head_dim as u128).pow(2);
        let attention = scores * 2 * cfg.head_dim as u128;
        self.projection_macs += projection;
        self.rotation_macs += rotation;
        self.attention_macs += attention;
        self.cache_read_bytes += (keys - 1) * row_bytes;
        self.score_scratch_bytes = self.score_scratch_bytes.max(scores * self.scalar_bytes);
        self.kv_scratch_bytes = self.kv_scratch_bytes.max(keys * row_bytes);
        if provisional {
            self.provisional_blocks += 1;
            self.provisional_macs += projection + rotation + attention;
            self.provisional_rotation_macs += rotation;
            self.provisional_kv_bytes += row_bytes;
            self.provisional_residual_bytes += width * self.scalar_bytes;
        }
    }

    pub(super) fn observe_compression(&mut self, width: usize, bottleneck: usize) {
        self.compressions += 1;
        self.validation_readbacks += 1;
        self.compression_bytes = self.scalar_bytes * bottleneck as u128;
        self.feedback_macs += width as u128 * bottleneck as u128;
    }

    pub(super) fn observe_expansion(&mut self, width: usize, bottleneck: usize) {
        self.expansions += 1;
        self.validation_readbacks += 1;
        self.feedback_macs += width as u128 * bottleneck as u128;
        self.injection_bytes = self.scalar_bytes * width as u128;
    }

    pub(super) fn finish(&mut self, cfg: &LoopConfig, previous: usize, final_blocks: usize) {
        self.readouts = 1;
        self.readout_macs = cfg.width as u128 * cfg.vocab as u128;
        self.cache_write_bytes = final_blocks as u128
            * 2
            * cfg.kv_heads as u128
            * cfg.head_dim as u128
            * self.scalar_bytes;
        let retained = (previous + 1).min(cfg.window.unwrap_or(usize::MAX));
        self.retained_kv_bytes = retained as u128 * self.cache_write_bytes;
    }
}
