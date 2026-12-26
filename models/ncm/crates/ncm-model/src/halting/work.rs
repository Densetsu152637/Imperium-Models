use std::mem::size_of;
use std::time::Duration;

use burn::tensor::Tensor;

use crate::looped::{BlockTrace, CachedToken, KvRow, TokenTrace};

/// Per-token accounting from the executed block traces and resulting cache.
///
/// Bytes are logical tensor payloads. Aliased handles, allocator overhead, transient kernel
/// buffers, autodiff retention and wall-clock time need separate measurement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenWork {
    /// Block applications, including the lead and tail.
    pub block_tokens: usize,
    /// Configured middle passes that never ran.
    pub inactive_middle: usize,
    /// Query-head/key pairs allowed by the window and causality.
    pub visible_pairs: u128,
    /// Score entries evaluated, including masked entries.
    pub score_slots: u128,
    /// New K/V payload committed for this token.
    pub written_kv_bytes: u128,
    /// Total K/V payload retained by this lane after the commit.
    pub retained_kv_bytes: u128,
    /// Largest single attention score tensor by logical payload size.
    pub score_scratch_bytes: u128,
    /// Largest concatenated K/V input to one attention by logical payload size.
    pub kv_scratch_bytes: u128,
    /// Residual bytes held by the entire token trace, including staged extra passes.
    pub trace_activation_bytes: u128,
    /// Gate evaluations for this token, zero or one.
    pub gate_evaluations: usize,
    /// f32 feature bytes read by the gate. Zero when no scoring is attempted.
    pub gate_feature_bytes: u128,
    /// Affine multiply-accumulates of the four gate heads, excluding nonlinearities.
    pub gate_affine_macs: u128,
    /// Elapsed time is left unmeasured by the reference.
    pub elapsed: Option<Duration>,
}

impl TokenWork {
    pub(super) fn observe<'a>(
        trace: &TokenTrace,
        retained: impl Iterator<Item = &'a CachedToken>,
        max_middle: usize,
        probed: bool,
        scored_width: usize,
    ) -> Self {
        let block_tokens = trace.blocks.len();
        let score_shape = |block: &BlockTrace| {
            block.score_shape.iter().map(|&dim| dim as u128).product::<u128>()
        };
        let score_slots = trace.blocks.iter().map(score_shape).sum();
        let visible_pairs = trace
            .blocks
            .iter()
            .map(|block| {
                let [batch, kv, groups, _] = block.score_shape;
                let keys = block.visible.iter().filter(|&&visible| visible).count();
                batch as u128 * kv as u128 * groups as u128 * keys as u128
            })
            .sum();
        let kv_bytes = |row: &KvRow| bytes(&row.key) + bytes(&row.value);
        let written_kv_bytes = trace.blocks.iter().map(|block| kv_bytes(&block.row)).sum();
        let retained_kv_bytes = retained
            .flat_map(|token| {
                std::iter::once(&token.lead).chain(&token.middle).chain([&token.tail])
            })
            .map(kv_bytes)
            .sum();
        let score_scratch_bytes = trace
            .blocks
            .iter()
            .map(|block| score_shape(block) * block.row.key.dtype().size() as u128)
            .max()
            .unwrap_or_default();
        let kv_scratch_bytes = trace
            .blocks
            .iter()
            .map(|block| block.sources.iter().map(kv_bytes).sum::<u128>())
            .max()
            .unwrap_or_default();
        let trace_activation_bytes =
            trace.blocks.iter().map(|block| bytes(&block.activation)).sum();
        Self {
            block_tokens,
            inactive_middle: max_middle + 2 - block_tokens,
            visible_pairs,
            score_slots,
            written_kv_bytes,
            retained_kv_bytes,
            score_scratch_bytes,
            kv_scratch_bytes,
            trace_activation_bytes,
            gate_evaluations: usize::from(probed),
            gate_feature_bytes: scored_width as u128 * size_of::<f32>() as u128,
            gate_affine_macs: scored_width as u128 * 4,
            elapsed: None,
        }
    }
}

fn bytes<const D: usize>(tensor: &Tensor<D>) -> u128 {
    let elements = tensor.dims().into_iter().map(|dim| dim as u128).product::<u128>();
    elements * tensor.dtype().size() as u128
}
