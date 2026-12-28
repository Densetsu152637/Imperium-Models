use std::sync::Arc;

use burn::tensor::Tensor;

use crate::cache::build_mask;
use crate::layers::Rope;

use super::super::block::DenseBlock;
use super::super::{
    BlockTrace, CachedToken, Depth, LoopError, LoopState, StateSnapshot, TokenTrace,
};
use super::mixer::{InputMixer, payload_bytes};
use super::{DepthMix, InputUse, MixWork};

/// Request-local K/V state bound to one depth-mix arm.
#[derive(Clone, Debug)]
pub struct MixState {
    owner: Arc<()>,
    inner: LoopState,
}

/// Opaque K/V snapshot for the same arm and request lineage.
#[derive(Clone, Debug)]
pub struct MixSnapshot {
    owner: Arc<()>,
    inner: StateSnapshot,
}

/// One token's actual attention rows and the depth mixer that supplied them.
#[derive(Debug)]
pub struct MixToken {
    /// Ordinary fixed-depth trace, using the selected K/V input.
    pub output: TokenTrace,
    /// Selected and available layer inputs, ordered from lead to tail.
    pub inputs: Vec<InputUse>,
    /// Additional mixer operations and transient source payload.
    pub mix: MixWork,
}

impl MixState {
    /// Next absolute position in the request.
    pub fn position(&self) -> usize {
        self.inner.position()
    }

    /// Retained K/V tensor payload, excluding traces, snapshots and allocator overhead.
    pub fn retained_kv_bytes(&self) -> u128 {
        self.inner
            .tokens()
            .iter()
            .flat_map(|token| {
                std::iter::once(&token.lead)
                    .chain(&token.middle)
                    .chain(std::iter::once(&token.tail))
            })
            .map(|row| payload_bytes(&row.key) + payload_bytes(&row.value))
            .sum()
    }

    /// Persistent raw mixer-source payload in bytes. Only projected K/V survives a token.
    pub fn retained_source_bytes(&self) -> u128 {
        0
    }

    /// Captures the complete retained K/V rows for this lineage.
    pub fn snapshot(&self) -> MixSnapshot {
        MixSnapshot { owner: Arc::clone(&self.owner), inner: self.inner.snapshot() }
    }

    /// Internal read-only access for exact serial control comparisons.
    pub(crate) fn tokens(&self) -> &std::collections::VecDeque<CachedToken> {
        self.inner.tokens()
    }

    /// Restores same-lineage rows. A failure preserves position and payload.
    pub fn restore(&mut self, snapshot: &MixSnapshot) -> Result<(), LoopError> {
        if !Arc::ptr_eq(&self.owner, &snapshot.owner) {
            return Err(LoopError::ForeignState);
        }
        self.inner.restore(&snapshot.inner)
    }

    /// Clears the request and invalidates its snapshots, even if the label is reused.
    pub fn reset(&mut self, request: u64) {
        self.inner.reset(request);
    }
}

impl DepthMix<'_> {
    /// Creates an empty request bounded by the supplied absolute position limit.
    pub fn new_state(&self, request: u64, max_positions: usize) -> Result<MixState, LoopError> {
        let inner = self.model.new_segment_state(request, 0, max_positions)?;
        Ok(MixState { owner: Arc::clone(&self.owner), inner })
    }

    /// Starts a bounded arm segment with checked read provenance.
    pub fn new_segment_state(
        &self,
        request: u64,
        segment: usize,
        max_positions: usize,
    ) -> Result<MixState, LoopError> {
        let inner = self.model.new_segment_state(request, segment, max_positions)?;
        Ok(MixState { owner: Arc::clone(&self.owner), inner })
    }

    /// Executes and commits one token. Validation errors leave the state intact.
    pub fn step(&self, state: &mut MixState, token: usize) -> Result<MixToken, LoopError> {
        self.prefill_bounds(state, &[token])?;
        self.commit_token(state, token)
    }

    /// Runs a token-ordered chunk, validating the whole chunk before any writes.
    pub fn prefill(
        &self,
        state: &mut MixState,
        tokens: &[usize],
    ) -> Result<Vec<MixToken>, LoopError> {
        self.prefill_bounds(state, tokens)?;
        state.inner.check_reads()?;
        tokens.iter().map(|&token| self.commit_token(state, token)).collect()
    }

    fn prefill_bounds(&self, state: &MixState, tokens: &[usize]) -> Result<(), LoopError> {
        if !Arc::ptr_eq(&state.owner, &self.owner) {
            return Err(LoopError::ForeignState);
        }
        state.inner.check_model(self.model)?;
        state.inner.check_room(tokens.len())?;
        self.check_tokens(tokens)
    }

    fn commit_token(&self, state: &mut MixState, token: usize) -> Result<MixToken, LoopError> {
        let prefix = &mut state.inner;
        prefix.check_reads()?;
        let schedule = self.model.config().full_schedule();
        let count = schedule.executed + 2;
        let rope = self.model.rope(prefix.position(), 1, prefix.device());
        let mut residual = self.model.embed(&[token], prefix.device());
        let mut mixer = self.mixer(count);
        let mut blocks = Vec::with_capacity(count);
        for (depth, block) in self.blocks() {
            let trace = self.stream_block(block, depth, residual, prefix, &rope, &mut mixer);
            residual = trace.activation.clone();
            blocks.push(trace);
        }
        let (hidden, logits) = self.model.readout(residual);
        prefix.commit(CachedToken {
            schedule,
            lead: blocks[0].row.clone(),
            middle: blocks[1..count - 1].iter().map(|block| block.row.clone()).collect(),
            tail: blocks[count - 1].row.clone(),
        });
        let (inputs, mix) = mixer.finish();
        let output = TokenTrace { logits, hidden, blocks, schedule };
        Ok(MixToken { output, inputs, mix })
    }

    fn stream_block(
        &self,
        block: &DenseBlock,
        depth: Depth,
        input: Tensor<3>,
        prefix: &LoopState,
        rope: &Rope,
        mixer: &mut InputMixer,
    ) -> BlockTrace {
        let config = self.model.config();
        let (query, key, value) = mixer.project(block, &input, rope, config);
        let row = prefix.row(depth, key, value);
        let sources: Vec<_> = prefix
            .tokens()
            .iter()
            .map(|token| token.source(depth).clone())
            .chain(std::iter::once(row.clone()))
            .collect();
        let key = Tensor::cat(sources.iter().map(|source| source.key.clone()).collect(), 2);
        let value = Tensor::cat(sources.iter().map(|source| source.value.clone()).collect(), 2);
        let position = prefix.position();
        let positions: Vec<_> = sources.iter().map(|source| source.tag.position as i32).collect();
        let mask = build_mask(prefix.device(), &[position as i32], &positions, config.window);
        let visible = sources
            .iter()
            .map(|source| position - source.tag.position < config.window.unwrap_or(usize::MAX))
            .collect();
        let [batch, heads, slots, _] = key.dims();
        let score_shape = [batch, heads, config.heads / heads, slots];
        let activation = block.apply(input, query, key, value, Some(mask));
        BlockTrace { activation, row, sources, visible, score_shape }
    }
}
