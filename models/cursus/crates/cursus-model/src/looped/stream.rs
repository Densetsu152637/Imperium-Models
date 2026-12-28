use burn::tensor::Tensor;

use crate::cache::build_mask;
use crate::layers::Rope;

use super::block::DenseBlock;
use super::{CachedToken, Depth, KvRow, LoopError, LoopLm, LoopState, RowPass, Schedule};

/// One logical block application and the K/V rows consumed by its attention.
#[derive(Clone, Debug)]
pub struct BlockTrace {
    /// Residual stream after this block.
    pub activation: Tensor<3>,
    /// K/V written at the current position and depth.
    pub row: KvRow,
    /// Exact ordered sources passed to attention, ending with the current row.
    pub sources: Vec<KvRow>,
    /// Visibility for each source. False marks a masked score slot.
    pub visible: Vec<bool>,
    /// Grouped score shape `[batch, KV heads, query heads per KV group, keys]`.
    pub score_shape: [usize; 4],
}

/// Trace of a token consumed by the decoder.
#[derive(Debug)]
pub struct TokenTrace {
    /// Next-token logits from the selected readout pass and tail, `[1, 1, vocab]`.
    pub logits: Tensor<3>,
    /// Normalized hidden state before the tied head.
    pub hidden: Tensor<3>,
    /// Input block, all executed middle passes, then the output block.
    pub blocks: Vec<BlockTrace>,
    /// The chosen readout and executed depth.
    pub schedule: Schedule,
}

/// A token stopped at an intermediate middle depth, with its frozen committed prefix.
#[derive(Clone, Debug)]
pub struct DepthFork {
    prefix: LoopState,
    lead: BlockTrace,
    middle: Vec<BlockTrace>,
}

impl DepthFork {
    /// Absolute position of the staged token.
    pub fn position(&self) -> usize {
        self.prefix.position()
    }

    /// Number of staged middle applications.
    pub fn depth(&self) -> usize {
        self.middle.len()
    }

    /// Returns the immutable trace of this token up to the current depth.
    pub fn traces(&self) -> impl Iterator<Item = &BlockTrace> {
        std::iter::once(&self.lead).chain(&self.middle)
    }
}

impl LoopLm {
    /// Stages a token through `depth` middle passes without writing to the committed state.
    pub fn stage(
        &self,
        state: &LoopState,
        token: usize,
        depth: usize,
    ) -> Result<DepthFork, LoopError> {
        state.check_model(self)?;
        state.check_room(1)?;
        self.config.check_token(token)?;
        self.check_depth(depth, 1)?;
        state.check_reads()?;
        let rope = self.rope(state.position(), 1, state.device());
        let input = self.embed(&[token], state.device());
        let lead = self.stream_block(&self.lead, Depth::Lead, input, state, &rope);
        let mut fork = DepthFork { prefix: state.fork(), lead, middle: Vec::new() };
        self.extend(&mut fork, depth, &rope);
        Ok(fork)
    }

    /// Extends a fork from its current depth. The original staged token remains reusable.
    pub fn advance(&self, fork: &DepthFork, depth: usize) -> Result<DepthFork, LoopError> {
        fork.prefix.check_model(self)?;
        self.check_depth(depth, fork.depth())?;
        let mut branch = fork.clone();
        let rope = self.rope(branch.position(), 1, branch.prefix.device());
        self.extend(&mut branch, depth, &rope);
        Ok(branch)
    }

    /// Runs the tail at the selected readout and commits each staged row in the returned branch.
    pub fn finish(
        &self,
        fork: DepthFork,
        readout: usize,
    ) -> Result<(LoopState, TokenTrace), LoopError> {
        fork.prefix.check_model(self)?;
        let schedule = Schedule { readout, executed: fork.depth() };
        schedule.validate(&self.config)?;
        let DepthFork { mut prefix, lead, middle } = fork;
        let rope = self.rope(prefix.position(), 1, prefix.device());
        let input = middle[readout - 1].activation.clone();
        let tail = self.stream_block(&self.tail, Depth::Tail { readout }, input, &prefix, &rope);
        let (hidden, logits) = self.readout(tail.activation.clone());
        prefix.commit(CachedToken {
            schedule,
            lead: lead.row.clone(),
            middle: middle.iter().map(|block| block.row.clone()).collect(),
            tail: tail.row.clone(),
        });
        let blocks = std::iter::once(lead).chain(middle).chain(std::iter::once(tail)).collect();
        Ok((prefix, TokenTrace { logits, hidden, blocks, schedule }))
    }

    /// Processes one token at a fixed schedule. Errors leave the cache intact.
    pub fn step(
        &self,
        state: &mut LoopState,
        token: usize,
        schedule: Schedule,
    ) -> Result<TokenTrace, LoopError> {
        schedule.validate(&self.config)?;
        let staged = self.stage(state, token, schedule.executed)?;
        let (committed, trace) = self.finish(staged, schedule.readout)?;
        *state = committed;
        Ok(trace)
    }

    /// Processes a chunk using the same token-ordered streaming semantics as `step`.
    pub fn prefill(
        &self,
        state: &mut LoopState,
        tokens: &[usize],
        schedule: Schedule,
    ) -> Result<Vec<TokenTrace>, LoopError> {
        state.check_model(self)?;
        state.check_room(tokens.len())?;
        schedule.validate(&self.config)?;
        for &token in tokens {
            self.config.check_token(token)?;
        }
        tokens.iter().map(|&token| self.step(state, token, schedule)).collect()
    }

    fn check_depth(&self, depth: usize, minimum: usize) -> Result<(), LoopError> {
        if depth < minimum || depth > self.config.middle_passes {
            return Err(LoopError::Schedule(Schedule { readout: minimum, executed: depth }));
        }
        Ok(())
    }

    fn extend(&self, fork: &mut DepthFork, depth: usize, rope: &Rope) {
        for pass in fork.depth() + 1..=depth {
            let input = fork.middle.last().unwrap_or(&fork.lead).activation.clone();
            let block = self.middle(pass);
            let trace = self.stream_block(block, Depth::Middle(pass), input, &fork.prefix, rope);
            fork.middle.push(trace);
        }
    }

    pub(super) fn stream_block(
        &self,
        block: &DenseBlock,
        depth: Depth,
        input: Tensor<3>,
        prefix: &LoopState,
        rope: &Rope,
    ) -> BlockTrace {
        self.stream_block_for_pass(block, depth, input, prefix, rope, RowPass::Final)
    }

    pub(super) fn stream_block_for_pass(
        &self,
        block: &DenseBlock,
        depth: Depth,
        input: Tensor<3>,
        prefix: &LoopState,
        rope: &Rope,
        pass: RowPass,
    ) -> BlockTrace {
        let projection = block.project(&input, rope);
        let row =
            prefix.row_for_pass(depth, projection.key.clone(), projection.value.clone(), pass);
        let sources: Vec<_> = prefix
            .tokens()
            .iter()
            .map(|token| token.source(depth).clone())
            .chain(std::iter::once(row.clone()))
            .collect();
        let key = Tensor::cat(sources.iter().map(|source| source.key.clone()).collect(), 2);
        let value = Tensor::cat(sources.iter().map(|source| source.value.clone()).collect(), 2);
        let positions: Vec<_> = sources.iter().map(|source| source.tag.position as i32).collect();
        let position = prefix.position();
        let mask = build_mask(prefix.device(), &[position as i32], &positions, self.config.window);
        let visible = sources
            .iter()
            .map(|source| position - source.tag.position < self.config.window.unwrap_or(usize::MAX))
            .collect();
        let [batch, heads, slots, _] = key.dims();
        let score_shape = [batch, heads, self.config.heads / heads, slots];
        let activation = block.apply(input, projection, key, value, Some(mask));
        BlockTrace { activation, row, sources, visible, score_shape }
    }
}
