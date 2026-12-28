use burn::tensor::Tensor;

use crate::cache::build_mask;
use crate::layers::Rope;

use super::block::{DenseBlock, Projection};
use super::model::{middle_block, stream_rope};
use super::{
    CachedToken, Depth, KvRow, LoopConfig, LoopError, LoopLm, LoopState, RowPass, Schedule,
};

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
        Ok(self.stream_layers().stage(state, self.embed(&[token], state.device()), depth))
    }

    /// Extends a fork from its current depth. The original staged token remains reusable.
    pub fn advance(&self, fork: &DepthFork, depth: usize) -> Result<DepthFork, LoopError> {
        fork.prefix.check_model(self)?;
        self.check_depth(depth, fork.depth())?;
        let mut branch = fork.clone();
        let rope = self.rope(branch.position(), 1, branch.prefix.device());
        self.stream_layers().extend(&mut branch, depth, &rope);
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
        let tail = self.stream_layers().tail(&fork, schedule.readout);
        let (hidden, logits) = self.readout(tail.activation.clone());
        let (prefix, blocks) = fork.commit(tail, schedule);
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

    fn stream_layers(&self) -> StreamLayers<'_> {
        StreamLayers {
            config: &self.config,
            lead: &self.lead,
            middle: &self.middle,
            tail: &self.tail,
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
        stream_block(&self.config, block, depth, input, prefix, (rope, pass))
    }
}

pub(super) struct StreamLayers<'a> {
    pub config: &'a LoopConfig,
    pub lead: &'a DenseBlock,
    pub middle: &'a [DenseBlock],
    pub tail: &'a DenseBlock,
}

impl StreamLayers<'_> {
    pub(super) fn borrow_token(
        &self,
        prefix: &LoopState,
        input: Tensor<3>,
        schedule: Schedule,
    ) -> (CachedToken, Tensor<3>) {
        let rope = stream_rope(self.config, prefix.position(), 1, prefix.device());
        let (mut activation, lead) =
            self.borrow_layer(self.lead, Depth::Lead, input, prefix, &rope);
        let mut middle = Vec::with_capacity(schedule.executed);
        let mut selected = None;
        for pass in 1..=schedule.executed {
            let block = middle_block(self.config, self.middle, pass);
            let (next, row) =
                self.borrow_layer(block, Depth::Middle(pass), activation, prefix, &rope);
            middle.push(row);
            if pass == schedule.readout {
                selected = Some(next.clone());
            }
            activation = next;
        }
        let input = selected.expect("validated schedule selects an executed middle pass");
        let (output, tail) = self.borrow_layer(
            self.tail,
            Depth::Tail { readout: schedule.readout },
            input,
            prefix,
            &rope,
        );
        (CachedToken { schedule, lead, middle, tail }, output)
    }

    fn borrow_layer(
        &self,
        block: &DenseBlock,
        depth: Depth,
        input: Tensor<3>,
        prefix: &LoopState,
        rope: &Rope,
    ) -> (Tensor<3>, KvRow) {
        let projection = block.project(&input, rope);
        let row = prefix.row(depth, projection.key.clone(), projection.value.clone());
        let sources = layer_sources(prefix, depth).chain(std::iter::once(&row));
        let (activation, _) =
            apply_stream(self.config, block, (input, projection), prefix, sources);
        (activation, row)
    }

    pub(super) fn stage(&self, state: &LoopState, input: Tensor<3>, depth: usize) -> DepthFork {
        let rope = stream_rope(self.config, state.position(), 1, state.device());
        let lead = stream_block(
            self.config,
            self.lead,
            Depth::Lead,
            input,
            state,
            (&rope, RowPass::Final),
        );
        let mut fork = DepthFork { prefix: state.fork(), lead, middle: Vec::new() };
        self.extend(&mut fork, depth, &rope);
        fork
    }

    fn extend(&self, fork: &mut DepthFork, depth: usize, rope: &Rope) {
        for pass in fork.depth() + 1..=depth {
            let input = fork.middle.last().unwrap_or(&fork.lead).activation.clone();
            let block = middle_block(self.config, self.middle, pass);
            let trace = stream_block(
                self.config,
                block,
                Depth::Middle(pass),
                input,
                &fork.prefix,
                (rope, RowPass::Final),
            );
            fork.middle.push(trace);
        }
    }

    pub(super) fn tail(&self, fork: &DepthFork, readout: usize) -> BlockTrace {
        let prefix = &fork.prefix;
        let rope = stream_rope(self.config, prefix.position(), 1, prefix.device());
        let input = fork.middle[readout - 1].activation.clone();
        stream_block(
            self.config,
            self.tail,
            Depth::Tail { readout },
            input,
            prefix,
            (&rope, RowPass::Final),
        )
    }
}

impl DepthFork {
    pub(super) fn commit(
        self,
        tail: BlockTrace,
        schedule: Schedule,
    ) -> (LoopState, Vec<BlockTrace>) {
        let Self { mut prefix, lead, middle } = self;
        prefix.commit(CachedToken {
            schedule,
            lead: lead.row.clone(),
            middle: middle.iter().map(|block| block.row.clone()).collect(),
            tail: tail.row.clone(),
        });
        let blocks = std::iter::once(lead).chain(middle).chain(std::iter::once(tail)).collect();
        (prefix, blocks)
    }
}

fn stream_block(
    config: &LoopConfig,
    block: &DenseBlock,
    depth: Depth,
    input: Tensor<3>,
    prefix: &LoopState,
    (rope, pass): (&Rope, RowPass),
) -> BlockTrace {
    #[cfg(test)]
    observations::trace();
    let projection = block.project(&input, rope);
    let row = prefix.row_for_pass(depth, projection.key.clone(), projection.value.clone(), pass);
    let sources: Vec<_> =
        layer_sources(prefix, depth).cloned().chain(std::iter::once(row.clone())).collect();
    let visible = sources
        .iter()
        .map(|source| prefix.position() - source.tag.position < config.window.unwrap_or(usize::MAX))
        .collect();
    let (activation, score_shape) =
        apply_stream(config, block, (input, projection), prefix, sources.iter());
    BlockTrace { activation, row, sources, visible, score_shape }
}

fn layer_sources(prefix: &LoopState, depth: Depth) -> impl Iterator<Item = &KvRow> {
    prefix.tokens().iter().map(move |token| token.source(depth))
}

fn apply_stream<'a>(
    config: &LoopConfig,
    block: &DenseBlock,
    (input, projection): (Tensor<3>, Projection),
    prefix: &LoopState,
    sources: impl Iterator<Item = &'a KvRow>,
) -> (Tensor<3>, [usize; 4]) {
    let capacity = prefix.tokens().len() + 1;
    let mut keys = Vec::with_capacity(capacity);
    let mut values = Vec::with_capacity(capacity);
    let mut positions = Vec::with_capacity(capacity);
    for source in sources {
        keys.push(source.key.clone());
        values.push(source.value.clone());
        positions.push(source.tag.position as i32);
    }
    let key = Tensor::cat(keys, 2);
    let value = Tensor::cat(values, 2);
    let mask = build_mask(prefix.device(), &[prefix.position() as i32], &positions, config.window);
    let [batch, heads, slots, _] = key.dims();
    let score_shape = [batch, heads, config.heads / heads, slots];
    (block.apply(input, projection, key, value, Some(mask)), score_shape)
}

#[cfg(test)]
pub(super) mod observations {
    use std::cell::Cell;

    thread_local! {
        static FORKS: Cell<usize> = const { Cell::new(0) };
        static TRACES: Cell<usize> = const { Cell::new(0) };
    }

    pub fn fork() {
        FORKS.set(FORKS.get() + 1);
    }

    pub fn trace() {
        TRACES.set(TRACES.get() + 1);
    }

    pub fn counts() -> (usize, usize) {
        (FORKS.get(), TRACES.get())
    }
}
