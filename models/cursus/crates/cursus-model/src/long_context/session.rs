//! One request fed to the dense decoder in chunks, with every position checked.

use crate::looped::{LoopLm, LoopState, Schedule, StateSnapshot, TokenTrace};

use super::contract::check_next;
use super::{ContextError, PositionRule};

/// Request state of the full-depth dense decoder. The caller states where each chunk starts,
/// so lost or repeated input is refused before it reaches the cache.
#[derive(Clone, Debug)]
pub struct NativeSession<'m> {
    model: &'m LoopLm,
    state: LoopState,
    schedule: Schedule,
    limit: u64,
}

impl<'m> NativeSession<'m> {
    /// Starts an empty request of at most `max_positions` input and answer positions, which
    /// the model's positional rule must cover.
    pub fn new(model: &'m LoopLm, request: u64, max_positions: u64) -> Result<Self, ContextError> {
        PositionRule::of(model.config()).check(max_positions)?;
        let limit = usize::try_from(max_positions)
            .map_err(|_| ContextError::Contract("capacity overflow"))?;
        let state = model.new_state(request, limit)?;
        let schedule = model.config().full_schedule();
        Ok(Self { model, state, schedule, limit: max_positions })
    }

    /// The next free position.
    pub fn position(&self) -> u64 {
        self.state.position() as u64
    }

    /// The retained rows.
    pub fn state(&self) -> &LoopState {
        &self.state
    }

    /// Consumes a chunk that starts at `start`. A refused chunk leaves the state unchanged.
    pub fn feed(&mut self, start: u64, tokens: &[usize]) -> Result<Vec<TokenTrace>, ContextError> {
        check_next(self.position(), start)?;
        let end = start.saturating_add(tokens.len() as u64);
        if end > self.limit {
            return Err(ContextError::OverLimit { limit: self.limit, got: end });
        }
        Ok(self.model.prefill(&mut self.state, tokens, self.schedule)?)
    }

    /// Captures the request before speculative work.
    pub fn snapshot(&self) -> StateSnapshot {
        self.state.snapshot()
    }

    /// Rolls back to a snapshot of this request.
    pub fn restore(&mut self, snapshot: &StateSnapshot) -> Result<(), ContextError> {
        Ok(self.state.restore(snapshot)?)
    }

    /// Starts another request at position zero and invalidates earlier snapshots.
    pub fn reset(&mut self, request: u64) {
        self.state.reset(request);
    }
}
