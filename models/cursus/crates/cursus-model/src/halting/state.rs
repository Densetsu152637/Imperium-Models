use std::sync::Arc;

use crate::looped::{CachedToken, Depth, LoopError, LoopState, StateSnapshot};

/// Request-local state bound to one halting arm and reset generation.
#[derive(Clone, Debug)]
pub struct HaltingState {
    pub(super) owner: Arc<()>,
    pub(super) cache: LoopState,
    pub(super) limit: usize,
}

impl HaltingState {
    /// The next absolute position, including positions no longer retained.
    pub fn position(&self) -> usize {
        self.cache.position()
    }

    /// Request label for the cached row tags.
    pub fn request(&self) -> u64 {
        self.cache.request()
    }

    /// Retained token schedules and read-only rows in chronological order.
    pub fn tokens(&self) -> &std::collections::VecDeque<CachedToken> {
        self.cache.tokens()
    }

    /// Creates an independent branch with shared immutable row payloads.
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Captures complete retained rows for a later rollback.
    pub fn snapshot(&self) -> HaltingSnapshot {
        HaltingSnapshot { owner: Arc::clone(&self.owner), cache: self.cache.snapshot() }
    }

    /// Restores a complete snapshot from this arm and request generation.
    ///
    /// A foreign, stale, incomplete or corrupt snapshot returns an error without mutation.
    pub fn restore(&mut self, snapshot: &HaltingSnapshot) -> Result<(), LoopError> {
        if !Arc::ptr_eq(&self.owner, &snapshot.owner) {
            return Err(LoopError::ForeignState);
        }
        self.cache.restore(&snapshot.cache)
    }

    /// Clears the cache and invalidates snapshots on this branch, even if the label is reused.
    pub fn reset(&mut self, request: u64) {
        self.cache.reset(request);
    }
}

/// Complete immutable cache payload with an editable marker for restore tests.
#[derive(Clone, Debug)]
pub struct HaltingSnapshot {
    owner: Arc<()>,
    cache: StateSnapshot,
}

impl HaltingSnapshot {
    /// Discards the rows to leave only the captured position. Such snapshots cannot be restored.
    pub fn position_only(mut self) -> Self {
        self.cache = self.cache.position_only();
        self
    }

    /// Selects a retained middle-row marker by absolute position and one-based pass index.
    ///
    /// Returns no marker for a missing or evicted row. Restore rejects inconsistent markers.
    pub fn middle_depth_tag_mut(&mut self, position: usize, pass: usize) -> Option<&mut Depth> {
        self.cache.middle_depth_tag_mut(position, pass)
    }
}
