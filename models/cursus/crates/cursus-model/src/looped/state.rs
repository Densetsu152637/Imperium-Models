use std::collections::VecDeque;
use std::sync::Arc;

use burn::tensor::{DType, Device, Tensor};

use super::{LoopConfig, LoopError, LoopLm, Schedule};

/// Logical layer that supplied a cached row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Depth {
    /// Input block.
    Lead,
    /// Middle application, numbered from one.
    Middle(usize),
    /// Output block and the middle pass selected as its input.
    Tail { readout: usize },
}

/// Provenance of a projected key and value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RowTag {
    /// Caller-supplied request label.
    pub request: u64,
    /// Absolute position in the request, independent of cache rollover.
    pub position: usize,
    /// Exact logical layer that supplied this row.
    pub depth: Depth,
}

/// One key and value at a logical depth, each shaped `[1, KV heads, 1, head dim]`.
#[derive(Clone, Debug)]
pub struct KvRow {
    /// Provenance of both tensors.
    pub tag: RowTag,
    /// Key after RoPE.
    pub key: Tensor<4>,
    /// Value with no positional rotation.
    pub value: Tensor<4>,
    lineage: Arc<()>,
}

/// Complete committed rows for one token.
#[derive(Clone, Debug)]
pub struct CachedToken {
    /// Readout and executed depth used for this token.
    pub schedule: Schedule,
    /// One row at the input block.
    pub lead: KvRow,
    /// One row per executed middle pass, in depth order.
    pub middle: Vec<KvRow>,
    /// One row at the output block.
    pub tail: KvRow,
}

/// Complete cache contents for a request and an absolute position.
#[derive(Clone, Debug)]
pub struct StateSnapshot {
    lineage: Arc<()>,
    position: usize,
    tokens: Option<VecDeque<CachedToken>>,
}

impl StateSnapshot {
    /// The next absolute position.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Complete retained rows in chronological order, if present.
    ///
    /// The captured payload can only be borrowed immutably.
    ///
    /// ```compile_fail
    /// use cursus_model::looped::{KvRow, StateSnapshot};
    /// fn substitute(snapshot: &mut StateSnapshot, replacement: KvRow) {
    ///     snapshot.tokens().unwrap()[0].middle[0].value = replacement.value;
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use cursus_model::looped::{KvRow, StateSnapshot};
    /// fn substitute(snapshot: &mut StateSnapshot, replacement: KvRow) {
    ///     snapshot.tokens_mut().unwrap()[0].middle[0].value = replacement.value;
    /// }
    /// ```
    pub fn tokens(&self) -> Option<&VecDeque<CachedToken>> {
        self.tokens.as_ref()
    }

    /// Borrows the depth marker for one captured middle row, identified by position and
    /// its one-based pass index. Restore validates this marker against the row's slot.
    pub fn middle_depth_tag_mut(&mut self, position: usize, pass: usize) -> Option<&mut Depth> {
        self.tokens
            .as_mut()?
            .iter_mut()
            .find(|token| token.lead.tag.position == position)?
            .middle
            .get_mut(pass.checked_sub(1)?)
            .map(|row| &mut row.tag.depth)
    }

    /// Preserves the position for reporting while discarding the rows needed for restore.
    pub fn position_only(mut self) -> Self {
        self.tokens = None;
        self
    }
}

/// Request-local cache with independent branch contents.
#[derive(Clone, Debug)]
pub struct LoopState {
    config: LoopConfig,
    device: Device,
    dtype: DType,
    model: Arc<()>,
    lineage: Arc<()>,
    request: u64,
    limit: usize,
    position: usize,
    tokens: VecDeque<CachedToken>,
}

impl LoopLm {
    /// Starts an empty request with a bound on absolute positions.
    pub fn new_state(&self, request: u64, max_positions: usize) -> Result<LoopState, LoopError> {
        if max_positions == 0 || max_positions > i32::MAX as usize {
            return Err(LoopError::Bounds);
        }
        let weight = self.embedding_weight();
        Ok(LoopState {
            config: self.config.clone(),
            device: weight.device(),
            dtype: weight.dtype(),
            model: Arc::clone(&self.identity),
            lineage: Arc::new(()),
            request,
            limit: max_positions,
            position: 0,
            tokens: VecDeque::new(),
        })
    }
}

impl LoopState {
    /// The next absolute position.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Current request label.
    pub fn request(&self) -> u64 {
        self.request
    }

    /// Retained tokens, ordered by their absolute positions.
    pub fn tokens(&self) -> &VecDeque<CachedToken> {
        &self.tokens
    }

    /// Duplicates the branch. Row tensors are immutable and may share storage until replaced.
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Captures all retained rows, including rows that future streaming writes may evict.
    pub fn snapshot(&self) -> StateSnapshot {
        StateSnapshot {
            lineage: Arc::clone(&self.lineage),
            position: self.position,
            tokens: Some(self.tokens.clone()),
        }
    }

    /// Restores a complete snapshot from this request's lineage. Errors leave the branch intact.
    pub fn restore(&mut self, snapshot: &StateSnapshot) -> Result<(), LoopError> {
        if !Arc::ptr_eq(&self.lineage, &snapshot.lineage) {
            return Err(LoopError::ForeignState);
        }
        let tokens = snapshot.tokens.as_ref().ok_or(LoopError::PositionOnly)?;
        let retained = snapshot.position.min(self.config.window.unwrap_or(self.limit));
        if snapshot.position > self.limit || tokens.len() != retained {
            return Err(LoopError::CacheRows(snapshot.position));
        }
        let start = snapshot.position - retained;
        for (position, token) in (start..snapshot.position).zip(tokens) {
            self.validate_token(position, token)?;
        }
        self.tokens = tokens.clone();
        self.position = snapshot.position;
        Ok(())
    }

    /// Starts a distinct request, invalidating earlier snapshots for this branch.
    pub fn reset(&mut self, request: u64) {
        self.lineage = Arc::new(());
        self.request = request;
        self.position = 0;
        self.tokens.clear();
    }

    fn validate_token(&self, position: usize, token: &CachedToken) -> Result<(), LoopError> {
        token.schedule.validate(&self.config).map_err(|_| LoopError::CacheRows(position))?;
        if token.middle.len() != token.schedule.executed {
            return Err(LoopError::CacheRows(position));
        }
        self.validate_row(&token.lead, position, Depth::Lead)?;
        for (index, row) in token.middle.iter().enumerate() {
            self.validate_row(row, position, Depth::Middle(index + 1))?;
        }
        self.validate_row(&token.tail, position, Depth::Tail { readout: token.schedule.readout })
    }

    fn validate_row(&self, row: &KvRow, position: usize, depth: Depth) -> Result<(), LoopError> {
        let expected_tag = RowTag { request: self.request, position, depth };
        let shape = [1, self.config.kv_heads, 1, self.config.head_dim];
        if row.tag != expected_tag
            || !Arc::ptr_eq(&row.lineage, &self.lineage)
            || [&row.key, &row.value].into_iter().any(|tensor| {
                tensor.dims() != shape
                    || tensor.device() != self.device
                    || tensor.dtype() != self.dtype
            })
        {
            return Err(LoopError::CacheRows(position));
        }
        Ok(())
    }

    pub(super) fn check_model(&self, model: &LoopLm) -> Result<(), LoopError> {
        let weight = model.embedding_weight();
        if !Arc::ptr_eq(&self.model, &model.identity)
            || self.device != weight.device()
            || self.dtype != weight.dtype()
        {
            return Err(LoopError::ForeignState);
        }
        Ok(())
    }

    pub(super) fn check_room(&self, tokens: usize) -> Result<(), LoopError> {
        if tokens > self.limit - self.position {
            return Err(LoopError::Bounds);
        }
        Ok(())
    }

    pub(super) fn device(&self) -> &Device {
        &self.device
    }

    pub(super) fn row(&self, depth: Depth, key: Tensor<4>, value: Tensor<4>) -> KvRow {
        KvRow {
            tag: RowTag { request: self.request, position: self.position, depth },
            key,
            value,
            lineage: Arc::clone(&self.lineage),
        }
    }

    pub(super) fn commit(&mut self, token: CachedToken) {
        if self.config.window == Some(self.tokens.len()) {
            self.tokens.pop_front();
        }
        self.tokens.push_back(token);
        self.position += 1;
    }
}

#[cfg(test)]
#[path = "state_tests.rs"]
mod tests;

impl CachedToken {
    pub(super) fn source(&self, depth: Depth) -> &KvRow {
        match depth {
            Depth::Lead => &self.lead,
            Depth::Middle(pass) => &self.middle[pass.min(self.middle.len()) - 1],
            Depth::Tail { .. } => &self.tail,
        }
    }
}
