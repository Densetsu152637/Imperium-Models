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

/// Execution phase of the row. Only final rows may join a retained prefix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowPass {
    Final,
    Provisional,
}

/// Exact source for a cache or sidecar read. The epoch is an opaque request-lineage receipt.
#[derive(Clone, Debug)]
pub struct ReadOrigin {
    pub tag: RowTag,
    pub segment: Option<usize>,
    pub pass: RowPass,
    epoch: Arc<()>,
    issuance: Option<Arc<()>>,
}

impl ReadOrigin {
    /// Requires all address components and the same live epoch.
    pub fn matches(&self, other: &Self) -> bool {
        self.tag == other.tag
            && self.segment == other.segment
            && self.pass == other.pass
            && Arc::ptr_eq(&self.epoch, &other.epoch)
            && match (&self.issuance, &other.issuance) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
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
    segment: Option<usize>,
    pass: RowPass,
    issuance: Option<Arc<()>>,
}

impl KvRow {
    /// Returns this row's exact immutable lineage receipt.
    pub fn origin(&self) -> ReadOrigin {
        ReadOrigin {
            tag: self.tag,
            segment: self.segment,
            pass: self.pass,
            epoch: Arc::clone(&self.lineage),
            issuance: self.issuance.clone(),
        }
    }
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

/// Independent record of every row actually issued into a committed token slot.
#[derive(Clone, Debug)]
struct SlotReceipts(Vec<Arc<()>>);

impl SlotReceipts {
    fn issued(token: &CachedToken) -> Self {
        Self(token.ordered_rows().filter_map(|row| row.issuance.clone()).collect())
    }

    fn validates(&self, token: &CachedToken) -> bool {
        self.0.len() == token.middle.len() + 2
            && self.0.iter().zip(token.ordered_rows()).all(|(expected, row)| {
                row.issuance.as_ref().is_some_and(|actual| Arc::ptr_eq(actual, expected))
            })
    }
}

/// Complete cache contents for a request and an absolute position.
#[derive(Clone, Debug)]
pub struct StateSnapshot {
    lineage: Arc<()>,
    position: usize,
    tokens: Option<VecDeque<CachedToken>>,
    receipts: Option<VecDeque<SlotReceipts>>,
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
        self.receipts = None;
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
    segment: Option<usize>,
    limit: usize,
    position: usize,
    tokens: VecDeque<CachedToken>,
    receipts: Option<VecDeque<SlotReceipts>>,
}

impl LoopLm {
    /// Starts an empty request with a bound on absolute positions.
    pub fn new_state(&self, request: u64, max_positions: usize) -> Result<LoopState, LoopError> {
        LoopState::new(&self.config, &self.identity, request, max_positions, || {
            let weight = self.embedding_weight();
            (weight.device(), weight.dtype())
        })
    }

    /// Starts an arm request with an explicit segment and checked cache reads.
    pub fn new_segment_state(
        &self,
        request: u64,
        segment: usize,
        max_positions: usize,
    ) -> Result<LoopState, LoopError> {
        let mut state = self.new_state(request, max_positions)?;
        state.segment = Some(segment);
        state.receipts = Some(VecDeque::new());
        Ok(state)
    }
}

impl LoopState {
    pub(super) fn new(
        config: &LoopConfig,
        model: &Arc<()>,
        request: u64,
        max_positions: usize,
        placement: impl FnOnce() -> (Device, DType),
    ) -> Result<Self, LoopError> {
        if max_positions == 0 || max_positions > i32::MAX as usize {
            return Err(LoopError::Bounds);
        }
        let (device, dtype) = placement();
        Ok(Self {
            config: config.clone(),
            device,
            dtype,
            model: Arc::clone(model),
            lineage: Arc::new(()),
            request,
            segment: None,
            limit: max_positions,
            position: 0,
            tokens: VecDeque::new(),
            receipts: None,
        })
    }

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
        #[cfg(test)]
        super::stream::observations::fork();
        self.clone()
    }

    /// Captures all retained rows, including rows that future streaming writes may evict.
    pub fn snapshot(&self) -> StateSnapshot {
        StateSnapshot {
            lineage: Arc::clone(&self.lineage),
            position: self.position,
            tokens: Some(self.tokens.clone()),
            receipts: self.receipts.clone(),
        }
    }

    /// Restores a complete snapshot from this request's lineage. Errors leave the branch intact.
    pub fn restore(&mut self, snapshot: &StateSnapshot) -> Result<(), LoopError> {
        if !Arc::ptr_eq(&self.lineage, &snapshot.lineage) {
            return Err(LoopError::ForeignState);
        }
        let tokens = snapshot.tokens.as_ref().ok_or(LoopError::PositionOnly)?;
        self.validate_prefix(snapshot.position, tokens, snapshot.receipts.as_ref())?;
        self.tokens = tokens.clone();
        self.receipts = snapshot.receipts.clone();
        self.position = snapshot.position;
        Ok(())
    }

    /// Starts a distinct request, invalidating earlier snapshots for this branch.
    pub fn reset(&mut self, request: u64) {
        self.lineage = Arc::new(());
        self.request = request;
        self.position = 0;
        self.tokens.clear();
        if let Some(receipts) = &mut self.receipts {
            receipts.clear();
        }
    }

    /// Verifies that every retained position and layer belongs to this live arm segment.
    pub(crate) fn check_reads(&self) -> Result<(), LoopError> {
        if self.segment.is_none() {
            return Ok(());
        }
        self.validate_prefix(self.position, &self.tokens, self.receipts.as_ref())
    }

    fn validate_prefix(
        &self,
        position: usize,
        tokens: &VecDeque<CachedToken>,
        receipts: Option<&VecDeque<SlotReceipts>>,
    ) -> Result<(), LoopError> {
        let retained = position.min(self.config.window.unwrap_or(self.limit));
        if position > self.limit
            || tokens.len() != retained
            || receipts.map(VecDeque::len) != self.segment.map(|_| retained)
        {
            return Err(LoopError::CacheRows(position));
        }
        for (index, token) in tokens.iter().enumerate() {
            let slot = position - retained + index;
            self.validate_token(slot, token)?;
            if receipts.is_some_and(|rows| !rows[index].validates(token)) {
                return Err(LoopError::CacheRows(slot));
            }
        }
        Ok(())
    }

    fn validate_token(&self, position: usize, token: &CachedToken) -> Result<(), LoopError> {
        token.schedule.validate(&self.config).map_err(|_| LoopError::CacheRows(position))?;
        if token.middle.len() != token.schedule.executed {
            return Err(LoopError::CacheRows(position));
        }
        self.validate_row(&token.lead, position, Depth::Lead, RowPass::Final)?;
        for (index, row) in token.middle.iter().enumerate() {
            self.validate_row(row, position, Depth::Middle(index + 1), RowPass::Final)?;
        }
        self.validate_row(
            &token.tail,
            position,
            Depth::Tail { readout: token.schedule.readout },
            RowPass::Final,
        )
    }

    pub(super) fn check_pending(&self, token: &CachedToken) -> Result<(), LoopError> {
        self.validate_token(self.position, token)
    }

    pub(super) fn check_application(
        &self,
        row: &KvRow,
        depth: Depth,
        pass: RowPass,
    ) -> Result<(), LoopError> {
        self.validate_row(row, self.position, depth, pass)
    }

    fn validate_row(
        &self,
        row: &KvRow,
        position: usize,
        depth: Depth,
        pass: RowPass,
    ) -> Result<(), LoopError> {
        let expected_tag = RowTag { request: self.request, position, depth };
        let shape = [1, self.config.kv_heads, 1, self.config.head_dim];
        if row.tag != expected_tag
            || row.segment != self.segment
            || row.pass != pass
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
        self.check_placement(&model.identity, &weight.device(), weight.dtype())
    }

    pub(super) fn check_placement(
        &self,
        model: &Arc<()>,
        device: &Device,
        dtype: DType,
    ) -> Result<(), LoopError> {
        if !Arc::ptr_eq(&self.model, model) || &self.device != device || self.dtype != dtype {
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
        self.row_for_pass(depth, key, value, RowPass::Final)
    }

    pub(super) fn row_for_pass(
        &self,
        depth: Depth,
        key: Tensor<4>,
        value: Tensor<4>,
        pass: RowPass,
    ) -> KvRow {
        KvRow {
            tag: RowTag { request: self.request, position: self.position, depth },
            key,
            value,
            lineage: Arc::clone(&self.lineage),
            segment: self.segment,
            pass,
            issuance: self.segment.map(|_| Arc::new(())),
        }
    }

    pub(super) fn commit(&mut self, token: CachedToken) {
        let evict = self.config.window == Some(self.tokens.len());
        if evict {
            self.tokens.pop_front();
        }
        if let Some(receipts) = &mut self.receipts {
            if evict {
                receipts.pop_front();
            }
            receipts.push_back(SlotReceipts::issued(&token));
        }
        self.tokens.push_back(token);
        self.position += 1;
    }
}

#[cfg(test)]
#[path = "state_tests.rs"]
mod tests;

impl CachedToken {
    fn ordered_rows(&self) -> impl Iterator<Item = &KvRow> {
        std::iter::once(&self.lead).chain(&self.middle).chain([&self.tail])
    }

    pub(super) fn source(&self, depth: Depth) -> &KvRow {
        match depth {
            Depth::Lead => &self.lead,
            Depth::Middle(pass) => &self.middle[pass.min(self.middle.len()) - 1],
            Depth::Tail { .. } => &self.tail,
        }
    }
}

#[cfg(test)]
mod scoped_read_tests {
    use super::*;

    #[test]
    fn scoped_sources_refuse_all_six_mismatches_before_attention() {
        let device = Device::flex();
        let cfg = LoopConfig {
            vocab: 7,
            width: 4,
            heads: 2,
            kv_heads: 1,
            head_dim: 2,
            ff: 6,
            middle_passes: 2,
            middle_weights: super::super::MiddleWeights::Shared,
            window: Some(3),
            rope_base: 10_000.0,
            rope_scale: 1.0,
            norm_eps: 1e-6,
        };
        let model = LoopLm::new(cfg.clone(), &device).unwrap();
        let mut original = model.new_segment_state(4, 0, 8).unwrap();
        model.step(&mut original, 2, cfg.full_schedule()).unwrap();
        assert!(model.stage(&original, 3, 2).is_ok());

        for fault in 0..7 {
            let mut corrupt = original.fork();
            let first = corrupt.tokens.front_mut().unwrap();
            let row = &mut first.middle[0];
            match fault {
                0 => row.tag.request += 1,
                1 => row.lineage = Arc::new(()),
                2 => row.segment = Some(2),
                3 => row.tag.position += 1,
                4 => row.tag.depth = Depth::Middle(2),
                5 => row.pass = RowPass::Provisional,
                6 => {
                    first.middle.pop();
                }
                _ => unreachable!(),
            }
            assert!(matches!(model.stage(&corrupt, 3, 2), Err(LoopError::CacheRows(0))));
            assert_eq!(corrupt.position(), 1);
        }

        let mut sibling = original.fork();
        model.step(&mut original, 3, cfg.full_schedule()).unwrap();
        model.step(&mut sibling, 3, cfg.full_schedule()).unwrap();
        let left = original.tokens().back().unwrap().tail.origin();
        let right = sibling.tokens().back().unwrap().tail.origin();
        assert_eq!(left.tag, right.tag);
        assert!(!left.matches(&right), "equal addresses from separate branch writes");
        let sibling_row = sibling.tokens().back().unwrap().tail.clone();
        let mut bad_snapshot = original.snapshot();
        bad_snapshot.tokens.as_mut().unwrap().back_mut().unwrap().tail = sibling_row.clone();
        assert!(matches!(original.restore(&bad_snapshot), Err(LoopError::CacheRows(1))));
        original.tokens.back_mut().unwrap().tail = sibling_row;
        assert!(matches!(model.stage(&original, 3, 2), Err(LoopError::CacheRows(1))));
    }
}
