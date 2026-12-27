//! Device bytes of everything alive while requests are answered.
//!
//! Every logical depth is priced for itself, also where depths apply the same weights: tied
//! weights store different keys and values at each depth. Sums saturate, so an absurd shape
//! is refused as too large instead of wrapping.

use crate::looped::{Depth, LoopConfig};

use super::{ContextError, Coverage, NOMINAL_DEVICE_BYTES};

/// One compressed summary for every `span` positions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Summary {
    /// Positions per summary. Zero is refused.
    pub span: u64,
    /// Bytes of one summary.
    pub bytes: u64,
}

/// State stored at one logical depth, in bytes per position unless said otherwise.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DepthState {
    /// The logical application that owns this state.
    pub depth: Depth,
    /// Raw keys.
    pub key_bytes: u64,
    /// Raw values.
    pub value_bytes: u64,
    /// Quantisation scales of the raw rows.
    pub scale_bytes: u64,
    /// Raw rows kept. None keeps every position.
    pub window: Option<u64>,
    /// Sparse index entries, one per position of the whole request.
    pub index_bytes: u64,
    /// Summaries over the whole request.
    pub summary: Option<Summary>,
    /// Compressed state of each position the window has evicted.
    pub latent_bytes: u64,
    /// Recurrent state, a fixed size in total.
    pub recurrent_bytes: u64,
}

impl DepthState {
    /// Dense rows: keys and values only.
    pub fn dense(depth: Depth, key_value_bytes: u64, window: Option<u64>) -> Self {
        Self {
            depth,
            key_bytes: key_value_bytes,
            value_bytes: key_value_bytes,
            scale_bytes: 0,
            window,
            index_bytes: 0,
            summary: None,
            latent_bytes: 0,
            recurrent_bytes: 0,
        }
    }

    fn keeps_evicted(&self, positions: u64) -> bool {
        self.window.is_none_or(|window| window >= positions)
            || self.latent_bytes > 0
            || self.recurrent_bytes > 0
            || self.summary.is_some_and(|summary| summary.bytes > 0)
    }
}

/// The per-request state of one model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateLayout {
    /// One entry per logical depth, in application order.
    pub depths: Vec<DepthState>,
    /// Fed-back state held per request, such as a delayed summary or a correction pass.
    pub feedback_bytes: u64,
    /// Output head scratch per request (one logit row).
    pub head_bytes: u64,
    /// Each ledger line is rounded up to a multiple of this. Allocators that round every
    /// stored tensor need more, which this layout does not model.
    pub alignment: u64,
}

/// What a line of the ledger pays for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Item {
    Keys,
    Values,
    Scales,
    Index,
    Summaries,
    Latents,
    Recurrent,
    Branches,
    Feedback,
    Head,
    Driver,
    Reserve,
    Weights,
    ActiveExperts,
    StagedExperts,
    Workspace,
    Staging,
}

/// One allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Line {
    pub item: Item,
    /// Index of the request that owns it, for per-request state.
    pub request: Option<usize>,
    /// Logical depth, for per-depth state.
    pub depth: Option<Depth>,
    pub bytes: u64,
}

impl StateLayout {
    /// The layout of the dense decoder's caches, without quantisation.
    pub fn dense(config: &LoopConfig, item_bytes: u64) -> Self {
        let row = (config.kv_heads as u64)
            .saturating_mul(config.head_dim as u64)
            .saturating_mul(item_bytes);
        let window = config.window.map(|window| window as u64);
        let passes = config.middle_passes;
        let depths = std::iter::once(Depth::Lead)
            .chain((1..=passes).map(Depth::Middle))
            .chain(std::iter::once(Depth::Tail { readout: passes }))
            .map(|depth| DepthState::dense(depth, row, window))
            .collect();
        Self {
            depths,
            feedback_bytes: 0,
            head_bytes: (config.vocab as u64).saturating_mul(item_bytes),
            alignment: 1,
        }
    }

    /// State of one request after `positions` positions, plus its branches. Each entry of
    /// `branches` is the number of rows that branch holds apart from the shared prefix; a
    /// branch with none still has its own recurrent and fed-back state.
    pub fn lines(&self, request: usize, positions: u64, branches: &[u64]) -> Vec<Line> {
        let align = self.alignment.max(1);
        let mut lines = Vec::new();
        let mut push = |item, depth, bytes: u64| {
            if bytes > 0 {
                let bytes = bytes.div_ceil(align).saturating_mul(align);
                lines.push(Line { item, request: Some(request), depth, bytes });
            }
        };
        for state in &self.depths {
            let depth = Some(state.depth);
            let rows = state.window.map_or(positions, |window| positions.min(window));
            push(Item::Keys, depth, rows.saturating_mul(state.key_bytes));
            push(Item::Values, depth, rows.saturating_mul(state.value_bytes));
            push(Item::Scales, depth, rows.saturating_mul(state.scale_bytes));
            push(Item::Index, depth, positions.saturating_mul(state.index_bytes));
            if let Some(Summary { span, bytes }) = state.summary {
                push(Item::Summaries, depth, positions.div_ceil(span.max(1)).saturating_mul(bytes));
            }
            push(Item::Latents, depth, (positions - rows).saturating_mul(state.latent_bytes));
            push(Item::Recurrent, depth, state.recurrent_bytes);
            // A branch copies the rows it writes, summaries over them and the recurrent state.
            let row = [state.key_bytes, state.value_bytes, state.scale_bytes, state.index_bytes]
                .into_iter()
                .fold(state.latent_bytes, u64::saturating_add);
            for &private in branches {
                let summaries = state.summary.map_or(0, |Summary { span, bytes }| {
                    private.div_ceil(span.max(1)).saturating_mul(bytes)
                });
                let copied = private.saturating_mul(row).saturating_add(summaries);
                push(Item::Branches, depth, copied.saturating_add(state.recurrent_bytes));
            }
        }
        push(Item::Feedback, None, self.feedback_bytes);
        for _ in branches {
            push(Item::Branches, None, self.feedback_bytes);
        }
        push(Item::Head, None, self.head_bytes);
        lines
    }

    fn check(&self, positions: u64) -> Result<(), ContextError> {
        if self.depths.iter().any(|state| state.summary.is_some_and(|summary| summary.span == 0)) {
            return Err(ContextError::Contract("empty summary span"));
        }
        if !self.depths.iter().any(|state| state.keeps_evicted(positions)) {
            return Err(ContextError::Uncovered);
        }
        Ok(())
    }
}

/// Everything on the card that no single request owns.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Card {
    /// Bytes measured as available on the actual card. None projects against the nominal size.
    pub measured_bytes: Option<u64>,
    pub driver_bytes: u64,
    pub reserve_bytes: u64,
    /// Always-resident parameters, including embedding and head.
    pub weight_bytes: u64,
    pub active_expert_bytes: u64,
    pub staged_expert_bytes: u64,
    pub workspace_bytes: u64,
    /// Transfer buffers and in-flight copies.
    pub staging_bytes: u64,
}

impl Card {
    fn lines(&self) -> impl Iterator<Item = Line> {
        [
            (Item::Driver, self.driver_bytes),
            (Item::Reserve, self.reserve_bytes),
            (Item::Weights, self.weight_bytes),
            (Item::ActiveExperts, self.active_expert_bytes),
            (Item::StagedExperts, self.staged_expert_bytes),
            (Item::Workspace, self.workspace_bytes),
            (Item::Staging, self.staging_bytes),
        ]
        .into_iter()
        .map(|(item, bytes)| Line { item, request: None, depth: None, bytes })
    }
}

/// What is held in local backing storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OffloadKind {
    ColdExpert,
    /// Keys, values, summaries or anything else that represents a request. Always refused.
    NativeState,
}

/// Bytes held off the card.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Offload {
    pub kind: OffloadKind,
    pub bytes: u64,
}

/// One of the requests resident at the same time.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RequestShape {
    /// The admitted input and answer allowance.
    pub coverage: Coverage,
    /// One entry per branch snapshot: the rows it holds apart from the shared prefix.
    pub branches: Vec<u64>,
}

/// A layout that fits, priced at the end of every answer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Admission {
    layout: StateLayout,
    card: Card,
    requests: Vec<RequestShape>,
    /// Allocations at full answer length.
    pub lines: Vec<Line>,
    /// Sum of `lines`.
    pub required_bytes: u64,
    /// The measured bytes, never above the nominal card.
    pub capacity_bytes: u64,
    /// False for a projection, which establishes accounting and nothing about the card.
    pub measured: bool,
    /// Cold expert bytes in local backing storage.
    pub offloaded_bytes: u64,
    /// Whether the cold experts would fit on the card too.
    pub fully_resident: bool,
}

impl Admission {
    /// Fits the whole input, the whole answer and every simultaneous request at once. There
    /// is no partial fit: a refusal never suggests a shorter prompt.
    pub fn new(
        layout: &StateLayout,
        card: Card,
        requests: &[RequestShape],
        offloads: &[Offload],
    ) -> Result<Self, ContextError> {
        let longest = requests.iter().map(|request| {
            request.coverage.input_tokens().saturating_add(request.coverage.answer_tokens())
        });
        layout.check(longest.max().unwrap_or(0))?;
        if requests.is_empty() {
            return Err(ContextError::Contract("no request"));
        }
        if offloads.iter().any(|offload| offload.kind != OffloadKind::ColdExpert) {
            return Err(ContextError::OffDeviceState);
        }
        let offloaded_bytes =
            offloads.iter().fold(0_u64, |sum, offload| sum.saturating_add(offload.bytes));
        let capacity_bytes =
            card.measured_bytes.unwrap_or(NOMINAL_DEVICE_BYTES).min(NOMINAL_DEVICE_BYTES);
        let lines = price(layout, card, requests, u64::MAX);
        let required_bytes = total(&lines);
        if required_bytes > capacity_bytes {
            let largest = lines.iter().max_by_key(|line| line.bytes).and_then(|line| line.depth);
            return Err(ContextError::NoFit {
                required: required_bytes,
                capacity: capacity_bytes,
                largest,
            });
        }
        Ok(Self {
            layout: layout.clone(),
            card,
            requests: requests.to_vec(),
            lines,
            required_bytes,
            capacity_bytes,
            measured: card.measured_bytes.is_some(),
            offloaded_bytes,
            fully_resident: required_bytes.saturating_add(offloaded_bytes) <= capacity_bytes,
        })
    }

    /// Bytes once every request has produced `generated` answer positions (capped at its
    /// allowance).
    pub fn bytes_at(&self, generated: u64) -> u64 {
        total(&price(&self.layout, self.card, &self.requests, generated))
    }
}

fn price(layout: &StateLayout, card: Card, requests: &[RequestShape], generated: u64) -> Vec<Line> {
    let mut lines: Vec<Line> = card.lines().collect();
    for (index, request) in requests.iter().enumerate() {
        let coverage = request.coverage;
        let answer = generated.min(coverage.answer_tokens());
        let positions = coverage.input_tokens().saturating_add(answer);
        lines.extend(layout.lines(index, positions, &request.branches));
    }
    lines
}

fn total(lines: &[Line]) -> u64 {
    lines.iter().fold(0, |sum, line| sum.saturating_add(line.bytes))
}
