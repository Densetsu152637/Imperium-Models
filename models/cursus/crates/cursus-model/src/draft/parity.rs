use std::collections::VecDeque;
use std::mem::discriminant;

use burn::tensor::Tensor;

use crate::looped::{CachedToken, KvRow};
use crate::verification::{DecoderState, Prefix, Slot};

/// The first boundary at which a result diverged from the serial target.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, thiserror::Error)]
pub enum ParityError {
    /// An output ID differs.
    #[error("serial output ID differs")]
    Output,
    /// State implementations differ even if their current K/V rows match.
    #[error("decoder state kind differs")]
    StateKind,
    /// Position, route, legal set, stop, or committed draw counter differs.
    #[error("committed prefix metadata differs")]
    Metadata,
    /// The next-token score or normalized hidden data differs.
    #[error("committed readout differs")]
    Readout,
    /// Retained K/V order, tags or exact tensor bytes differ.
    #[error("committed K/V rows differ")]
    Cache,
    /// A feedback summary is missing or differs in provenance or exact tensor bytes.
    #[error("committed feedback summary differs")]
    Summary,
}

pub(super) fn compare_slots(got: &Slot<'_>, want: &Slot<'_>) -> Result<(), ParityError> {
    if got.request() != want.request() || got.sampling() != want.sampling() {
        return Err(ParityError::Metadata);
    }
    compare_prefixes(got.prefix(), want.prefix())
}

pub(super) fn compare_prefixes(got: Prefix<'_>, want: Prefix<'_>) -> Result<(), ParityError> {
    if discriminant(got.state) != discriminant(want.state) {
        return Err(ParityError::StateKind);
    }
    if got.state.position() != want.state.position()
        || got.schedule != want.schedule
        || got.halting != want.halting
        || got.legal != want.legal
        || got.terminal != want.terminal
    {
        return Err(ParityError::Metadata);
    }
    if !same_data(got.hidden, want.hidden)
        || !got
            .logits
            .iter()
            .map(|value| value.to_bits())
            .eq(want.logits.iter().map(|value| value.to_bits()))
    {
        return Err(ParityError::Readout);
    }
    if let (DecoderState::Feedback(got), DecoderState::Feedback(want)) = (got.state, want.state) {
        match (got.summary_payload(), want.summary_payload()) {
            (None, None) => {}
            (Some((a, left)), Some((b, right))) if a == b && same_data(left, right) => {}
            _ => return Err(ParityError::Summary),
        }
    }
    let left = cache(got.state);
    let right = cache(want.state);
    if left.len() != right.len() || !left.iter().zip(right).all(|(a, b)| same_token(a, b)) {
        return Err(ParityError::Cache);
    }
    Ok(())
}

fn cache(state: &DecoderState) -> &VecDeque<CachedToken> {
    match state {
        DecoderState::Loop(state) => state.tokens(),
        DecoderState::Halting(state) => state.tokens(),
        DecoderState::Feedback(state) => state.tokens(),
        DecoderState::DepthMix(state) => state.tokens(),
    }
}

fn same_token(left: &CachedToken, right: &CachedToken) -> bool {
    left.schedule == right.schedule
        && left.middle.len() == right.middle.len()
        && same_row(&left.lead, &right.lead)
        && left.middle.iter().zip(&right.middle).all(|(a, b)| same_row(a, b))
        && same_row(&left.tail, &right.tail)
}

fn same_row(left: &KvRow, right: &KvRow) -> bool {
    left.tag == right.tag
        && same_data(&left.key, &right.key)
        && same_data(&left.value, &right.value)
}

fn same_data<const D: usize>(left: &Tensor<D>, right: &Tensor<D>) -> bool {
    matches!(
        (left.clone().try_into_data(), right.clone().try_into_data()),
        (Ok(a), Ok(b)) if a == b
    )
}
