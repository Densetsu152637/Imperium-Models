use std::collections::VecDeque;
use std::sync::Arc;

use burn::tensor::Tensor;

use super::super::{CachedToken, LoopState, ReadOrigin, RowTag, StateSnapshot};
use super::FeedbackError;

#[derive(Clone)]
pub(super) struct DelayedSummary {
    pub(super) source: RowTag,
    pub(super) origin: ReadOrigin,
    pub(super) value: Tensor<3>,
}

/// Complete feedback and attention state for one independently writable branch.
pub struct FeedbackState {
    pub(super) owner: Arc<()>,
    pub(super) revision: Arc<()>,
    pub(super) prefix: LoopState,
    summary: Option<DelayedSummary>,
    delayed_width: Option<usize>,
}

/// Immutable snapshot of the committed rows and delayed sidecar.
#[derive(Clone)]
pub struct FeedbackSnapshot {
    owner: Arc<()>,
    prefix: StateSnapshot,
    summary: Option<DelayedSummary>,
}

impl FeedbackSnapshot {
    /// The next position to consume after restoration.
    pub fn position(&self) -> usize {
        self.prefix.position()
    }
}

impl FeedbackState {
    pub(super) fn new(owner: Arc<()>, prefix: LoopState, delayed_width: Option<usize>) -> Self {
        Self { owner, prefix, revision: Arc::new(()), summary: None, delayed_width }
    }

    /// The next absolute position.
    pub fn position(&self) -> usize {
        self.prefix.position()
    }

    /// The caller's request label.
    pub fn request(&self) -> u64 {
        self.prefix.request()
    }

    /// Retained final rows in chronological order.
    pub fn tokens(&self) -> &VecDeque<CachedToken> {
        self.prefix.tokens()
    }

    /// Clones the committed prefix within its request lineage, with its own staging revision.
    pub fn fork(&self) -> Self {
        Self {
            owner: Arc::clone(&self.owner),
            revision: Arc::new(()),
            prefix: self.prefix.fork(),
            summary: self.summary.clone(),
            delayed_width: self.delayed_width,
        }
    }

    /// Captures the complete current prefix, including rows that may later roll out of view.
    pub fn snapshot(&self) -> FeedbackSnapshot {
        FeedbackSnapshot {
            owner: Arc::clone(&self.owner),
            prefix: self.prefix.snapshot(),
            summary: self.summary.clone(),
        }
    }

    /// Restores within a request lineage. A rejected restore preserves the current branch.
    pub fn restore(&mut self, snapshot: &FeedbackSnapshot) -> Result<(), FeedbackError> {
        if !Arc::ptr_eq(&self.owner, &snapshot.owner) {
            return Err(FeedbackError::ForeignState);
        }
        let mut restored = self.prefix.fork();
        restored.restore(&snapshot.prefix)?;
        check_summary(&restored, self.delayed_width, snapshot.summary.as_ref())?;
        self.prefix = restored;
        self.summary = snapshot.summary.clone();
        self.revision = Arc::new(());
        Ok(())
    }

    /// Resets the segment, invalidating stages and snapshots for this branch.
    pub fn reset(&mut self, request: u64) {
        self.prefix.reset(request);
        self.summary = None;
        self.revision = Arc::new(());
    }

    /// Internal read-only access for exact serial control comparisons.
    pub(crate) fn summary_payload(&self) -> Option<(RowTag, &Tensor<3>)> {
        self.summary.as_ref().map(|summary| (summary.source, &summary.value))
    }

    pub(super) fn previous(&self) -> Result<Option<&DelayedSummary>, FeedbackError> {
        check_summary(&self.prefix, self.delayed_width, self.summary.as_ref())?;
        Ok(self.summary.as_ref())
    }

    pub(super) fn commit(&mut self, token: CachedToken, summary: Option<DelayedSummary>) {
        self.prefix.commit(token);
        self.summary = summary;
        self.revision = Arc::new(());
    }
}

fn check_summary(
    prefix: &LoopState,
    delayed_width: Option<usize>,
    summary: Option<&DelayedSummary>,
) -> Result<(), FeedbackError> {
    match (delayed_width, prefix.tokens().back(), summary) {
        (None, _, None) | (Some(_), None, None) => Ok(()),
        (Some(width), Some(previous), Some(summary))
            if summary.source == previous.tail.tag
                && summary.origin.matches(&previous.tail.origin())
                && summary.source.position.checked_add(1) == Some(prefix.position())
                && summary.value.dims() == [1, 1, width]
                && summary.value.device() == *prefix.device()
                && summary.value.dtype() == previous.tail.key.dtype() =>
        {
            Ok(())
        }
        _ => Err(FeedbackError::Summary(prefix.position())),
    }
}

#[cfg(test)]
mod tests;
