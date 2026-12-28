use std::rc::{Rc, Weak};

use crate::looped::{BlockTrace, Depth, LoopState, RowPass};

use super::super::FeedbackError;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Pass {
    Provisional,
    Final,
}

impl Pass {
    pub(super) fn row_pass(self) -> RowPass {
        match self {
            Self::Provisional => RowPass::Provisional,
            Self::Final => RowPass::Final,
        }
    }
}

/// Owns one immutable trace for this application, including the projected K/V.
///
/// The weak receipt binds the trace allocation to the pass recorded at execution.
/// Receipt checks compare host identities and keep the tracked tensors intact.
pub(super) struct Application {
    pass: Pass,
    trace: Rc<BlockTrace>,
    receipt: Weak<BlockTrace>,
}

impl Application {
    pub(super) fn record(trace: BlockTrace, pass: Pass) -> Self {
        let trace = Rc::new(trace);
        Self { pass, receipt: Rc::downgrade(&trace), trace }
    }

    pub(super) fn trace(&self) -> &BlockTrace {
        &self.trace
    }

    pub(super) fn into_final(
        self,
        prefix: &LoopState,
        depth: Depth,
    ) -> Result<BlockTrace, FeedbackError> {
        self.validate(prefix, depth, Pass::Final)?;
        Ok(Rc::unwrap_or_clone(self.trace))
    }

    pub(super) fn validate(
        &self,
        prefix: &LoopState,
        depth: Depth,
        pass: Pass,
    ) -> Result<(), FeedbackError> {
        if self.pass != pass || !std::ptr::eq(self.receipt.as_ptr(), Rc::as_ptr(&self.trace)) {
            return Err(FeedbackError::RowOrigin(prefix.position()));
        }
        prefix
            .check_application(&self.trace.row, depth, pass.row_pass())
            .map_err(|_| FeedbackError::RowOrigin(prefix.position()))
    }

    #[cfg(test)]
    pub(super) fn substitute_payload(&mut self, stale: &Self, corrupt_key: bool) {
        let mut replacement = self.trace.as_ref().clone();
        if corrupt_key {
            replacement.row.key = stale.trace.row.key.clone();
        } else {
            replacement.row.value = stale.trace.row.value.clone();
        }
        self.trace = Rc::new(replacement);
    }
}
