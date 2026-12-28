use std::sync::atomic::AtomicBool;

use burn::tensor::Tensor;

use crate::looped::LoopError;

use super::health::PrimaryOwned;
use super::worker::{Job, Ticket};
use super::{OffloadError, OffloadLm, OffloadState, SplitExecution, check_cancel};

impl OffloadLm {
    /// Consume a token, optionally returning its ordered host F32 next-token logits.
    /// Cancellation or a recoverable error leaves this token uncommitted.
    pub fn step(
        &mut self,
        state: &mut OffloadState,
        token: usize,
        project: bool,
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<f32>>, OffloadError> {
        self.check_state(state)?;
        check_cancel(cancel)?;
        state.inner.check_room(1)?;
        self.primary.config.check_token(token)?;
        let ticket = self.ticket(state)?;
        let result = self.consume(state, token, ticket, project, cancel);
        self.worker_stopped |= matches!(&result, Err(OffloadError::WorkerStopped));
        if self.worker_stopped || self.health.check().is_err() {
            drop(self.worker.take());
        }
        result
    }

    /// Consume a chunk, projecting only the last row. An empty chunk returns no logits.
    /// On an error, earlier successfully committed tokens in the chunk remain available.
    pub fn prefill(
        &mut self,
        state: &mut OffloadState,
        tokens: &[usize],
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<f32>>, OffloadError> {
        self.check_state(state)?;
        check_cancel(cancel)?;
        state.inner.check_room(tokens.len())?;
        for &token in tokens {
            self.primary.config.check_token(token)?;
        }
        let Some((&last, prefix)) = tokens.split_last() else {
            return Ok(None);
        };
        #[cfg(not(test))]
        let project_prefix = false;
        #[cfg(test)]
        let project_prefix = negative_control("split_prefill_controls");
        for &token in prefix {
            self.step(state, token, project_prefix, cancel)?;
        }
        self.step(state, last, true, cancel)
    }

    fn consume(
        &mut self,
        state: &mut OffloadState,
        token: usize,
        ticket: Ticket,
        project: bool,
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<f32>>, OffloadError> {
        let input = self.embedding(token, ticket, cancel)?;
        // Keep all staged tensors and committed prefix handles live through the last sync.
        let health = self.health.clone();
        let input = PrimaryOwned::new(input, &health);
        if let Err(error) = self
            .primary
            .check_row_tensor(&input, self.layout.width, self.layout.dtype.into())
            .and_then(|()| check_cancel(cancel))
        {
            health.sync(&self.primary.device)?;
            return Err(error);
        }
        #[cfg(test)]
        if negative_control("split_borrowed_prefix") {
            drop(state.inner.fork());
        }
        let staged = health.run(|| {
            Ok(self.primary.layers().borrow_token(&state.inner, input.clone(), self.schedule))
        })?;
        let staged = PrimaryOwned::new(staged, &health);
        let scores = if project {
            check_cancel(cancel).and_then(|()| {
                let hidden = health.run(|| Ok(self.primary.norm.forward(staged.1.clone())))?;
                self.score(PrimaryOwned::new(hidden, &health), ticket, cancel).map(Some)
            })
        } else {
            Ok(None)
        };
        if let Err(unavailable) = health.check() {
            return Err(match scores {
                Err(error @ (OffloadError::DeviceLost(_) | OffloadError::PrimaryPanicked(_))) => {
                    error
                }
                _ => unavailable,
            });
        }
        health.sync(&self.primary.device)?;
        let scores = scores?;
        if state.position() != ticket.position
            || state.request() != ticket.request
            || staged.0.schedule != ticket.schedule
            || self.schedule != ticket.schedule
        {
            return Err(LoopError::ForeignState.into());
        }
        state.inner.check_pending(&staged.0)?;
        check_cancel(cancel)?;
        let (committed, _) = staged.into_inner();
        state.inner.commit(committed);
        self.stats.committed_tokens = self.stats.committed_tokens.saturating_add(1);
        Ok(scores)
    }

    fn score(
        &mut self,
        hidden: PrimaryOwned<Tensor<3>>,
        ticket: Ticket,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, OffloadError> {
        let Some(execution) = self.layout.execution else {
            return self.primary_scores(&hidden);
        };
        #[cfg(test)]
        let execution = if negative_control("split_overlap_and_recovery") {
            SplitExecution::Serial
        } else {
            execution
        };
        let host = self.primary.hidden_to_host(&hidden, self.layout, &self.health)?;
        self.stats.hidden_downloads = self.stats.hidden_downloads.saturating_add(1);
        check_cancel(cancel)?;
        let serial = if execution == SplitExecution::Serial {
            Some(self.primary_scores(&hidden)?)
        } else {
            None
        };
        check_cancel(cancel)?;
        self.worker
            .as_mut()
            .ok_or(OffloadError::WorkerStopped)?
            .begin(ticket, Job::Project(host))?;
        let left = match serial {
            Some(left) => Ok(left),
            None => self.primary_scores(&hidden),
        };
        // Once submitted, always take the one outstanding CPU reply before returning,
        // including if primary readback failed or the caller has cancelled.
        let right =
            self.worker.as_mut().ok_or(OffloadError::WorkerStopped)?.finish(&mut self.stats);
        if matches!(right, Err(OffloadError::WorkerStopped)) {
            self.worker_stopped = true;
        }
        let (left, right) = match (left, right) {
            (Err(error @ (OffloadError::DeviceLost(_) | OffloadError::PrimaryPanicked(_))), _) => {
                return Err(error);
            }
            (_, Err(OffloadError::WorkerStopped)) => return Err(OffloadError::WorkerStopped),
            (left, right) => (left?, right?),
        };
        check_cancel(cancel)?;
        let mut logits = Vec::with_capacity(self.layout.vocab);
        logits.extend(left);
        #[cfg(test)]
        let right = right.into_iter().skip(usize::from(negative_control("split_logits_and_state")));
        logits.extend(right);
        self.stats.joins = self.stats.joins.saturating_add(1);
        Ok(logits)
    }

    fn primary_scores(&mut self, hidden: &Tensor<3>) -> Result<Vec<f32>, OffloadError> {
        self.primary.project(
            hidden,
            self.layout,
            &self.health,
            &mut self.stats,
            #[cfg(test)]
            &self.hooks,
        )
    }
}

#[cfg(test)]
pub(super) fn negative_control(test_name: &str) -> bool {
    std::thread::current().name().and_then(|name| name.rsplit("::").next()) == Some(test_name)
}
