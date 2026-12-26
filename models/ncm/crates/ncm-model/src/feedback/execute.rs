use std::sync::Arc;

use burn::tensor::Tensor;

use crate::layers::Rope;

use super::super::{BlockTrace, CachedToken, Depth, LoopState, Schedule, TokenTrace};
use super::state::DelayedSummary;
use super::work::TokenWork;
use super::{Feedback, FeedbackError, FeedbackMode, FeedbackOutput, FeedbackState, StagedToken};

mod application;

use application::{Application, Pass};

struct Suffix {
    middle: Vec<Application>,
    tail: Application,
}

impl Suffix {
    fn prepare(
        self,
        prefix: &LoopState,
        lead: BlockTrace,
    ) -> Result<(CachedToken, Vec<BlockTrace>), FeedbackError> {
        let readout = self.middle.len();
        let schedule = Schedule { readout, executed: readout };
        let tail = self.tail.into_final(prefix, Depth::Tail { readout })?;
        let mut cached = CachedToken {
            schedule,
            lead: lead.row.clone(),
            middle: Vec::with_capacity(readout),
            tail: tail.row.clone(),
        };
        let mut blocks = Vec::with_capacity(readout + 2);
        blocks.push(lead);
        for (index, application) in self.middle.into_iter().enumerate() {
            let block = application.into_final(prefix, Depth::Middle(index + 1))?;
            cached.middle.push(block.row.clone());
            blocks.push(block);
        }
        blocks.push(tail);
        Ok((cached, blocks))
    }
}

impl Feedback<'_> {
    pub(super) fn evaluate(
        &self,
        state: &FeedbackState,
        token: usize,
    ) -> Result<StagedToken, FeedbackError> {
        let previous = state.previous()?;
        let prefix = &state.prefix;
        let cfg = self.model.config();
        let rope = self.model.rope(prefix.position(), 1, prefix.device());
        let input = self.model.embed(&[token], prefix.device());
        let lead = self.model.stream_block(&self.model.lead, Depth::Lead, input, prefix, &rope);
        let mut work = TokenWork::default();
        work.observe_block(cfg, &lead, false);
        let stem = lead.activation.clone();
        let injection = match &self.mode {
            FeedbackMode::Disabled => None,
            FeedbackMode::Delayed(weights) => previous
                .map(|previous| {
                    work.sidecar_read_bytes = work.scalar_bytes * weights.bottleneck() as u128;
                    work.observe_expansion(cfg.width, weights.bottleneck());
                    weights.expand(previous.value.clone())
                })
                .transpose()?,
            FeedbackMode::SingleCorrection(weights) => {
                let draft = self.suffix(prefix, &rope, stem.clone(), Pass::Provisional, &mut work);
                let summary = weights.compress(&draft.tail.trace().activation)?;
                work.observe_compression(cfg.width, weights.bottleneck());
                work.observe_expansion(cfg.width, weights.bottleneck());
                Some(weights.expand(summary)?)
            }
        };
        let input = match injection {
            Some(delta) => stem + delta,
            None => stem,
        };
        let final_pass = self.suffix(prefix, &rope, input, Pass::Final, &mut work);
        let tail = final_pass.tail.trace();
        let summary = match &self.mode {
            FeedbackMode::Delayed(weights) => {
                work.sidecar_write_bytes = work.scalar_bytes * weights.bottleneck() as u128;
                work.observe_compression(cfg.width, weights.bottleneck());
                let value = weights.compress(&tail.activation)?;
                Some(DelayedSummary { source: tail.row.tag, value })
            }
            FeedbackMode::Disabled | FeedbackMode::SingleCorrection(_) => None,
        };
        let (hidden, logits) = self.model.readout(tail.activation.clone());
        let (cached, blocks) = final_pass.prepare(prefix, lead)?;
        work.finish(cfg, prefix.tokens().len(), blocks.len());
        let trace = TokenTrace { logits, hidden, blocks, schedule: cached.schedule };
        let output = FeedbackOutput { trace, work };
        Ok(StagedToken { expected: Arc::clone(&state.revision), cached, summary, output })
    }

    fn suffix(
        &self,
        prefix: &LoopState,
        rope: &Rope,
        mut input: Tensor<3>,
        pass: Pass,
        work: &mut TokenWork,
    ) -> Suffix {
        let cfg = self.model.config();
        let readout = cfg.middle_passes;
        let provisional = pass == Pass::Provisional;
        let mut middle = Vec::with_capacity(readout);
        for depth in 1..=readout {
            let block = self.model.middle(depth);
            let trace = self.model.stream_block(block, Depth::Middle(depth), input, prefix, rope);
            work.observe_block(cfg, &trace, provisional);
            input = trace.activation.clone();
            middle.push(Application::record(trace, pass));
        }
        let trace =
            self.model.stream_block(&self.model.tail, Depth::Tail { readout }, input, prefix, rope);
        work.observe_block(cfg, &trace, provisional);
        Suffix { middle, tail: Application::record(trace, pass) }
    }
}

#[cfg(test)]
mod tests;
