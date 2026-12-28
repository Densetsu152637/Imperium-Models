use std::sync::Arc;

use burn::tensor::Tensor;

use crate::layers::Rope;

use super::super::{BlockTrace, CachedToken, Depth, LoopState, Schedule, TokenTrace};
use super::state::DelayedSummary;
use super::work::TokenWork;
use super::{
    Feedback, FeedbackControl, FeedbackError, FeedbackMode, FeedbackOutput, FeedbackState,
    StagedToken,
};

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
        state.prefix.check_reads()?;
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
                draft.tail.validate(
                    prefix,
                    Depth::Tail { readout: cfg.middle_passes },
                    Pass::Provisional,
                )?;
                let summary = weights.compress(&draft.tail.trace().activation)?;
                work.observe_compression(cfg.width, weights.bottleneck());
                work.observe_expansion(cfg.width, weights.bottleneck());
                Some(weights.expand(summary)?)
            }
        };
        let input = match injection {
            Some(delta) => controlled_input(self.control, stem, delta, &mut work),
            None => stem,
        };
        let final_pass = self.suffix(prefix, &rope, input, Pass::Final, &mut work);
        let tail = final_pass.tail.trace();
        let summary = match &self.mode {
            FeedbackMode::Delayed(weights) => {
                work.sidecar_write_bytes = work.scalar_bytes * weights.bottleneck() as u128;
                work.observe_compression(cfg.width, weights.bottleneck());
                let value = weights.compress(&tail.activation)?;
                Some(DelayedSummary { source: tail.row.tag, origin: tail.row.origin(), value })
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
            let trace = self.model.stream_block_for_pass(
                block,
                Depth::Middle(depth),
                input,
                prefix,
                rope,
                pass.row_pass(),
            );
            work.observe_block(cfg, &trace, provisional);
            input = trace.activation.clone();
            middle.push(Application::record(trace, pass));
        }
        let trace = self.model.stream_block_for_pass(
            &self.model.tail,
            Depth::Tail { readout },
            input,
            prefix,
            rope,
            pass.row_pass(),
        );
        work.observe_block(cfg, &trace, provisional);
        Suffix { middle, tail: Application::record(trace, pass) }
    }
}

fn controlled_input(
    control: Option<FeedbackControl>,
    stem: Tensor<3>,
    injection: Tensor<3>,
    work: &mut TokenWork,
) -> Tensor<3> {
    let Some(control) = control else {
        return stem + injection;
    };
    // Use a rank-one projection of the shallow stem. Its unit direction keeps
    // the primary injection's Euclidean norm, including zero magnitude.
    let [_, _, width] = stem.dims();
    let device = stem.device();
    let squared = injection.clone().square().sum();
    let zero = squared.clone().equal_elem(0.0);
    let norm = squared.mask_fill(zero.clone(), 1.0).sqrt().mask_fill(zero, 0.0).reshape([1, 1, 1]);
    let negative = stem.clone().narrow(2, 0, 1).lower_elem(0.0);
    let direction = Tensor::ones([1, 1, 1], &device).mask_fill(negative, -1.0);
    let zeros = Tensor::zeros([1, 1, width], &device);
    let shallow = Tensor::cat(vec![direction * norm, zeros.clone().narrow(2, 1, width - 1)], 2);
    let zero_injection = injection.clone().detach() * 0.0;
    work.control_element_ops += 3 * width as u128 + 6;
    let used = match control {
        FeedbackControl::Inject => injection,
        FeedbackControl::NormMatchedShallow => shallow,
        FeedbackControl::ZeroInjection => zero_injection,
        FeedbackControl::ComputeAndDiscard => zeros,
    };
    stem + used
}

#[cfg(test)]
mod tests;
