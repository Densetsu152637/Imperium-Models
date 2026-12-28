use std::time::Instant;

use burn::tensor::Tensor;

use crate::halting::{HaltingArm, HaltingState, Route};
use crate::looped::depth_mix::{DepthMix, MixState};
use crate::looped::feedback::{Feedback, FeedbackState};
use crate::looped::{LoopLm, LoopState, Schedule, TokenTrace};

use super::{Error, StepWork};

pub(super) struct Readout {
    pub(super) token: TokenTrace,
    pub(super) halting: Option<Route>,
}

/// An immutable serial decoder and its selected research arm.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum Target<'a> {
    /// Fixed streaming schedule on the original decoder.
    Loop {
        /// Target model with the current weights and configuration.
        model: &'a LoopLm,
        /// Readout and executed passes for each token.
        schedule: Schedule,
    },
    /// Frozen adaptive or fixed halting policy.
    Halting(&'a HaltingArm<'a>),
    /// Delayed feedback or single correction.
    Feedback(&'a Feedback<'a>),
    /// Depth-mixed streaming decoder.
    DepthMix(&'a DepthMix<'a>),
}

/// The real request-local state of a selected target arm.
#[non_exhaustive]
pub enum DecoderState {
    /// Fixed schedule cache.
    Loop(LoopState),
    /// Adaptive or fixed halting cache.
    Halting(HaltingState),
    /// Feedback cache and sidecar, stored out of line.
    Feedback(Box<FeedbackState>),
    /// Depth-mixed cache.
    DepthMix(MixState),
}

impl Target<'_> {
    pub(super) fn new_state(&self, request: u64, limit: usize) -> Result<DecoderState, Error> {
        match self {
            Self::Loop { model, .. } => Ok(DecoderState::Loop(model.new_state(request, limit)?)),
            Self::Halting(arm) => Ok(DecoderState::Halting(arm.new_state(request, limit)?)),
            Self::Feedback(arm) => {
                Ok(DecoderState::Feedback(Box::new(arm.new_state(request, limit)?)))
            }
            Self::DepthMix(arm) => Ok(DecoderState::DepthMix(arm.new_state(request, limit)?)),
        }
    }

    pub(super) fn step(&self, state: &mut DecoderState, token: usize) -> Result<Readout, Error> {
        self.step_inner(state, token, None)
    }

    pub(super) fn step_metered(
        &self,
        state: &mut DecoderState,
        token: usize,
        work: &mut StepWork,
    ) -> Result<Readout, Error> {
        work.attempted += 1;
        let start = Instant::now();
        let result = self.step_inner(state, token, Some(&mut *work));
        work.unknown_calls += usize::from(result.is_err());
        work.elapsed += start.elapsed();
        result
    }

    fn step_inner(
        &self,
        state: &mut DecoderState,
        token: usize,
        work: Option<&mut StepWork>,
    ) -> Result<Readout, Error> {
        let trace = match (self, state) {
            (Self::Loop { model, schedule }, DecoderState::Loop(state)) => {
                let trace = model.step(state, token, *schedule)?;
                if let Some(work) = work {
                    work.record(trace.blocks.len(), 1);
                }
                trace
            }
            (Self::Halting(arm), DecoderState::Halting(state)) => {
                let trace = arm.step(state, token)?;
                if let Some(work) = work {
                    work.record(trace.work.block_tokens, 1);
                    work.halting_gates += trace.work.gate_evaluations;
                }
                return Ok(Readout { token: trace.token, halting: Some(trace.route) });
            }
            (Self::Feedback(arm), DecoderState::Feedback(state)) => {
                let trace = arm.step(state, token)?;
                if let Some(work) = work {
                    work.record(trace.work.block_tokens, trace.work.readouts);
                    work.feedback_projections += trace.work.compressions + trace.work.expansions;
                }
                trace.trace
            }
            (Self::DepthMix(arm), DecoderState::DepthMix(state)) => {
                let trace = arm.step(state, token)?;
                if let Some(work) = work {
                    work.record(trace.output.blocks.len(), 1);
                    work.extra_qkv_rows += trace.mix.extra_qkv_rows;
                    work.mix_blend_ops += trace.mix.mix_element_ops;
                    work.mix_gate_mean_ops += trace.mix.gate_mean_ops;
                    work.mix_gate_sigmoids += trace.mix.gate_sigmoids;
                }
                trace.output
            }
            _ => return Err(Error::WrongTarget),
        };
        Ok(Readout { token: trace, halting: None })
    }
}

impl DecoderState {
    /// The next absolute decoder position, independent of cache rollover.
    pub fn position(&self) -> usize {
        match self {
            Self::Loop(state) => state.position(),
            Self::Halting(state) => state.position(),
            Self::Feedback(state) => state.position(),
            Self::DepthMix(state) => state.position(),
        }
    }

    pub(super) fn fork(&self) -> Self {
        match self {
            Self::Loop(state) => Self::Loop(state.fork()),
            Self::Halting(state) => Self::Halting(state.fork()),
            Self::Feedback(state) => Self::Feedback(Box::new(state.fork())),
            Self::DepthMix(state) => Self::DepthMix(state.clone()),
        }
    }
}

pub(super) fn read_logits(logits: Tensor<3>) -> Result<Box<[f32]>, Error> {
    let [batch, rows, vocab] = logits.dims();
    if batch != 1 || rows != 1 || vocab == 0 {
        return Err(Error::ScoreRow);
    }
    let values =
        logits.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|_| Error::ScoreRow)?;
    if values.len() != vocab || values.iter().any(|value| !value.is_finite()) {
        return Err(Error::ScoreRow);
    }
    Ok(values.into_boxed_slice())
}
