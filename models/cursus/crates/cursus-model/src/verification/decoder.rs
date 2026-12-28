use burn::tensor::Tensor;

use crate::halting::{HaltingArm, HaltingState, Route};
use crate::looped::depth_mix::{DepthMix, MixState};
use crate::looped::feedback::{Feedback, FeedbackState};
use crate::looped::{LoopLm, LoopState, Schedule, TokenTrace};

use super::Error;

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
        let trace = match (self, state) {
            (Self::Loop { model, schedule }, DecoderState::Loop(state)) => {
                model.step(state, token, *schedule)?
            }
            (Self::Halting(arm), DecoderState::Halting(state)) => {
                let trace = arm.step(state, token)?;
                return Ok(Readout { token: trace.token, halting: Some(trace.route) });
            }
            (Self::Feedback(arm), DecoderState::Feedback(state)) => arm.step(state, token)?.trace,
            (Self::DepthMix(arm), DecoderState::DepthMix(state)) => arm.step(state, token)?.output,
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
