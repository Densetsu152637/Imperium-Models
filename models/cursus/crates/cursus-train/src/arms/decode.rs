use std::mem::size_of;

use cursus_model::{
    halting::{HaltingArm, HaltingState},
    looped::{
        LoopConfig, Schedule, SequenceLayout, TokenTrace,
        depth_mix::{DepthMix, MixState},
        feedback::{Feedback, FeedbackState},
    },
};

use super::{ArmOptions, ArmSpec, ModelArm};
use crate::{Error, Result};

pub(crate) enum SelectedDecoder<'a> {
    Halt(Box<(HaltingArm<'a>, HaltingState)>),
    Feedback(Box<(Feedback<'a>, FeedbackState)>),
    Mix(Box<(DepthMix<'a>, MixState)>),
}

pub(crate) struct DecodedToken {
    pub trace: TokenTrace,
    /// Extra MACs beyond the chosen streaming schedule, or exact total when measured.
    pub extra: u128,
    pub exact: Option<u128>,
}

impl<'a> SelectedDecoder<'a> {
    pub fn new(arm: ModelArm<'a>, request: u64, limit: usize) -> Result<Self> {
        Ok(match arm {
            ModelArm::Halting(arm) => {
                let state = arm
                    .new_state(request, limit)
                    .map_err(|_| Error::Invalid("halting evaluation shape"))?;
                Self::Halt(Box::new((arm, state)))
            }
            ModelArm::Delayed(arm) | ModelArm::Correction(arm) => {
                let state = arm
                    .new_state(request, limit)
                    .map_err(|_| Error::Invalid("feedback evaluation shape"))?;
                Self::Feedback(Box::new((arm, state)))
            }
            ModelArm::Mixing(arm) => {
                let state = arm.new_state(request, limit)?;
                Self::Mix(Box::new((arm, state)))
            }
        })
    }

    pub fn step(&mut self, token: usize) -> Result<DecodedToken> {
        Ok(match self {
            Self::Halt(decoder) => {
                let (arm, state) = decoder.as_mut();
                let value = arm
                    .step(state, token)
                    .map_err(|_| Error::Invalid("halting evaluation token"))?;
                DecodedToken { trace: value.token, extra: value.work.gate_affine_macs, exact: None }
            }
            Self::Feedback(decoder) => {
                let (arm, state) = decoder.as_mut();
                let value = arm
                    .step(state, token)
                    .map_err(|_| Error::Invalid("feedback evaluation token"))?;
                DecodedToken {
                    trace: value.trace,
                    extra: 0,
                    exact: Some(value.work.forward_macs()),
                }
            }
            Self::Mix(decoder) => {
                let (arm, state) = decoder.as_mut();
                let value = arm.step(state, token)?;
                DecodedToken {
                    trace: value.output,
                    extra: value.mix.extra_qkv_macs + value.mix.extra_rope_macs,
                    exact: None,
                }
            }
        })
    }
}

impl ArmSpec {
    /// The single fixed-size decoder allocation, in addition to retained cache payload.
    pub(super) fn decoder_payload(&self) -> u64 {
        let bytes = match self.options {
            ArmOptions::AdaptiveHalting { .. } => size_of::<(HaltingArm<'_>, HaltingState)>(),
            ArmOptions::DelayedFeedback { .. } | ArmOptions::OneCorrection { .. } => {
                size_of::<(Feedback<'_>, FeedbackState)>()
            }
            ArmOptions::DepthMixing => size_of::<(DepthMix<'_>, MixState)>(),
        };
        bytes as u64
    }

    pub(crate) fn decode_forecast(
        &self,
        config: &LoopConfig,
        schedules: &[Schedule],
    ) -> Result<u128> {
        let base = config.work(schedules, SequenceLayout::Streaming, 4)?.forward_macs();
        let positions = schedules.len() as u128;
        let width = config.width as u128;
        let extra = match self.options {
            ArmOptions::AdaptiveHalting { .. } => positions * width * 4,
            ArmOptions::DelayedFeedback { bottleneck } => {
                positions * width * bottleneck as u128 * 2
            }
            ArmOptions::OneCorrection { bottleneck } => {
                base + positions * width * bottleneck as u128 * 2
            }
            ArmOptions::DepthMixing => {
                positions
                    * (config.middle_passes as u128 + 1)
                    * (width * (width + 2 * config.kv_heads as u128 * config.head_dim as u128)
                        + (config.heads + config.kv_heads) as u128
                            * (config.head_dim as u128).pow(2))
            }
        };
        Ok(base.saturating_add(extra))
    }
}
