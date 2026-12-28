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
    Halt(HaltingArm<'a>, HaltingState),
    Feedback(Feedback<'a>, FeedbackState),
    Mix(DepthMix<'a>, MixState),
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
                Self::Halt(arm, state)
            }
            ModelArm::Delayed(arm) | ModelArm::Correction(arm) => {
                let state = arm
                    .new_state(request, limit)
                    .map_err(|_| Error::Invalid("feedback evaluation shape"))?;
                Self::Feedback(arm, state)
            }
            ModelArm::Mixing(arm) => {
                let state = arm.new_state(request, limit)?;
                Self::Mix(arm, state)
            }
        })
    }

    pub fn step(&mut self, token: usize) -> Result<DecodedToken> {
        Ok(match self {
            Self::Halt(arm, state) => {
                let value = arm
                    .step(state, token)
                    .map_err(|_| Error::Invalid("halting evaluation token"))?;
                DecodedToken { trace: value.token, extra: value.work.gate_affine_macs, exact: None }
            }
            Self::Feedback(arm, state) => {
                let value = arm
                    .step(state, token)
                    .map_err(|_| Error::Invalid("feedback evaluation token"))?;
                DecodedToken {
                    trace: value.trace,
                    extra: 0,
                    exact: Some(value.work.forward_macs()),
                }
            }
            Self::Mix(arm, state) => {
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
