use cursus_model::{
    halting::{HaltingArm, HaltingMode},
    looped::{
        ArmTrainingBatch, LoopLm, SequenceLayout, TrainingOutput,
        depth_mix::{DepthMix, MixControl, MixMode},
        feedback::{Feedback, FeedbackControl, FeedbackMode},
    },
};

use super::{ArmOptions, ArmSpec, ArmWork, Control, weights::ArmWeights};
use crate::{Error, Result};

/// Borrowed model arm using the native reference implementation for decode.
pub enum ModelArm<'a> {
    Halting(HaltingArm<'a>),
    Delayed(Feedback<'a>),
    Correction(Feedback<'a>),
    Mixing(DepthMix<'a>),
}

/// Summed masked loss and its native arm accounting.
pub struct ArmForward {
    pub output: TrainingOutput,
    pub work: ArmWork,
}

impl<'a> ModelArm<'a> {
    pub(super) fn bind(model: &'a LoopLm, spec: &ArmSpec, weights: &ArmWeights) -> Result<Self> {
        match &spec.options {
            ArmOptions::AdaptiveHalting { policy, matched_depth } => {
                let mode = match spec.control {
                    Some(Control::FixedSharedMiddle) => HaltingMode::Disabled,
                    Some(Control::WorkMatchedFixedDepth) => HaltingMode::Fixed(
                        matched_depth.ok_or(Error::Invalid("missing matched fixed depth"))?,
                    ),
                    _ => HaltingMode::Adaptive(policy.policy.clone()),
                };
                let arm = HaltingArm::new(model, mode)
                    .map_err(|_| Error::Invalid("halting model binding"))?;
                Ok(Self::Halting(arm))
            }
            ArmOptions::DelayedFeedback { bottleneck } => {
                let maps = weights.feedback(model.config().width, *bottleneck);
                bind_feedback(model, spec, FeedbackMode::Delayed(maps)).map(Self::Delayed)
            }
            ArmOptions::OneCorrection { bottleneck } => {
                let maps = weights.feedback(model.config().width, *bottleneck);
                bind_feedback(model, spec, FeedbackMode::SingleCorrection(maps))
                    .map(Self::Correction)
            }
            ArmOptions::DepthMixing => {
                let arm = DepthMix::new(model, MixMode::Gated).with_gain(weights.gain())?;
                let control = match spec.control {
                    Some(Control::Identity) => Some(MixControl::Identity),
                    Some(Control::EarlierInputWeights) => Some(MixControl::EarlierInputWeights),
                    Some(Control::ComputeAndDiscard) => Some(MixControl::ComputeAndDiscard),
                    _ => None,
                };
                let arm = match control {
                    Some(control) => arm.with_control(control)?,
                    None => arm,
                };
                Ok(Self::Mixing(arm))
            }
        }
    }

    pub(super) fn forward(
        &self,
        model: &LoopLm,
        batch: &ArmTrainingBatch<'_>,
        stratum: &str,
    ) -> Result<ArmForward> {
        let mut work = ArmWork::default();
        let cfg = model.config();
        let output = match self {
            Self::Halting(arm) => {
                let report =
                    arm.forward_training(batch).map_err(|_| Error::Invalid("halting forward"))?;
                work.halting(cfg, batch.segments(), report.segments, stratum)?;
                report.training
            }
            Self::Delayed(arm) | Self::Correction(arm) => {
                let report =
                    arm.forward_training(batch).map_err(|_| Error::Invalid("feedback forward"))?;
                for token_work in report.segments.into_iter().flatten() {
                    work.feedback(token_work);
                }
                report.training
            }
            Self::Mixing(arm) => {
                let report = arm.forward_training(batch)?;
                for (segment, receipt) in batch.segments().zip(report.segments) {
                    work.add_dense(cfg.work(
                        &vec![cfg.full_schedule(); segment.tokens.len()],
                        SequenceLayout::Uncached,
                        4,
                    )?);
                    work.mixing(receipt);
                }
                report.training
            }
        };
        work.dense.target_tokens = batch.dense().observed() as u128;
        Ok(ArmForward { output, work })
    }
}

fn bind_feedback<'a>(
    model: &'a LoopLm,
    spec: &ArmSpec,
    mode: FeedbackMode,
) -> Result<Feedback<'a>> {
    let control = match spec.control {
        None => FeedbackControl::Inject,
        Some(Control::ZeroInjection) => FeedbackControl::ZeroInjection,
        Some(Control::NormMatchedShallow) => FeedbackControl::NormMatchedShallow,
        Some(Control::ComputeAndDiscard) => FeedbackControl::ComputeAndDiscard,
        _ => return Err(Error::Invalid("feedback control")),
    };
    Feedback::new(model, mode)
        .and_then(|arm| arm.with_control(control))
        .map_err(|_| Error::Invalid("feedback model binding"))
}
