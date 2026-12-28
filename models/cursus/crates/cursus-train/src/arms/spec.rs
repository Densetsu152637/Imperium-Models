use cursus_model::halting::AdaptivePolicy;
use serde::{Deserialize, Serialize};

use super::{ArmManifest, Control, Mechanism};
use crate::{
    Error, Result,
    manifest::{ArmId, is_digest},
};

/// Mechanism-specific geometry and the frozen adaptive policy, where applicable.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "mechanism", rename_all = "snake_case", deny_unknown_fields)]
pub enum ArmOptions {
    AdaptiveHalting {
        policy: Box<super::FrozenPolicy>,
        /// Needed only for the retained work-matched fixed-depth run.
        matched_depth: Option<usize>,
    },
    DelayedFeedback {
        bottleneck: usize,
    },
    OneCorrection {
        bottleneck: usize,
    },
    DepthMixing,
}

impl ArmOptions {
    /// The independent pilot mechanism selected by this configuration.
    pub fn mechanism(&self) -> Mechanism {
        match self {
            Self::AdaptiveHalting { .. } => Mechanism::AdaptiveHalting,
            Self::DelayedFeedback { .. } => Mechanism::DelayedFeedback,
            Self::OneCorrection { .. } => Mechanism::OneCorrection,
            Self::DepthMixing => Mechanism::DepthMixing,
        }
    }
}

/// Selects a single mechanism or one of its retained controls on the same data and model.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ArmSpec {
    pub options: ArmOptions,
    pub control: Option<Control>,
}

impl ArmSpec {
    pub(super) fn validate(&self, manifest: &ArmManifest) -> Result<ArmId> {
        let dense = manifest.baseline_arm(self.options.mechanism(), self.control)?;
        let cfg = &manifest.baseline().arm(dense).model;
        match &self.options {
            ArmOptions::AdaptiveHalting { policy, matched_depth } => {
                policy.validate(cfg, manifest)?;
                if manifest.halting_policy_sha256() != Some(policy.sha256.as_str()) {
                    return Err(Error::Admission(
                        "halting policy is not pinned by the arm sidecar",
                    ));
                }
                if (self.control == Some(Control::WorkMatchedFixedDepth)) != matched_depth.is_some()
                    || matched_depth.is_some_and(|depth| {
                        depth != policy.policy.bounds.probe
                            || depth >= policy.policy.bounds.continuation
                    })
                {
                    return Err(Error::Invalid("fixed-depth control geometry"));
                }
            }
            ArmOptions::DelayedFeedback { bottleneck }
            | ArmOptions::OneCorrection { bottleneck } => {
                if *bottleneck == 0 || *bottleneck >= cfg.width {
                    return Err(Error::Invalid("feedback bottleneck geometry"));
                }
            }
            ArmOptions::DepthMixing => {}
        }
        Ok(dense)
    }

    pub(super) fn side_gradients(&self, delayed_reads: bool) -> bool {
        match self.options {
            ArmOptions::DelayedFeedback { .. } => delayed_reads && self.feedback_gradients(),
            ArmOptions::OneCorrection { .. } => self.feedback_gradients(),
            ArmOptions::DepthMixing => self.control.is_none(),
            ArmOptions::AdaptiveHalting { .. } => false,
        }
    }

    pub(super) fn batch_gradients(
        &self,
        batch: &cursus_model::looped::ArmTrainingBatch<'_>,
    ) -> bool {
        self.side_gradients(
            batch.segments().any(|segment| {
                (1..segment.tokens.len()).any(|query| segment.target(query).is_some())
            }),
        )
    }

    fn feedback_gradients(&self) -> bool {
        matches!(self.control, None | Some(Control::NormMatchedShallow))
    }
}

impl super::FrozenPolicy {
    pub(super) fn validate(
        &self,
        config: &cursus_model::looped::LoopConfig,
        manifest: &ArmManifest,
    ) -> Result<()> {
        let AdaptivePolicy { bounds, rule, scorer } = &self.policy;
        if self.input_sha256 != manifest.baseline().input_sha256
            || self.fit_scope_sha256 != manifest.fit_scope_sha256()?
            || self.digest()? != self.sha256
            || !is_digest(&self.training_sha256)
            || !is_digest(&self.development_sha256)
            || self.horizon == 0
            || bounds.continuation > config.middle_passes
            || rule.incremental_price(*bounds).is_err()
            || [&scorer.signed, &scorer.repair, &scorer.damage, &scorer.later].into_iter().any(
                |head| {
                    head.weights.len() != config.width
                        || !head.bias.is_finite()
                        || head.weights.iter().any(|weight| !weight.is_finite())
                },
            )
        {
            return Err(Error::Invalid("frozen halting policy binding or geometry"));
        }
        Ok(())
    }
}
