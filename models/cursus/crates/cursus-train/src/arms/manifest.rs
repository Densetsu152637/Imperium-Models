use std::{collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Serialize};

use super::{Mechanism, Switches};
use crate::{
    Error, Result,
    manifest::{ArmId, RunManifest, sha256},
};

const VERSION: u32 = 1;

/// Retained controls for a single mechanism comparison.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Control {
    FixedSharedMiddle,
    WorkMatchedFixedDepth,
    ZeroInjection,
    NormMatchedShallow,
    ComputeAndDiscard,
    Identity,
    EarlierInputWeights,
}

impl Control {
    fn required(mechanism: Mechanism) -> &'static [Self] {
        match mechanism {
            Mechanism::AdaptiveHalting => &[Self::FixedSharedMiddle, Self::WorkMatchedFixedDepth],
            Mechanism::DelayedFeedback | Mechanism::OneCorrection => {
                &[Self::ZeroInjection, Self::NormMatchedShallow, Self::ComputeAndDiscard]
            }
            Mechanism::DepthMixing => {
                &[Self::Identity, Self::EarlierInputWeights, Self::ComputeAndDiscard]
            }
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Sidecar {
    version: u32,
    baseline_sha256: String,
    switches: Switches,
    controls: BTreeMap<Mechanism, Vec<Control>>,
    #[serde(default)]
    disabled: BTreeMap<Mechanism, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    halting_policy_sha256: Option<String>,
}

/// Versioned sidecar for independent arm runs. A missing sidecar leaves all switches off.
pub struct ArmManifest {
    baseline: Arc<RunManifest>,
    baseline_sha256: String,
    sidecar: Option<Sidecar>,
    sidecar_sha256: Option<String>,
}

impl ArmManifest {
    /// Verifies the dense contract, then binds a separately versioned sidecar to its exact bytes.
    pub fn parse(baseline: &[u8], extension: Option<&[u8]>) -> Result<Self> {
        Self::bind(Arc::new(RunManifest::parse(baseline)?), sha256(baseline), extension)
    }

    pub(super) fn bind(
        run: Arc<RunManifest>,
        baseline_sha256: String,
        extension: Option<&[u8]>,
    ) -> Result<Self> {
        let sidecar = extension.map(serde_json::from_slice::<Sidecar>).transpose()?;
        if let Some(sidecar) = &sidecar {
            sidecar.validate(&baseline_sha256)?;
        }
        Ok(Self { baseline: run, baseline_sha256, sidecar, sidecar_sha256: extension.map(sha256) })
    }

    /// The validated dense run and its immutable control inventory.
    pub fn baseline(&self) -> &RunManifest {
        &self.baseline
    }

    /// Digest of the exact dense manifest bytes supplied at parse time.
    pub fn baseline_sha256(&self) -> &str {
        &self.baseline_sha256
    }

    /// Digest of the exact sidecar bytes, when one was supplied.
    pub fn sidecar_sha256(&self) -> Option<&str> {
        self.sidecar_sha256.as_deref()
    }

    /// Hash of the exact selected arm policy accepted with the sidecar.
    pub fn halting_policy_sha256(&self) -> Option<&str> {
        self.sidecar.as_ref()?.halting_policy_sha256.as_deref()
    }

    /// Stable fitting identity bound to all sidecar fields except the result-policy pin.
    pub fn fit_scope_sha256(&self) -> Result<String> {
        let mut sidecar = self.sidecar.clone().ok_or(Error::Invalid("no arm sidecar"))?;
        sidecar.halting_policy_sha256 = None;
        Ok(sha256(&serde_json::to_vec(&sidecar)?))
    }

    /// Produces candidate sidecar bytes pinning a frozen policy for this scope.
    /// The caller still needs independent admission of the exact returned artifact for live use.
    pub fn pin_halting_policy(&self, policy: &super::FrozenPolicy) -> Result<Vec<u8>> {
        let dense = self.baseline_arm(Mechanism::AdaptiveHalting, None)?;
        policy.validate(&self.baseline().arm(dense).model, self)?;
        let mut sidecar = self.sidecar.clone().ok_or(Error::Invalid("no arm sidecar"))?;
        sidecar.halting_policy_sha256 = Some(policy.sha256.clone());
        sidecar.validate(&self.baseline_sha256)?;
        Ok(serde_json::to_vec(&sidecar)?)
    }

    /// Both untied dense controls and the fixed shared-middle baseline are retained in v1.
    pub fn dense_controls(&self) -> [ArmId; 3] {
        ArmId::ALL
    }

    /// Returns the requested switches, defaulting to all off without a sidecar.
    pub fn switches(&self) -> Switches {
        self.sidecar.as_ref().map_or_else(Switches::default, |sidecar| sidecar.switches)
    }

    /// The ordered treatments retained for this enabled mechanism.
    pub fn controls(&self, arm: Mechanism) -> &[Control] {
        self.sidecar
            .as_ref()
            .and_then(|sidecar| sidecar.controls.get(&arm))
            .map_or(&[], Vec::as_slice)
    }

    /// A bounded recorded failure reason, when the mechanism was explicitly disabled.
    pub fn disabled_reason(&self, arm: Mechanism) -> Option<&str> {
        self.sidecar.as_ref()?.disabled.get(&arm).map(String::as_str)
    }

    /// Produces a fresh exact sidecar with the failed mechanism disabled and its reason retained.
    /// Existing checkpoints remain bound to the earlier switch set and sidecar digest.
    /// A still-enabled halting mechanism needs a fresh fit and pin for the changed scope.
    pub fn disable_bytes(&self, arm: Mechanism, reason: String) -> Result<Vec<u8>> {
        let mut sidecar = self.sidecar.clone().ok_or(Error::Invalid("no arm sidecar"))?;
        match arm {
            Mechanism::AdaptiveHalting => sidecar.switches.adaptive_halting = false,
            Mechanism::DelayedFeedback => sidecar.switches.delayed_feedback = false,
            Mechanism::OneCorrection => sidecar.switches.one_correction = false,
            Mechanism::DepthMixing => sidecar.switches.depth_mixing = false,
        }
        sidecar.controls.remove(&arm);
        // All switches and retained controls are part of the fitted policy scope.
        sidecar.halting_policy_sha256 = None;
        sidecar.disabled.insert(arm, reason);
        sidecar.validate(&self.baseline_sha256)?;
        Ok(serde_json::to_vec(&sidecar)?)
    }

    /// Validates the requested experiment and returns its unchanged dense starting profile.
    pub fn baseline_arm(&self, arm: Mechanism, control: Option<Control>) -> Result<ArmId> {
        if !self.switches().enabled(arm)
            || control.is_some_and(|control| !self.controls(arm).contains(&control))
        {
            return Err(Error::Admission("arm or control is disabled"));
        }
        Ok(match arm {
            Mechanism::AdaptiveHalting => ArmId::FixedSharedMiddle,
            Mechanism::DelayedFeedback | Mechanism::OneCorrection | Mechanism::DepthMixing => {
                ArmId::UntiedEqualWork
            }
        })
    }
}

impl Sidecar {
    fn validate(&self, baseline_sha256: &str) -> Result<()> {
        if self.version != VERSION
            || self.baseline_sha256 != baseline_sha256
            || self.halting_policy_sha256.as_ref().is_some_and(|pin| {
                !self.switches.adaptive_halting || !crate::manifest::is_digest(pin)
            })
        {
            return Err(Error::Invalid("arm manifest version or baseline digest"));
        }
        for arm in Mechanism::ALL {
            let enabled = self.switches.enabled(arm);
            let expected = enabled.then(|| Control::required(arm));
            if self.controls.get(&arm).map(Vec::as_slice) != expected
                || self
                    .disabled
                    .get(&arm)
                    .is_some_and(|reason| enabled || reason.trim().is_empty() || reason.len() > 256)
            {
                return Err(Error::Invalid("arm control inventory or disable reason"));
            }
        }
        Ok(())
    }
}

pub(super) fn examples_digest(
    batch: &cursus_model::looped::ArmTrainingBatch<'_>,
) -> Result<String> {
    let segments: Vec<_> = batch
        .segments()
        .map(|segment| {
            let observed: Vec<_> =
                (0..segment.tokens.len()).map(|query| segment.target(query)).collect();
            (segment.lane, segment.segment, segment.start, segment.tokens, observed)
        })
        .collect();
    Ok(sha256(&serde_json::to_vec(&segments)?))
}
