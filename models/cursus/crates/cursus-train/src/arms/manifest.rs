use std::collections::BTreeMap;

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
}

/// Versioned sidecar for independent arm runs. A missing sidecar leaves all switches off.
pub struct ArmManifest {
    baseline: RunManifest,
    baseline_sha256: String,
    sidecar: Option<Sidecar>,
    sidecar_sha256: Option<String>,
}

impl ArmManifest {
    /// Verifies the dense contract, then binds a separately versioned sidecar to its exact bytes.
    pub fn parse(baseline: &[u8], extension: Option<&[u8]>) -> Result<Self> {
        let run = RunManifest::parse(baseline)?;
        let baseline_sha256 = sha256(baseline);
        let sidecar = extension.map(serde_json::from_slice::<Sidecar>).transpose()?;
        if let Some(sidecar) = &sidecar {
            sidecar.validate(&baseline_sha256)?;
        }
        Ok(Self { baseline: run, baseline_sha256, sidecar, sidecar_sha256: extension.map(sha256) })
    }

    pub fn baseline(&self) -> &RunManifest {
        &self.baseline
    }

    pub fn baseline_sha256(&self) -> &str {
        &self.baseline_sha256
    }

    pub fn sidecar_sha256(&self) -> Option<&str> {
        self.sidecar_sha256.as_deref()
    }

    /// Both untied dense controls and the fixed shared-middle baseline are retained in v1.
    pub fn dense_controls(&self) -> [ArmId; 3] {
        ArmId::ALL
    }

    pub fn switches(&self) -> Switches {
        self.sidecar.as_ref().map_or_else(Switches::default, |sidecar| sidecar.switches)
    }

    pub fn controls(&self, arm: Mechanism) -> &[Control] {
        self.sidecar
            .as_ref()
            .and_then(|sidecar| sidecar.controls.get(&arm))
            .map_or(&[], Vec::as_slice)
    }

    pub fn disabled_reason(&self, arm: Mechanism) -> Option<&str> {
        self.sidecar.as_ref()?.disabled.get(&arm).map(String::as_str)
    }

    /// Produces a fresh exact sidecar with the failed mechanism disabled and its reason retained.
    /// Existing checkpoints remain bound to the earlier switch set and sidecar digest.
    pub fn disable_bytes(&self, arm: Mechanism, reason: String) -> Result<Vec<u8>> {
        let mut sidecar = self.sidecar.clone().ok_or(Error::Invalid("no arm sidecar"))?;
        match arm {
            Mechanism::AdaptiveHalting => sidecar.switches.adaptive_halting = false,
            Mechanism::DelayedFeedback => sidecar.switches.delayed_feedback = false,
            Mechanism::OneCorrection => sidecar.switches.one_correction = false,
            Mechanism::DepthMixing => sidecar.switches.depth_mixing = false,
        }
        sidecar.controls.remove(&arm);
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
        if self.version != VERSION || self.baseline_sha256 != baseline_sha256 {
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

/// The shared data and architecture basis for a retained control comparison.
#[derive(Clone, Copy)]
pub struct Comparison<'a> {
    pub manifest_sha256: &'a str,
    pub input_sha256: &'a str,
    pub examples_sha256: &'a str,
    pub model: &'a cursus_model::looped::LoopConfig,
}

impl Comparison<'_> {
    /// Refuses a comparison if data, labels, window, or configured depth differ.
    ///
    /// Executed adaptive depth belongs in the work record and can differ by position.
    pub fn validate(self, fixed: Self, manifest: &ArmManifest, arm: Mechanism) -> Result<()> {
        let dense = manifest.baseline_arm(arm, None)?;
        let expected = &manifest.baseline().arm(dense).model;
        if self.manifest_sha256 != manifest.baseline_sha256()
            || fixed.manifest_sha256 != self.manifest_sha256
            || self.input_sha256 != manifest.baseline().input_sha256
            || self.input_sha256 != fixed.input_sha256
            || !crate::manifest::is_digest(self.examples_sha256)
            || self.examples_sha256 != fixed.examples_sha256
            || self.model != expected
            || fixed.model != expected
        {
            return Err(Error::Invalid("arm comparison changes architecture or data"));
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

impl Comparison<'_> {
    /// Checks forward work for a retained control after the data and backbone are paired.
    pub fn validate_work(
        self,
        fixed: Self,
        manifest: &ArmManifest,
        arm: Mechanism,
        control: Control,
        work: [&super::ArmWork; 2],
    ) -> Result<()> {
        self.validate(fixed, manifest, arm)?;
        let _ = manifest.baseline_arm(arm, Some(control))?;
        let [active, fixed] = work;
        if active.dense.target_tokens == 0
            || active.dense.target_tokens != fixed.dense.target_tokens
            || (control != Control::FixedSharedMiddle
                && active.dense.forward_macs != fixed.dense.forward_macs)
        {
            return Err(Error::Invalid("arm control work does not match"));
        }
        Ok(())
    }
}
