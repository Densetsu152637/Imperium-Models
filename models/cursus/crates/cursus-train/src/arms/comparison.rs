use burn::tensor::Tensor;
use cursus_model::looped::ArmTrainingBatch;
use sha2::{Digest, Sha256};

use super::{
    ArmForward, ArmOptions, ArmSpec, Control, Mechanism, SyntheticArm, manifest::examples_digest,
};
use crate::{Error, Result, parameters::weights};

/// Opaque receipt created by executing the selected arm on its actual validated examples.
pub struct ArmComparison {
    spec: ArmSpec,
    baseline_sha256: String,
    sidecar_sha256: String,
    examples_sha256: String,
    initial_weights_sha256: String,
    measured: ArmForward,
}

impl SyntheticArm {
    /// Executes an initialized comparison and binds its exact example and parameter identities.
    /// This synthetic evidence operation is separate from optimizer sampling and commits.
    pub fn compare_initial(&self, batch: &ArmTrainingBatch<'_>) -> Result<ArmComparison> {
        if self.step != 0 {
            return Err(Error::Invalid("initial control measurement requires step zero"));
        }
        let measured = self.forward(batch)?;
        let dense = weights(&self.model)?;
        let mut digest = Sha256::new();
        hash_values(&mut digest, dense.iter())?;
        hash_values(&mut digest, self.side.values.iter())?;
        Ok(ArmComparison {
            spec: self.spec.clone(),
            baseline_sha256: self.manifest.baseline_sha256().into(),
            sidecar_sha256: self
                .manifest
                .sidecar_sha256()
                .ok_or(Error::Invalid("missing arm sidecar"))?
                .into(),
            examples_sha256: examples_digest(batch)?,
            initial_weights_sha256: hex::encode(digest.finalize()),
            measured,
        })
    }
}

impl ArmComparison {
    /// Read-only output from exactly the execution captured by this receipt.
    pub fn forward(&self) -> &ArmForward {
        &self.measured
    }

    /// Checks that a retained control changed only its intended treatment and matched forward work.
    pub fn validate_work(&self, fixed: &Self, control: Control) -> Result<()> {
        if self.spec.control.is_some()
            || fixed.spec.control != Some(control)
            || self.baseline_sha256 != fixed.baseline_sha256
            || self.sidecar_sha256 != fixed.sidecar_sha256
            || self.examples_sha256 != fixed.examples_sha256
            || self.initial_weights_sha256 != fixed.initial_weights_sha256
            || !same_options(&self.spec.options, &fixed.spec.options)
        {
            return Err(Error::Invalid("arm comparison execution identity differs"));
        }
        let active = &self.measured.work;
        let matched = &fixed.measured.work;
        if active.dense.target_tokens == 0
            || active.dense.target_tokens != matched.dense.target_tokens
            || (control != Control::FixedSharedMiddle
                && active.dense.forward_macs != matched.dense.forward_macs)
        {
            return Err(Error::Invalid("arm control work does not match"));
        }
        if control == Control::WorkMatchedFixedDepth {
            self.validate_gates(fixed)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn omit_probe_for_test(&mut self) {
        self.measured.work.exits[0].predictions = None;
        self.measured.work.exits[0].gate_evaluations = 0;
    }

    #[cfg(test)]
    pub(super) fn replace_later_for_test(&mut self, position: usize, stale_prediction: f64) {
        self.measured.work.exits[position].predictions.as_mut().unwrap().later = stale_prediction;
    }

    fn validate_gates(&self, fixed: &Self) -> Result<()> {
        let active = &self.measured.work;
        let matched = &fixed.measured.work;
        let work = &matched.dense;
        if self.spec.options.mechanism() != Mechanism::AdaptiveHalting
            || active.gate_macs == 0
            || active.gate_macs != matched.gate_macs
            || active.exits.len() != matched.exits.len()
            || active.dense.applied_blocks != work.applied_blocks
            || active.dense.executed_attention_slots != work.executed_attention_slots
            || active.exits.iter().zip(&matched.exits).any(|(a, b)| {
                a.gate_evaluations != 1
                    || b.gate_evaluations != 1
                    || a.predictions.is_none()
                    || a.predictions != b.predictions
                    || (a.lane, a.segment, a.position, a.depth)
                        != (b.lane, b.segment, b.position, b.depth)
            })
        {
            return Err(Error::Invalid("fixed work requires the same completed causal score"));
        }
        Ok(())
    }
}

fn same_options(left: &ArmOptions, right: &ArmOptions) -> bool {
    match (left, right) {
        (
            ArmOptions::AdaptiveHalting { policy: a, .. },
            ArmOptions::AdaptiveHalting { policy: b, .. },
        ) => a == b,
        _ => left == right,
    }
}

fn hash_values<'a>(
    digest: &mut Sha256,
    values: impl Iterator<Item = (&'a String, &'a Tensor<1>)>,
) -> Result<()> {
    for (name, value) in values {
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name.as_bytes());
        let [size] = value.dims();
        digest.update((size as u64).to_le_bytes());
        let data = value.to_data();
        let bits =
            data.as_slice::<f32>().map_err(|_| Error::Invalid("arm weight identity dtype"))?;
        for bit in bits {
            digest.update(bit.to_bits().to_le_bytes());
        }
    }
    Ok(())
}
