use std::io::Write;

use burn::tensor::Device;
use cursus_model::looped::{LOOP_WEIGHTS_VERSION, LoopConfig, LoopLm, LoopWeights};
use serde::{Deserialize, Serialize};

use super::{
    ArmManifest, ArmSpec, ModelArm, SyntheticArm,
    checkpoint::Binding,
    tensors::{TensorRecord, capture, restore},
    weights::{ArmWeights, inventory},
};
use crate::{Error, Result, manifest::sha256, step::Optimizer};

const MAGIC: &[u8] = b"cursus-loop-v1+arm-v1\n";
const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Header {
    binding: Binding,
    step: u64,
    baseline_version: u32,
    config: LoopConfig,
    baseline_sha256: String,
    parameters: Vec<TensorRecord>,
}

/// Proves the unchanged selected export header fits without materializing weights.
/// An empty directory gives the precise control, model and array framing lengths.
pub(crate) fn check_export_header(manifest: &ArmManifest, spec: &ArmSpec) -> Result<()> {
    let binding = Binding::new(manifest, spec)?;
    let dense = spec.validate(manifest)?;
    let config = &manifest.baseline().arm(dense).model;
    let shapes = inventory(spec, config);
    let weight_json = shapes
        .values()
        .try_fold(0usize, |total, dims| {
            let values = dims.iter().try_fold(1usize, |count, &dim| count.checked_mul(dim))?;
            // Unsigned f32 bit patterns use up to ten decimal digits plus a separator.
            total.checked_add(values.checked_mul(11)?)
        })
        .ok_or(Error::Invalid("selected export header size overflow"))?;
    check_header_size(weight_json)?;
    let header = Header {
        binding,
        step: manifest.baseline().schedule.steps,
        baseline_version: LOOP_WEIGHTS_VERSION,
        config: config.clone(),
        baseline_sha256: "0".repeat(64),
        parameters: shapes
            .into_iter()
            .map(|(name, dims)| TensorRecord::export_directory(name, dims))
            .collect(),
    };
    let upper = serde_json::to_vec(&header)?
        .len()
        .checked_add(weight_json)
        .ok_or(Error::Invalid("selected export header size overflow"))?;
    check_header_size(upper)
}

fn check_header_size(bytes: usize) -> Result<()> {
    if bytes > MAX_HEADER_BYTES {
        return Err(Error::Invalid("arm export header size"));
    }
    Ok(())
}

impl SyntheticArm {
    /// Encodes current trained weights as a versioned extension of cursus-loop-v1.
    pub fn export_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        write_export(
            &mut bytes,
            &self.model,
            &self.side,
            &self.manifest,
            &self.spec,
            self.step,
            u64::MAX,
        )?;
        Ok(bytes)
    }
}

pub(super) fn write_export(
    writer: &mut impl Write,
    model: &LoopLm,
    side: &ArmWeights,
    manifest: &ArmManifest,
    spec: &ArmSpec,
    step: u64,
    bound: u64,
) -> Result<()> {
    if step == 0 {
        return Err(Error::Admission("arm export requires a committed update"));
    }
    let binding = Binding::new(manifest, spec)?;
    let baseline = model.save_weights()?;
    let header = Header {
        binding,
        step,
        baseline_version: baseline.version,
        parameters: capture(
            side.values.clone(),
            &inventory(spec, &baseline.config),
            &Optimizer::new(),
        )?,
        baseline_sha256: sha256(&baseline.tensors),
        config: baseline.config,
    };
    let header = serde_json::to_vec(&header)?;
    check_header_size(header.len())?;
    let size = (MAGIC.len() + std::mem::size_of::<u32>()) as u64;
    if size
        .checked_add(header.len() as u64)
        .and_then(|size| size.checked_add(baseline.tensors.len() as u64))
        .is_none_or(|size| size > bound)
    {
        return Err(Error::Invalid("arm export exceeded its write reservation"));
    }
    writer.write_all(MAGIC)?;
    writer.write_all(&(header.len() as u32).to_le_bytes())?;
    writer.write_all(&header)?;
    writer.write_all(&baseline.tensors)?;
    Ok(())
}

/// A restored reference model and its matched native arm configuration.
pub struct LoadedArm {
    model: LoopLm,
    side: ArmWeights,
    spec: ArmSpec,
}

impl LoadedArm {
    /// Validates exact arm identity before allocating the reference decoder on CPU.
    pub fn load_cpu(manifest: &ArmManifest, spec: ArmSpec, bytes: &[u8]) -> Result<Self> {
        let (header, tensors) = split_export(bytes)?;
        let binding = Binding::new(manifest, &spec)?;
        let dense = spec.validate(manifest)?;
        let run = manifest.baseline();
        let config = &run.arm(dense).model;
        if header.binding != binding
            || header.step == 0
            || header.step > run.schedule.steps
            || header.baseline_version != LOOP_WEIGHTS_VERSION
            || &header.config != config
            || config.weights()?.unique > tensors.len() / 4
            || sha256(tensors) != header.baseline_sha256
        {
            return Err(Error::Invalid("arm export identity or dense descriptor"));
        }
        let device = Device::flex();
        let (values, _) =
            restore(header.parameters, &inventory(&spec, config), |_| (0, 0), &device)?;
        let baseline = LoopWeights {
            version: header.baseline_version,
            config: header.config,
            tensors: tensors.to_vec(),
        };
        let model = {
            let _lock = crate::parameters::MODEL_INITIALIZE
                .lock()
                .map_err(|_| Error::Invalid("model initialization is poisoned"))?;
            let model = LoopLm::restore_weights(config.clone(), baseline, &device)?;
            let _ = crate::parameters::weights(&model)?;
            model
        };
        let result = Self { model, side: ArmWeights { values }, spec };
        let _ = result.evaluator()?;
        Ok(result)
    }

    #[cfg(test)]
    pub(crate) fn weights_for_test(
        &self,
    ) -> Result<(crate::parameters::Values, crate::parameters::Values)> {
        Ok((crate::parameters::weights(&self.model)?, self.side.values.clone()))
    }

    /// The native reference owns decode, provenance and branch snapshots.
    pub fn evaluator(&self) -> Result<ModelArm<'_>> {
        ModelArm::bind(&self.model, &self.spec, &self.side)
    }
}

fn split_export(bytes: &[u8]) -> Result<(Header, &[u8])> {
    let invalid = || Error::Invalid("arm export version or header length");
    let (count, rest) = bytes
        .strip_prefix(MAGIC)
        .and_then(|rest| rest.split_first_chunk::<4>())
        .ok_or_else(invalid)?;
    let size = u32::from_le_bytes(*count) as usize;
    let (header, tensors) =
        rest.split_at_checked(size).filter(|_| size <= MAX_HEADER_BYTES).ok_or_else(invalid)?;
    Ok((serde_json::from_slice(header)?, tensors))
}
