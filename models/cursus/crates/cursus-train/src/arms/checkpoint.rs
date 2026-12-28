use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use super::{
    ArmManifest, ArmOptions, ArmSpec, Switches, SyntheticArm,
    session::synthetic_limits,
    tensors::{TensorRecord, capture, restore},
    weights::{ArmWeights, inventory},
};
use crate::{
    Error, Result,
    manifest::{ArmId, Seeds},
    parameters::{replace, shapes, weights},
    state::Rng,
};

const VERSION: u32 = 1;
const MAGIC: &[u8] = b"cursus-arm-checkpoint-v2";
const MAX_FRAME: usize = 16 * 1024 * 1024;

#[derive(Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Binding {
    version: u32,
    dense: ArmId,
    baseline_sha256: String,
    sidecar_sha256: String,
    switches: Switches,
    spec: ArmSpec,
    seeds: Seeds,
}

impl Binding {
    pub fn new(manifest: &ArmManifest, spec: &ArmSpec) -> Result<Self> {
        Ok(Self {
            version: VERSION,
            dense: spec.validate(manifest)?,
            baseline_sha256: manifest.baseline_sha256().into(),
            sidecar_sha256: manifest
                .sidecar_sha256()
                .ok_or(Error::Invalid("missing arm sidecar"))?
                .into(),
            switches: manifest.switches(),
            spec: spec.clone(),
            seeds: manifest.baseline().seeds,
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    binding: Binding,
    capacity: [usize; 2],
    step: u64,
    side_active_steps: u64,
    rng: Rng,
    backbone: Vec<TensorRecord>,
    side: Vec<TensorRecord>,
}

impl SyntheticArm {
    /// Captures exact tensor bits, named Adam times, selection and sample stream.
    /// The enclosing metered frame must authenticate the complete returned bytes.
    pub fn checkpoint_bytes(&self) -> Result<Vec<u8>> {
        let binding = Binding::new(&self.manifest, &self.spec)?;
        let cfg = self.model.config();
        let payload = Payload {
            binding,
            capacity: self.capacity,
            step: self.step,
            side_active_steps: self.side_active_steps,
            rng: self.rng,
            backbone: capture(weights(&self.model)?, &shapes(cfg)?, &self.dense_adam)?,
            side: capture(self.side.values.clone(), &inventory(&self.spec, cfg), &self.side_adam)?,
        };
        encode(MAGIC, &payload)
    }

    /// Restores a cold synthetic optimizer boundary only for the exact expected manifest and arm.
    pub fn resume(
        manifest: ArmManifest,
        spec: ArmSpec,
        capacity: [usize; 2],
        bytes: &[u8],
    ) -> Result<Self> {
        let payload: Payload = decode(MAGIC, bytes)?;
        let binding = Binding::new(&manifest, &spec)?;
        let _ = synthetic_limits(&manifest, &spec, capacity)?;
        let run = manifest.baseline();
        if payload.binding != binding
            || payload.capacity != capacity
            || payload.step > run.schedule.steps
            || !valid_activity(&spec, payload.step, payload.side_active_steps)
            || !valid_rng(payload.rng, run.seeds.data, payload.step, run.accumulation)
        {
            return Err(Error::Invalid("arm checkpoint identity or sampling counters"));
        }
        let arm = run.arm(binding.dense);
        let device = Device::flex().autodiff();
        let selection = &arm.mask.selection;
        let (dense, dense_adam) = restore(
            payload.backbone,
            &shapes(&arm.model)?,
            |name| {
                let steps = if selection.contains(name) { payload.step } else { 0 };
                (steps, steps)
            },
            &device,
        )?;
        let (side, side_adam) = restore(
            payload.side,
            &inventory(&spec, &arm.model),
            |_| (payload.side_active_steps, payload.side_active_steps),
            &device,
        )?;
        let mut restored = Self::start(manifest, spec, capacity)?;
        restored.model = replace(restored.model, dense)?;
        restored.side = ArmWeights {
            values: side.into_iter().map(|(name, tensor)| (name, tensor.require_grad())).collect(),
        };
        restored.step = payload.step;
        restored.side_active_steps = payload.side_active_steps;
        restored.rng = payload.rng;
        restored.dense_adam = dense_adam;
        restored.side_adam = side_adam;
        Ok(restored)
    }
}

pub(super) fn valid_activity(spec: &ArmSpec, step: u64, active_steps: u64) -> bool {
    if !spec.side_gradients(true) {
        return active_steps == 0;
    }
    if matches!(spec.options, ArmOptions::DelayedFeedback { .. }) {
        active_steps <= step
    } else {
        active_steps == step
    }
}

fn valid_rng(rng: Rng, seed: u64, step: u64, accumulation: usize) -> bool {
    let mut sample = Rng { state: seed, draws: 0 };
    sample.draw();
    let increment = sample.state.wrapping_sub(seed);
    Some(rng.draws) == step.checked_mul(accumulation as u64)
        && rng.state == seed.wrapping_add(increment.wrapping_mul(rng.draws))
}

pub(super) fn encode<T: Serialize>(magic: &[u8], payload: &T) -> Result<Vec<u8>> {
    let body = serde_json::to_vec(payload)?;
    if body.len() > MAX_FRAME {
        return Err(Error::Invalid("arm payload bytes"));
    }
    let mut bytes = magic.to_vec();
    bytes.push(b'\n');
    bytes.extend(body);
    Ok(bytes)
}

pub(super) fn decode<T: for<'de> Deserialize<'de>>(magic: &[u8], bytes: &[u8]) -> Result<T> {
    let rest = bytes
        .strip_prefix(magic)
        .and_then(|rest| rest.strip_prefix(b"\n"))
        .filter(|rest| rest.len() <= MAX_FRAME)
        .ok_or(Error::Invalid("arm payload version or bytes"))?;
    Ok(serde_json::from_slice(rest)?)
}
