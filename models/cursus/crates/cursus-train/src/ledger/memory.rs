use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    accounting::{HEADER_LIMIT, JOURNAL_LIMIT},
    manifest::{Arm, Budget},
    parameters::shapes,
};

/// Per-arm f32 memory and storage payload model before starting a device. Allocator and driver
/// overhead and the operating reserve are part of the independent fit approval.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryLedger {
    pub weights: u64,
    pub trainable_tensors: usize,
    pub trainable_values: u64,
    pub frozen_values: u64,
    pub gradients: u64,
    pub accumulation: u64,
    pub optimizer: u64,
    pub optimizer_scratch: u64,
    pub activations: u64,
    pub cache: u64,
    pub projection: u64,
    pub evaluation: u64,
    pub save: u64,
    pub reload: u64,
    pub device_peak: u64,
    pub host_peak: u64,
    pub ssd_peak: u64,
}

impl MemoryLedger {
    /// Estimates phase peaks for a fixed padded shape before any device allocation.
    pub fn calculate(arm: &Arm, batch: usize, tokens: usize) -> Result<Self> {
        arm.validate()?;
        if batch == 0 || tokens < 2 || batch > i32::MAX as usize || tokens > i32::MAX as usize {
            return Err(Error::Invalid("unknown or unsupported workload peak"));
        }
        let n = batch as u128 * tokens as u128;
        let t = tokens as u128;
        let config = &arm.model;
        let width = config.width as u128;
        let depth = (config.middle_passes + 2) as u128;
        let total = config.weights()?.unique as u128;
        let inventory = shapes(config)?;
        let selected = inventory.iter().filter(|(name, _)| arm.mask.selection.contains(name));
        let trainable_tensors = selected.clone().count();
        let count: u128 = selected
            .map(|(_, shape)| shape.iter().map(|&size| size as u128).product::<u128>())
            .sum();
        let weights = total * 4;
        let gradients = weights;
        let accumulation = weights;
        let optimizer = count * 8;
        let optimizer_scratch = count * 40;
        let scores = n * t * config.heads as u128;
        let projection = n * (width * 4 + config.ff as u128 * 5) * 4;
        // All positive terms that exceed u128 also exceed the returned u64 envelope. Saturate
        // this high-degree product so optimized builds refuse it instead of wrapping.
        let activations = depth
            .saturating_mul(projection + (scores * 3 + n * width * 12) * 4)
            .saturating_add(n * config.vocab as u128 * 16);
        let cache = n * depth * config.kv_heads as u128 * config.head_dim as u128 * 2 * 4;
        let evaluation = cache + n * config.vocab as u128 * 4 + scores * 4;
        let checkpoint_header = u128::from(HEADER_LIMIT);
        let journal = u128::from(JOURNAL_LIMIT);
        let save = weights + optimizer + checkpoint_header + 48;
        let reload = 2 * save;
        let device_peak = weights + gradients + accumulation + 2 * optimizer + optimizer_scratch;
        let device_peak = device_peak.saturating_add(activations.max(evaluation).max(reload));
        let host_peak = weights + reload + 2 * journal + n * 8 + n * t * 2;
        let bytes = |size| u64::try_from(size).map_err(|_| Error::Invalid("memory peak overflow"));
        Ok(Self {
            weights: bytes(weights)?,
            trainable_tensors,
            trainable_values: bytes(count)?,
            frozen_values: bytes(total - count)?,
            gradients: bytes(gradients)?,
            accumulation: bytes(accumulation)?,
            optimizer: bytes(optimizer)?,
            optimizer_scratch: bytes(optimizer_scratch)?,
            activations: bytes(activations)?,
            cache: bytes(cache)?,
            projection: bytes(projection)?,
            evaluation: bytes(evaluation)?,
            save: bytes(save)?,
            reload: bytes(reload)?,
            device_peak: bytes(device_peak)?,
            host_peak: bytes(host_peak)?,
            ssd_peak: bytes(2 * save + 2 * journal)?,
        })
    }

    /// Static device residency for a decode-only probe. This route has no optimizer, gradient,
    /// checkpoint, or training activation allocations.
    pub(crate) fn deployment(weights: u64, cache: u64, workspace: u64) -> Result<Self> {
        let device_peak = weights
            .checked_add(cache)
            .and_then(|bytes| bytes.checked_add(workspace))
            .ok_or(Error::Admission("deployment residency overflow"))?;
        Ok(Self {
            weights,
            cache,
            device_peak,
            projection: workspace,
            evaluation: device_peak,
            trainable_tensors: 0,
            trainable_values: 0,
            frozen_values: 0,
            gradients: 0,
            accumulation: 0,
            optimizer: 0,
            optimizer_scratch: 0,
            activations: 0,
            save: 0,
            reload: 0,
            host_peak: 0,
            ssd_peak: 0,
        })
    }

    pub(crate) fn with_fit_transients(mut self) -> Result<Self> {
        self.host_peak = self
            .host_peak
            .checked_add(JOURNAL_LIMIT)
            .ok_or(Error::Admission("transient journal host bound overflow"))?;
        self.ssd_peak = self
            .ssd_peak
            .checked_add(JOURNAL_LIMIT)
            .ok_or(Error::Admission("transient journal storage bound overflow"))?;
        Ok(self)
    }

    pub(crate) fn with_input(mut self, bytes: u64) -> Result<Self> {
        self.host_peak =
            self.host_peak.checked_add(bytes).ok_or(Error::Invalid("input residency overflow"))?;
        Ok(self)
    }

    pub(crate) fn step_write_reservation(&self) -> Result<u64> {
        self.save
            .checked_add(3 * JOURNAL_LIMIT + 32)
            .ok_or(Error::Invalid("checkpoint and journal write bound overflow"))
    }

    pub(crate) fn on_host(mut self) -> Result<Self> {
        self.host_peak = self
            .host_peak
            .checked_add(self.device_peak)
            .ok_or(Error::Invalid("CPU payload peak overflow"))?;
        self.device_peak = 0;
        Ok(self)
    }

    /// Checks all effective peak bounds for the selected backend and staging residency.
    pub fn fits(&self, budget: Budget) -> bool {
        budget.present()
            && self.device_peak <= budget.device_bytes
            && self.host_peak <= budget.host_bytes
            && self.ssd_peak <= budget.ssd_bytes
    }
}
