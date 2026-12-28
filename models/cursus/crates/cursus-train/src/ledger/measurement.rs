use serde::{Deserialize, Serialize};

use crate::{Error, Result, manifest::ArmId};

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Independently metered time, transfer, phase and device observations.
pub struct Measurements {
    pub prefill_ms: u64,
    pub decode_ms: u64,
    pub evaluation_ms: u64,
    pub checkpoint_ms: u64,
    pub elapsed_ms: u64,
    pub allocation_ms: u64,
    pub billed_microusd: u64,
    pub transfer_bytes: u64,
    pub resident_bytes: u64,
    pub input_bytes: u64,
    pub ssd_write_bytes: u64,
    pub peaks: Vec<PhasePeak>,
    pub core_clock_mhz: u32,
    pub memory_clock_mhz: u32,
    pub thermal_celsius: f32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// The measured resource peaks for one execution phase.
pub struct PhasePeak {
    pub phase: String,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub ssd_bytes: u64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Exact input and resource records, with measurement when available.
pub struct ResourceRecord {
    pub arm: ArmId,
    pub initialized: bool,
    pub lengths: Vec<usize>,
    pub prefill_split: Option<usize>,
    pub batches: Vec<BatchRecord>,
    pub useful_targets: u64,
    /// Exact lossless source bytes credited once. Padding, retries and structural IDs earn zero.
    pub useful_source_bytes: u64,
    pub measurements: Option<Measurements>,
}

/// Actual delivery in one microbatch or decode prompt. An absent prefill is a training batch.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BatchRecord {
    pub lengths: Vec<usize>,
    pub prefill_tokens: Option<usize>,
}

impl ResourceRecord {
    /// Constructs a synthetic, explicitly unmeasured resource fixture.
    pub fn synthetic(
        arm: ArmId,
        lengths: &[usize],
        prefill_split: usize,
        useful_source_bytes: u64,
    ) -> Result<Self> {
        let result = Self {
            arm,
            initialized: true,
            lengths: lengths.to_vec(),
            prefill_split: Some(prefill_split),
            batches: vec![BatchRecord {
                lengths: lengths.to_vec(),
                prefill_tokens: Some(prefill_split),
            }],
            useful_targets: 0,
            useful_source_bytes,
            measurements: None,
        };
        result.validate()?;
        Ok(result)
    }

    /// Refuses inconsistent lengths and incomplete or inconsistent measurements.
    pub fn validate(&self) -> Result<()> {
        if self.lengths.contains(&0)
            || self.batches.iter().any(|batch| {
                batch.lengths.is_empty()
                    || batch.prefill_tokens.is_some_and(|split| split > batch.lengths[0])
            })
            || !self.batches.iter().flat_map(|batch| &batch.lengths).eq(&self.lengths)
            || self.prefill_split.is_some_and(|split| {
                !self.batches.iter().any(|batch| batch.prefill_tokens == Some(split))
            })
        {
            return Err(Error::Invalid("missing batch lengths or inconsistent prefill split"));
        }
        if let Some(m) = &self.measurements
            && (m.elapsed_ms == 0
                || m.allocation_ms > m.elapsed_ms
                || !m.thermal_celsius.is_finite()
                || m.core_clock_mhz == 0
                || m.memory_clock_mhz == 0
                || m.peaks.is_empty()
                || m.peaks.iter().any(|peak| peak.phase.trim().is_empty())
                || u128::from(m.prefill_ms)
                    + u128::from(m.decode_ms)
                    + u128::from(m.evaluation_ms)
                    + u128::from(m.checkpoint_ms)
                    > u128::from(m.elapsed_ms))
        {
            return Err(Error::Invalid("missing or inconsistent resource measurements"));
        }
        Ok(())
    }

    /// Returns useful token and lossless source-byte rates when measured.
    pub fn throughput(&self) -> Option<(f64, f64)> {
        let elapsed = self.measurements.as_ref()?.elapsed_ms;
        (elapsed > 0).then(|| {
            (
                self.useful_targets as f64 * 1000.0 / elapsed as f64,
                self.useful_source_bytes as f64 * 1000.0 / elapsed as f64,
            )
        })
    }
}
