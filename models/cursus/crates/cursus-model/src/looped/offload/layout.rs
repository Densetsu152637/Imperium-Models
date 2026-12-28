use burn::tensor::FloatDType;

use super::OffloadError;
use crate::looped::{LoopConfig, Schedule};

/// How the two vocabulary projections are scheduled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SplitExecution {
    /// Complete the primary projection before submitting the CPU projection.
    Serial,
    /// Submit the CPU projection before starting the primary projection.
    Concurrent,
}

/// Placement of the single tied embedding and readout table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VocabularyPlacement {
    /// Keep the entire tied table on the primary device.
    Primary,
    /// Keep token IDs before the seam on primary and the remaining IDs on a CPU worker.
    Split {
        /// Number of consecutive vocabulary rows at the end of the table.
        cpu_suffix: usize,
        /// Projection scheduling policy.
        execution: SplitExecution,
    },
}

/// Fixed inference policy and the host payload limit used during placement.
#[derive(Clone, Copy, Debug)]
pub struct OffloadOptions {
    /// Selected readout and executed middle depths.
    pub schedule: Schedule,
    /// Precision used on primary. CPU weights are rounded to this precision and widened.
    pub dtype: FloatDType,
    /// Placement of the tied table.
    pub placement: VocabularyPlacement,
    /// Maximum host tensor payload during load, excluding the mapped checkpoint file.
    pub max_load_host_bytes: usize,
}

/// Payload bytes for the explicit placement and transfer buffers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OffloadFootprint {
    /// Bytes in the checkpoint file understood by the file-backed loader.
    pub checkpoint_file_bytes: u64,
    /// Full F32 staging weights on the CPU.
    pub host_staging_bytes: usize,
    /// Conservative load peak including staging and transient host tensor payload.
    pub load_host_peak_bytes: usize,
    /// Primary tied table payload, checked at the actual upload.
    pub primary_tied_bytes: usize,
    /// CPU tied shard payload (widened F32), allocated once.
    pub cpu_tied_bytes: usize,
    /// Steady primary model payload and primary weight payload peak during load.
    pub primary_weights_bytes: usize,
    /// Conservative bound on per-row explicit staging, readback and join buffers on the host.
    pub row_host_buffer_bytes: usize,
    /// Bound on explicit input, normalized row and projected row payload on primary.
    pub row_primary_buffer_bytes: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub first_cpu_id: usize,
    pub vocab: usize,
    pub width: usize,
    pub dtype: FloatDType,
    pub execution: Option<SplitExecution>,
}

impl Layout {
    pub fn new(config: &LoopConfig, options: OffloadOptions) -> Result<Self, OffloadError> {
        config.check_schedule(options.schedule)?;
        if !matches!(options.dtype, FloatDType::F32 | FloatDType::BF16) {
            return Err(OffloadError::Configuration("primary precision must be F32 or BF16"));
        }
        let (first_cpu_id, execution) = match options.placement {
            VocabularyPlacement::Primary => (config.vocab, None),
            VocabularyPlacement::Split { cpu_suffix, execution } => {
                if cpu_suffix == 0 || cpu_suffix >= config.vocab {
                    return Err(OffloadError::Configuration(
                        "both vocabulary shards must be nonempty",
                    ));
                }
                (config.vocab - cpu_suffix, Some(execution))
            }
        };
        Ok(Self {
            first_cpu_id,
            vocab: config.vocab,
            width: config.width,
            dtype: options.dtype,
            execution,
        })
    }

    pub fn cpu_rows(self) -> usize {
        self.vocab - self.first_cpu_id
    }

    pub fn element_bytes(self) -> usize {
        match self.dtype {
            FloatDType::BF16 => 2,
            _ => 4,
        }
    }

    pub fn footprint(
        self,
        config: &LoopConfig,
        file_bytes: u64,
    ) -> Result<OffloadFootprint, OffloadError> {
        let weights = config.weights()?;
        let width = self.width as u128;
        let precision = self.element_bytes() as u128;
        let cpu_elements = self.cpu_rows() as u128 * width;
        let staging = weights.unique as u128 * 4;
        // Bound one parameter's source, readback and conversion by the larger of
        // the embedding or a whole stored block. In the placement phase the full
        // source table may coexist with the newly materialized shard buffers.
        let largest = weights.embedding.max(weights.block) as u128;
        let load_host_peak = staging + largest * 24;
        Ok(OffloadFootprint {
            checkpoint_file_bytes: file_bytes,
            host_staging_bytes: to_bytes(staging)?,
            load_host_peak_bytes: to_bytes(load_host_peak)?,
            primary_tied_bytes: to_bytes(self.first_cpu_id as u128 * width * precision)?,
            cpu_tied_bytes: to_bytes(cpu_elements * 4)?,
            primary_weights_bytes: to_bytes((weights.unique as u128 - cpu_elements) * precision)?,
            row_host_buffer_bytes: to_bytes((width * 4 + self.vocab as u128 * 3) * 4)?,
            row_primary_buffer_bytes: to_bytes(
                (width * 3 + self.first_cpu_id as u128) * precision,
            )?,
        })
    }
}

fn to_bytes(bytes: u128) -> Result<usize, OffloadError> {
    usize::try_from(bytes).map_err(|_| crate::looped::LoopError::Bounds.into())
}
