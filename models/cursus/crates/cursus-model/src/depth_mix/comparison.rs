//! Matched initialized comparison for the dense CPU reference.

use burn::tensor::activation::log_softmax;
use burn::tensor::{Int, Tensor, TensorData};
use serde::Deserialize;

use super::super::{LoopError, LoopLm, SequenceLayout, WorkLedger};
use super::{DepthMix, MixMode, MixToken, MixWork, TrainingSourceRetention};

/// One fixed-depth comparison on common token and target IDs.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairSpec {
    /// Full middle depth claimed for the ordinary arm.
    pub ordinary_depth: usize,
    /// Full middle depth claimed for the gated arm.
    pub mixed_depth: usize,
    /// Input IDs. The suffix after the prefill chunks is run as decode.
    pub tokens: Vec<usize>,
    /// One next-token target per input position.
    pub targets: Vec<usize>,
    /// Nonzero prefill chunk lengths, leaving at least one decode token.
    pub prefill_chunks: Vec<usize>,
    /// Maximum permitted payload of one carried parallel source tensor, in bytes.
    pub source_carry_budget_bytes: u128,
}

/// A rejected pair or a failed reference execution.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PairError {
    /// Both arms must execute the supplied backbone at the same full depth.
    #[error("both arms must execute the same full middle depth of the supplied backbone")]
    Depth,
    /// Input, targets or phase boundaries are inconsistent.
    #[error("expected aligned next-token targets and nonempty prefill and decode phases")]
    Input,
    /// The source payload would exceed the caller's bound.
    #[error("carried source payload {required} bytes exceeds budget {budget} bytes")]
    SourceCarryBudget {
        /// Payload predicted for the parallel pass.
        required: u128,
        /// Maximum admitted payload.
        budget: u128,
    },
    /// Mean target NLL was nonfinite or its tensor could not be read.
    #[error("initialized target NLL is unavailable or nonfinite")]
    Quality,
    /// Decoder validation failed.
    #[error(transparent)]
    Decoder(#[from] LoopError),
}

/// Initialized measurements and shape-derived work for a fixed-depth pair.
#[derive(Debug)]
pub struct PairRecord {
    /// Ordinary attention on the common frozen model.
    pub ordinary: ArmRecord,
    /// Gated adjacent-depth mixing on the same frozen model.
    pub mixed: ArmRecord,
}

/// Separate reporting fields for one arm.
#[derive(Debug)]
pub struct ArmRecord {
    /// Training-path work, estimated by tensor shape.
    pub training: TrainingRecord,
    /// Token-ordered prefill over the specified chunks.
    pub prefill: PhaseRecord,
    /// Incremental decoding after the same prefill.
    pub decode: PhaseRecord,
    /// Persistent cache payload after each phase.
    pub memory: MemoryRecord,
    /// Mean target losses on initialized logits.
    pub quality: QualityRecord,
}

/// Parallel forward and analytical backward costs. No optimizer or timing data.
#[derive(Debug)]
pub struct TrainingRecord {
    /// Work of the ordinary dense computation at the matched depth.
    pub dense: WorkLedger,
    /// Extra forward work and source payload for the mixer.
    pub mixer: MixWork,
    /// Shape-based MACs for backward through the extra QKV linear and rotation.
    pub extra_backward_matrix_macs: u128,
    /// Logical mixer-source payload across all active training layers.
    pub source_retention: TrainingSourceRetention,
}

/// Token-ordered work for one phase, excluding timing.
#[derive(Debug)]
pub struct PhaseRecord {
    /// Tokens processed in this phase.
    pub tokens: usize,
    /// Dense matrix work with the causal prefix present.
    pub dense_forward_macs: u128,
    /// Additional mixer work in this phase.
    pub mixer: MixWork,
}

/// Persistent tensor payload directly observed in the streaming state.
#[derive(Debug)]
pub struct MemoryRecord {
    /// K/V bytes after prefill.
    pub prefill_kv_bytes: u128,
    /// K/V bytes after decode.
    pub decode_kv_bytes: u128,
    /// Raw source bytes retained across tokens.
    pub retained_source_bytes: u128,
}

/// Target NLL in nats per token. These are initialized fixture values.
#[derive(Debug)]
pub struct QualityRecord {
    /// Mean target NLL from the parallel training path.
    pub parallel_target_nll: f32,
    /// Mean target NLL from token-ordered prefill and decode.
    pub streaming_target_nll: f32,
}

/// Executes both arms on the same initialized backbone, depth, IDs and phases.
///
/// The caller supplies initialized weights. Counts are shape-based or tensor payload
/// lengths; elapsed time, true peak memory and trained quality are unmeasured.
pub fn compare_initialized(model: &LoopLm, spec: &PairSpec) -> Result<PairRecord, PairError> {
    let config = model.config();
    if spec.ordinary_depth != config.middle_passes || spec.mixed_depth != config.middle_passes {
        return Err(PairError::Depth);
    }
    let prefill_len = checked_prefill_len(spec)?;
    for &id in spec.tokens.iter().chain(&spec.targets) {
        config.check_token(id)?;
    }
    let item_bytes = model.embedding_weight().dtype().size();
    let required = spec.tokens.len() as u128 * config.width as u128 * item_bytes as u128;
    if required > spec.source_carry_budget_bytes {
        return Err(PairError::SourceCarryBudget {
            required,
            budget: spec.source_carry_budget_bytes,
        });
    }
    let schedules = vec![config.full_schedule(); spec.tokens.len()];
    let training = config.work(&schedules, SequenceLayout::Uncached, item_bytes)?;
    let prefill = config.work(&schedules[..prefill_len], SequenceLayout::Streaming, item_bytes)?;
    let overall = config.work(&schedules, SequenceLayout::Streaming, item_bytes)?;
    let dense = DenseWork {
        training,
        prefill_macs: prefill.forward_macs(),
        decode_macs: overall.forward_macs() - prefill.forward_macs(),
    };
    let ordinary = run(model, spec, MixMode::Disabled, prefill_len, &dense)?;
    let mixed = run(model, spec, MixMode::Gated, prefill_len, &dense)?;
    Ok(PairRecord { ordinary, mixed })
}

fn checked_prefill_len(spec: &PairSpec) -> Result<usize, PairError> {
    let len = spec.tokens.len();
    if len < 2 || len > i32::MAX as usize || spec.targets.len() != len {
        return Err(PairError::Input);
    }
    if spec.tokens[1..] != spec.targets[..len - 1] || spec.prefill_chunks.contains(&0) {
        return Err(PairError::Input);
    }
    spec.prefill_chunks
        .iter()
        .try_fold(0_usize, |sum, &chunk| sum.checked_add(chunk))
        .filter(|&prefill_len| prefill_len > 0 && prefill_len < len)
        .ok_or(PairError::Input)
}

struct DenseWork {
    training: WorkLedger,
    prefill_macs: u128,
    decode_macs: u128,
}

fn run(
    model: &LoopLm,
    spec: &PairSpec,
    mode: MixMode,
    prefill_len: usize,
    dense: &DenseWork,
) -> Result<ArmRecord, PairError> {
    let arm = DepthMix::new(model, mode);
    let parallel = arm.forward(&spec.tokens)?;
    let parallel_target_nll = mean_target_nll(parallel.output.logits, &spec.targets)?;
    let training = TrainingRecord {
        dense: dense.training,
        mixer: parallel.mix,
        extra_backward_matrix_macs: 2 * parallel.mix.extra_qkv_macs + parallel.mix.extra_rope_macs,
        source_retention: parallel.training_sources,
    };
    let mut state = arm.new_state(0, spec.tokens.len())?;
    let mut streamed = Vec::with_capacity(spec.tokens.len());
    let mut prefill_work = MixWork::default();
    let mut offset = 0;
    for &chunk in &spec.prefill_chunks {
        let end = offset + chunk;
        for output in arm.prefill(&mut state, &spec.tokens[offset..end])? {
            collect(output, &mut streamed, &mut prefill_work);
        }
        offset = end;
    }
    let prefill_kv_bytes = state.retained_kv_bytes();
    let mut decode_work = MixWork::default();
    for &id in &spec.tokens[prefill_len..] {
        collect(arm.step(&mut state, id)?, &mut streamed, &mut decode_work);
    }
    let streaming_target_nll = mean_target_nll(Tensor::cat(streamed, 1), &spec.targets)?;
    Ok(ArmRecord {
        training,
        prefill: PhaseRecord {
            tokens: prefill_len,
            dense_forward_macs: dense.prefill_macs,
            mixer: prefill_work,
        },
        decode: PhaseRecord {
            tokens: spec.tokens.len() - prefill_len,
            dense_forward_macs: dense.decode_macs,
            mixer: decode_work,
        },
        memory: MemoryRecord {
            prefill_kv_bytes,
            decode_kv_bytes: state.retained_kv_bytes(),
            retained_source_bytes: state.retained_source_bytes(),
        },
        quality: QualityRecord { parallel_target_nll, streaming_target_nll },
    })
}

fn collect(output: MixToken, logits: &mut Vec<Tensor<3>>, work: &mut MixWork) {
    work.append(output.mix);
    logits.push(output.output.logits);
}

fn mean_target_nll(logits: Tensor<3>, targets: &[usize]) -> Result<f32, PairError> {
    let ids: Vec<_> = targets.iter().map(|&id| id as i32).collect();
    let target = TensorData::new(ids, [1, targets.len(), 1]);
    let index = Tensor::<3, Int>::from_data(target, &logits.device());
    let mean = log_softmax(logits, 2).gather(2, index).neg().mean().into_data();
    let values = mean.convert::<f32>().try_into_vec::<f32>().map_err(|_| PairError::Quality)?;
    values.first().copied().filter(|value| value.is_finite()).ok_or(PairError::Quality)
}
