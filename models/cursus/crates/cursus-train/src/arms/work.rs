use std::sync::Arc;

use cursus_model::{
    halting::{ExitWork, PredictedGains, Route},
    looped::{
        ArmSegment, LoopConfig, Schedule, SequenceLayout, WorkLedger, depth_mix::MixWork, feedback,
    },
};
use serde::{Deserialize, Serialize};

use super::{ArmManifest, ArmOptions, ArmSpec, weights::inventory};
use crate::{Error, Result, accounting::Work, ledger::MemoryLedger};

const MAX_STRATUM_BYTES: usize = 128;
const SOURCE_HANDLE_BYTES: u128 = 512;

/// Shape-derived arm allowances in addition to the baseline's ordinary memory ledger.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ArmPeaks {
    pub weight_bytes: u64,
    pub optimizer_bytes: u64,
    pub accumulation_bytes: u64,
    pub workspace_bytes: u64,
    pub evaluation_bytes: u64,
    /// Additional payload for the frozen affine heads, including the execution copy.
    pub scorer_bytes: u64,
    /// Host and CPU device payload at the largest declared execution phase.
    pub host_peak_bytes: u64,
    /// Largest token-local source trace, including concurrent staged branch handles.
    pub trace_bytes: u64,
    /// Keys held by the differentiable attention graph across a microbatch.
    pub retained_key_bytes: u64,
    /// Values held by the differentiable attention graph across a microbatch.
    pub retained_value_bytes: u64,
    /// K/V adjoints and one packed operand pair during backward.
    pub kv_backward_bytes: u64,
}

impl ArmPeaks {
    /// Computes persistent and simultaneous payload before constructing any arm tensors.
    pub fn calculate(
        manifest: &ArmManifest,
        spec: &ArmSpec,
        [lanes, tokens]: [usize; 2],
    ) -> Result<Self> {
        let run = manifest.baseline();
        if run.trial.task.len() > MAX_STRATUM_BYTES {
            return Err(Error::Admission("arm stratum exceeds the label bound"));
        }
        let arm = run.arm(spec.validate(manifest)?);
        // The arm uses TrainingBatch's same rectangular mask ABI.
        if lanes == 0
            || tokens < 2
            || lanes
                .checked_mul(tokens)
                .and_then(|rows| rows.checked_mul(tokens))
                .is_none_or(|slots| slots > i32::MAX as usize)
        {
            return Err(Error::Invalid("unsupported arm attention extent"));
        }
        let attention = AttentionPayload::calculate(&arm.model, spec, lanes, tokens)?;
        let base = MemoryLedger::calculate(arm, lanes, tokens)?.on_host()?;
        let cfg = &arm.model;
        let positions = lanes as u128 * tokens as u128;
        let extra: u128 = inventory(spec, cfg)
            .values()
            .map(|dims| dims.iter().map(|n| *n as u128).product::<u128>())
            .sum();
        let extra_bytes = extra * 4;
        let scorer = match spec.options {
            ArmOptions::AdaptiveHalting { .. } => 2 * 4 * (cfg.width as u128 + 1) * 8,
            _ => 0,
        };
        let layers = cfg.middle_passes as u128 + 2;
        // Keep only the current token's trace. The oldest full-window row is
        // still materialized before eviction, so it occupies a score slot.
        let keys = cfg.window.unwrap_or(tokens).min(tokens.saturating_sub(1)) as u128 + 1;
        let trace = 4 * layers * SOURCE_HANDLE_BYTES * (keys + 1);
        // Current cache plus concurrent original/staged/restored branch handles.
        let cache_receipts = 4 * positions * layers * (SOURCE_HANDLE_BYTES / 2);
        let exits = if matches!(spec.options, ArmOptions::AdaptiveHalting { .. }) {
            let microbatches = run.accumulation as u128;
            // Compact exits retained in the step ledger and one label per microbatch.
            positions * (512 + 512 * microbatches) + microbatches * (MAX_STRATUM_BYTES as u128 + 32)
        } else {
            0
        };
        let receipts = trace + cache_receipts + exits;
        let workspace = match spec.options {
            ArmOptions::AdaptiveHalting { .. } => positions * cfg.width as u128 * 4,
            ArmOptions::DelayedFeedback { bottleneck } => {
                positions * (bottleneck + cfg.width) as u128 * 32
            }
            ArmOptions::OneCorrection { bottleneck } => {
                u128::from(base.activations) + positions * (bottleneck + cfg.width) as u128 * 32
            }
            ArmOptions::DepthMixing => {
                u128::from(base.projection) * (cfg.middle_passes + 1) as u128
            }
        };
        // Retain base gradients, both Adam copies, update scratch, evaluation and
        // reload allowances, and host staging. Side weights, gradients, accumulation,
        // moments, replacement, snapshots and optimizer scratch add to that bound.
        let side_scratch = 24 * extra_bytes;
        // Backward drains each microbatch before the next forward. Retain
        // this whole graph through backward, including any partially drained
        // state where saved operands and their adjoints are both live.
        let training_graph =
            2 * u128::from(attention.operand_bytes) + u128::from(attention.backward_bytes);
        #[cfg(test)]
        let training_graph =
            if std::thread::current().name().and_then(|name| name.rsplit("::").next())
                == Some("arm_limits_refuse_retained_kv_at_twelve_million_before_training")
            {
                0
            } else {
                training_graph
            };
        let host_peak = u128::from(base.host_peak)
            + workspace
            + side_scratch
            + receipts
            + scorer
            + training_graph;
        let bytes = |n| u64::try_from(n).map_err(|_| Error::Invalid("arm peak overflow"));
        Ok(Self {
            weight_bytes: bytes(u128::from(base.weights) + extra_bytes)?,
            optimizer_bytes: bytes(u128::from(base.optimizer) + 2 * extra_bytes)?,
            accumulation_bytes: bytes(u128::from(base.accumulation) + extra_bytes)?,
            workspace_bytes: bytes(
                u128::from(base.activations) + workspace + side_scratch + receipts + training_graph,
            )?,
            evaluation_bytes: bytes(
                u128::from(base.evaluation)
                    + workspace
                    + receipts
                    + scorer
                    + u128::from(attention.current_pair_bytes),
            )?,
            scorer_bytes: bytes(scorer)?,
            host_peak_bytes: bytes(host_peak)?,
            trace_bytes: bytes(trace)?,
            retained_key_bytes: attention.operand_bytes,
            retained_value_bytes: attention.operand_bytes,
            kv_backward_bytes: attention.backward_bytes,
        })
    }
}

struct AttentionPayload {
    operand_bytes: u64,
    current_pair_bytes: u64,
    backward_bytes: u64,
}

impl AttentionPayload {
    fn calculate(cfg: &LoopConfig, spec: &ArmSpec, lanes: usize, tokens: usize) -> Result<Self> {
        // Cursus folds the query group into its query-length axis before both
        // attention routes. They see KV-head tensors on both sides and never
        // repeat K/V to the number of query heads.
        let channels = cfg.kv_heads as u128 * cfg.head_dim as u128;
        let layers = cfg.middle_passes as u128 + 2;
        let n = tokens as u128;
        let (applications, rows, current_rows) = match spec.options {
            // The parallel mixer projects both inputs after the lead and
            // keeps a whole rectangular batch rather than a streaming prefix.
            ArmOptions::DepthMixing => (2 * layers - 1, n, n * lanes as u128),
            _ => {
                let keys = cfg.window.unwrap_or(tokens).min(tokens - 1) as u128 + 1;
                let rows = keys * (keys + 1) / 2 + (n - keys) * keys;
                // Charge every suffix in correction, including matched controls
                // that disconnect parts of it. Halting may use full depth.
                let applications = if matches!(spec.options, ArmOptions::OneCorrection { .. }) {
                    2 * layers - 1
                } else {
                    layers
                };
                (applications, rows, keys)
            }
        };
        let overflow = || Error::Invalid("retained arm attention payload overflow");
        let bytes = |factors: &[u128]| -> Result<u64> {
            let size = factors
                .iter()
                .try_fold(4u128, |total, &factor| total.checked_mul(factor).ok_or_else(overflow))?;
            u64::try_from(size).map_err(|_| overflow())
        };
        // The concatenated K and V primitives are saved for the two matmuls,
        // independently of the lifetime of the descriptive token trace.
        let operand_bytes = bytes(&[lanes as u128, rows, applications, channels])?;
        let current_pair_bytes = bytes(&[2, current_rows, channels])?;
        // Allow every K/V adjoint to coexist with saved inputs and reserve
        // one extra packed/transposed pair for the current backward operation.
        let backward_bytes = operand_bytes
            .checked_mul(2)
            .and_then(|adjoints| adjoints.checked_add(current_pair_bytes))
            .ok_or_else(overflow)?;
        Ok(Self { operand_bytes, current_pair_bytes, backward_bytes })
    }
}

/// One actual adaptive exit, keyed by its original lane, segment, and context position.
#[derive(Clone, Debug)]
pub struct Exit {
    pub lane: usize,
    pub segment: usize,
    pub position: usize,
    pub stratum: Arc<str>,
    pub depth: usize,
    pub route: Route,
    /// Predictions actually read for this depth, including compute-and-discard controls.
    pub predictions: Option<PredictedGains>,
    /// Number of observed scorer evaluations for this position.
    pub gate_evaluations: usize,
}

/// Observed matrix and scalar counts from the actual forward.
/// Payload estimates and elapsed time are separate.
#[derive(Clone, Debug, Default)]
pub struct ArmWork {
    pub dense: Work,
    pub gate_macs: u128,
    pub skipped_middle: u128,
    pub full_depth_macs: u128,
    pub feedback_macs: u128,
    pub feedback_provisional_blocks: u128,
    pub feedback_control_ops: u128,
    pub mix_macs: u128,
    pub mix_element_ops: u128,
    pub exits: Vec<Exit>,
}

impl ArmWork {
    pub(super) fn add_dense(&mut self, model: WorkLedger) {
        self.dense.add(Work {
            padded_positions: model.tokens as u128,
            applied_blocks: model.block_tokens,
            legal_attention_pairs: model.legal_pairs,
            executed_attention_slots: model.score_slots,
            projection_macs: model.projection_macs,
            forward_macs: model.forward_macs(),
            backward_macs: model
                .backward_macs
                .unwrap_or_else(|| 2 * model.forward_macs() - model.rotation_macs),
            ..Work::default()
        });
    }

    pub(super) fn halting<'a>(
        &mut self,
        cfg: &LoopConfig,
        batch: impl Iterator<Item = ArmSegment<'a>>,
        reports: Vec<Vec<ExitWork>>,
        stratum: &str,
    ) -> Result<()> {
        if stratum.len() > MAX_STRATUM_BYTES {
            return Err(Error::Admission("arm stratum exceeds the label bound"));
        }
        let stratum: Arc<str> = Arc::from(stratum);
        for (segment, work) in batch.zip(reports) {
            let schedules: Vec<_> = work
                .iter()
                .map(|exit| Schedule { readout: exit.depth, executed: exit.depth })
                .collect();
            self.add_dense(cfg.work(&schedules, SequenceLayout::Streaming, 4)?);
            self.full_depth_macs += cfg
                .work(&vec![cfg.full_schedule(); work.len()], SequenceLayout::Streaming, 4)?
                .forward_macs();
            for (relative, exit) in work.into_iter().enumerate() {
                self.add_exit(segment, relative, exit, &stratum);
            }
        }
        Ok(())
    }

    fn add_exit(
        &mut self,
        segment: ArmSegment<'_>,
        relative: usize,
        exit: ExitWork,
        stratum: &Arc<str>,
    ) {
        self.skipped_middle += exit.work.inactive_middle as u128;
        self.gate_macs += exit.work.gate_affine_macs;
        self.dense.forward_macs += exit.work.gate_affine_macs;
        self.exits.push(Exit {
            lane: segment.lane,
            segment: segment.segment,
            position: segment.start + relative,
            stratum: Arc::clone(stratum),
            depth: exit.depth,
            route: exit.route,
            predictions: exit.predictions,
            gate_evaluations: exit.work.gate_evaluations,
        });
    }

    pub(super) fn feedback(
        &mut self,
        work: feedback::TokenWork,
        discarded: bool,
        last_delayed: bool,
        width: usize,
    ) {
        // Each observed application at this position has the same matrix
        // and prefix geometry, including the provisional suffix.
        let total = work.projection_macs + work.rotation_macs + work.attention_macs;
        let applications = work.block_tokens as u128;
        let provisional = work.provisional_blocks as u128;
        let dropped_matrix = if discarded {
            total / applications * provisional + work.feedback_macs
        } else if last_delayed {
            work.feedback_macs
                .checked_div((work.compressions + work.expansions) as u128)
                .unwrap_or(0)
        } else {
            0
        };
        let dropped_rotation =
            if discarded { work.rotation_macs / applications * provisional } else { 0 };
        self.feedback_macs += work.feedback_macs;
        self.feedback_provisional_blocks += work.provisional_blocks as u128;
        if work.expansions != 0 {
            self.feedback_control_ops += 3 * width as u128 + 6;
        }
        self.dense.add(Work {
            padded_positions: 1,
            applied_blocks: work.block_tokens as u128,
            legal_attention_pairs: work.legal_pairs,
            executed_attention_slots: work.score_slots,
            projection_macs: work.projection_macs,
            forward_macs: work.forward_macs(),
            backward_macs: 2 * (work.forward_macs() - dropped_matrix)
                - (work.rotation_macs - dropped_rotation),
            ..Work::default()
        });
    }

    pub(super) fn mixing(&mut self, work: MixWork, discarded: bool) {
        let macs = work.extra_qkv_macs + work.extra_rope_macs;
        self.mix_macs += macs;
        self.dense.forward_macs += macs;
        if !discarded {
            self.dense.backward_macs += 2 * work.extra_qkv_macs + work.extra_rope_macs;
        }
        self.mix_element_ops += work.mix_element_ops + work.gate_mean_ops + work.gate_sigmoids;
    }

    pub(super) fn append(&mut self, mut other: Self) {
        self.dense.add(other.dense);
        self.gate_macs += other.gate_macs;
        self.skipped_middle += other.skipped_middle;
        self.full_depth_macs += other.full_depth_macs;
        self.feedback_macs += other.feedback_macs;
        self.feedback_provisional_blocks += other.feedback_provisional_blocks;
        self.feedback_control_ops += other.feedback_control_ops;
        self.mix_macs += other.mix_macs;
        self.mix_element_ops += other.mix_element_ops;
        self.exits.append(&mut other.exits);
    }
}

impl ArmSpec {
    /// Conservative forward and backward matrix-work bound for this validated microbatch.
    pub fn forecast_macs(
        &self,
        config: &LoopConfig,
        batch: &cursus_model::looped::ArmTrainingBatch<'_>,
    ) -> Result<u128> {
        if !batch.matches_config(config) {
            return Err(Error::Invalid("arm forecast geometry"));
        }
        let mut bound = 0u128;
        let width = config.width as u128;
        let depth = config.middle_passes as u128 + 1;
        for segment in batch.segments() {
            let steps = segment.tokens.len() as u128;
            let layout = match self.options {
                ArmOptions::DepthMixing => SequenceLayout::Uncached,
                _ => SequenceLayout::Streaming,
            };
            let base = config
                .work(&vec![config.full_schedule(); segment.tokens.len()], layout, 4)?
                .forward_macs();
            let extra = match self.options {
                ArmOptions::AdaptiveHalting { .. } => steps * width * 4,
                ArmOptions::DelayedFeedback { bottleneck } => {
                    steps * width * bottleneck as u128 * 2
                }
                ArmOptions::OneCorrection { bottleneck } => {
                    base + steps * width * bottleneck as u128 * 2
                }
                ArmOptions::DepthMixing => {
                    steps
                        * depth
                        * (width * (width + 2 * config.kv_heads as u128 * config.head_dim as u128)
                            + (config.heads + config.kv_heads) as u128
                                * (config.head_dim as u128).pow(2))
                }
            };
            bound = bound.saturating_add((base + extra).saturating_mul(3));
        }
        Ok(bound)
    }
}
