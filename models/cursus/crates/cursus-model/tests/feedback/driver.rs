//! Versioned initialized drivers for ordinary and shared-loop contrasts.

#[path = "driver/baseline.rs"]
mod baseline;

use burn::module::Module;
use burn::tensor::{Device, Tensor};
use cursus_model::looped::feedback::{Feedback, FeedbackMode, TokenWork};
use cursus_model::looped::{LoopConfig, MiddleWeights};
use serde::Deserialize;

use super::fixture::{config, model, values, weights_with_bottleneck};

const SOURCE: &str = include_str!("../../../../../../experiments/princeps-feedback/pair-v1.json");

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Measurement {
    Unmeasured,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    middle_passes: usize,
    ff: usize,
}

impl Control {
    fn config(&self, pair: &Pair, middle_weights: MiddleWeights) -> LoopConfig {
        LoopConfig {
            middle_passes: self.middle_passes,
            ff: self.ff,
            middle_weights,
            ..pair.backbone.clone()
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SharedWeightControl {
    config: Control,
    bottleneck: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkControl {
    config: Control,
    forward_delta: u64,
    backward_delta: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    version: u32,
    backbone: LoopConfig,
    bottleneck: usize,
    ids: Vec<usize>,
    targets: Vec<usize>,
    prompt_chunks: Vec<usize>,
    weight_control: Control,
    shared_weight_control: SharedWeightControl,
    delayed_work: WorkControl,
    correction_work: WorkControl,
    timing: Measurement,
    peak_memory: Measurement,
}

impl Pair {
    fn load() -> Self {
        let fixture: Self = serde_json::from_str(SOURCE).unwrap();
        assert_eq!(fixture.version, 1);
        assert_eq!(fixture.backbone, config(Some(3)));
        assert_eq!(fixture.bottleneck, 6);
        assert_eq!(fixture.shared_weight_control.bottleneck, 5);
        assert_eq!(fixture.ids, [2, 11, 5, 13, 3]);
        assert_eq!(fixture.targets.len(), fixture.ids.len());
        assert_eq!(fixture.ids[1..], fixture.targets[..fixture.ids.len() - 1]);
        assert!(fixture.targets.iter().all(|&id| id < fixture.backbone.vocab));
        assert_eq!(fixture.prompt_chunks, [2, 1]);
        assert!(matches!(fixture.timing, Measurement::Unmeasured));
        assert!(matches!(fixture.peak_memory, Measurement::Unmeasured));
        fixture
    }

    fn prompt_len(&self) -> usize {
        self.prompt_chunks.iter().sum()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Delayed,
    Correction,
}

struct Run {
    weights: usize,
    work: Vec<TokenWork>,
    target_nll: Vec<f64>,
    middle_gradient_adds: u128,
}

impl Run {
    fn forward_macs(&self) -> u128 {
        self.work.iter().map(TokenWork::forward_macs).sum()
    }

    // Two derivatives of each tracked matrix product, one for fixed RoPE.
    // A delayed compression after the last target has no downstream objective.
    fn estimated_backward_macs(&self) -> u128 {
        let fixed_rotations = self.work.iter().map(|work| work.rotation_macs).sum::<u128>();
        let mut forward = self.forward_macs();
        let last = self.work.last().unwrap();
        if last.sidecar_write_bytes > 0 {
            let projections = (last.compressions + last.expansions) as u128;
            forward -= last.feedback_macs / projections;
        }
        2 * forward - fixed_rotations
    }
}

fn estimated_middle_gradient_adds(cfg: &LoopConfig, work: &[TokenWork]) -> u128 {
    let stored = match cfg.middle_weights {
        MiddleWeights::Untied => cfg.middle_passes,
        MiddleWeights::Shared => 1,
    };
    let applications: usize = work
        .iter()
        .map(|token| token.block_tokens - 2 - usize::from(token.provisional_blocks > 0))
        .sum();
    (applications - stored) as u128 * cfg.weights().unwrap().block as u128
}

fn score_targets<'a>(logits: impl Iterator<Item = &'a Tensor<3>>, targets: &[usize]) -> Vec<f64> {
    let losses: Vec<_> = logits
        .zip(targets)
        .map(|(logits, &target)| {
            let logits = values(logits);
            assert!(logits.iter().all(|value| value.is_finite()));
            let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let partition = logits.iter().map(|&logit| (f64::from(logit) - max).exp()).sum::<f64>();
            max + partition.ln() - f64::from(logits[target])
        })
        .collect();
    assert_eq!(losses.len(), targets.len());
    assert!(losses.iter().all(|value| value.is_finite() && *value > 0.0));
    losses
}

fn exercise_feedback(pair: &Pair, arm: Arm, bottleneck: usize) -> Run {
    let device = Device::flex();
    let cfg = &pair.backbone;
    let model = model(cfg.clone(), &device);
    assert_eq!(model.num_params(), cfg.weights().unwrap().unique);
    let weights = weights_with_bottleneck(&device, bottleneck, false);
    let extra_weights: usize = weights.down.dims().into_iter().product::<usize>()
        + weights.up.dims().into_iter().product::<usize>();
    let mode = match arm {
        Arm::Delayed => FeedbackMode::Delayed(weights),
        Arm::Correction => FeedbackMode::SingleCorrection(weights),
    };
    let decoder = Feedback::new(&model, mode).unwrap();
    let mut state = decoder.new_state(9, pair.ids.len()).unwrap();
    let mut outputs = Vec::new();
    let mut offset = 0;
    for &chunk in &pair.prompt_chunks {
        let end = offset + chunk;
        outputs.extend(decoder.prefill(&mut state, &pair.ids[offset..end]).unwrap());
        offset = end;
    }
    for &id in &pair.ids[offset..] {
        outputs.push(decoder.step(&mut state, id).unwrap());
    }
    assert_eq!(state.position(), pair.ids.len());
    assert_eq!(offset, pair.prompt_len());
    let work: Vec<_> = outputs.iter().map(|output| output.work).collect();
    let target_nll = score_targets(outputs.iter().map(|token| &token.trace.logits), &pair.targets);
    let middle_gradient_adds = estimated_middle_gradient_adds(cfg, &work);
    Run { weights: model.num_params() + extra_weights, work, target_nll, middle_gradient_adds }
}

fn check_active_work(run: &Run, arm: Arm, bottleneck: usize) {
    let corrected = arm == Arm::Correction;
    let blocks = if corrected { 7 } else { 4 };
    let projection = bottleneck as u128 * 8;
    let compact_bytes = bottleneck as u128 * 4;
    let reads = |count| blocks as u128 * count * 32;
    for (position, work) in run.work.iter().enumerate() {
        let cached = position.min(3);
        let expand = usize::from(corrected || position > 0);
        let scores = (cached + 1) as u128 * 2;
        assert_eq!(work.scalar_bytes, 4);
        assert_eq!(work.block_tokens, blocks);
        assert_eq!(work.provisional_blocks, if corrected { 3 } else { 0 });
        assert_eq!(work.readouts, 1);
        assert_eq!(work.compressions, 1);
        assert_eq!(work.expansions, expand);
        assert_eq!(work.validation_readbacks, 1 + expand);
        assert_eq!(work.score_slots, blocks as u128 * scores);
        assert_eq!(work.legal_pairs, blocks as u128 * 2 * (position + 1).min(3) as u128);
        assert_eq!(work.projection_macs, blocks as u128 * 480);
        assert_eq!(work.rotation_macs, blocks as u128 * 48);
        assert_eq!(work.attention_macs, blocks as u128 * scores * 8);
        assert_eq!(work.readout_macs, 136);
        assert_eq!(work.feedback_macs, (1 + expand as u128) * projection);
        assert_eq!(work.cache_read_bytes, reads(cached as u128));
        assert_eq!(work.cache_write_bytes, 128);
        assert_eq!(work.retained_kv_bytes, 128 * (position + 1).min(3) as u128);
        let sidecar_read = if !corrected && position > 0 { compact_bytes } else { 0 };
        assert_eq!(work.sidecar_read_bytes, sidecar_read);
        assert_eq!(work.sidecar_write_bytes, if corrected { 0 } else { compact_bytes });
        assert_eq!(work.provisional_kv_bytes, if corrected { 96 } else { 0 });
        assert_eq!(work.provisional_residual_bytes, if corrected { 96 } else { 0 });
        assert_eq!(work.injection_bytes, expand as u128 * 32);
        assert_eq!(work.compression_bytes, compact_bytes);
        assert_eq!(work.score_scratch_bytes, scores * 4);
        assert_eq!(work.kv_scratch_bytes, (cached + 1) as u128 * 32);
    }
    let forward = if corrected { 20_728 + 10 * projection } else { 12_136 + 9 * projection };
    let backward = if corrected { 2 * forward - 1_680 } else { 2 * (forward - projection) - 960 };
    assert_eq!(run.forward_macs(), forward);
    assert_eq!(run.estimated_backward_macs(), backward);
    assert_eq!(run.weights, 2_128 + 16 * bottleneck);
    assert_eq!(run.middle_gradient_adds, if corrected { 8_928 } else { 3_968 });
}

fn emit(label: &str, pair: &Pair, run: &Run) {
    let training_forward = run.forward_macs();
    let backward_estimate = run.estimated_backward_macs();
    println!("{label} weights={} initialized_target_nll={:?}", run.weights, run.target_nll);
    println!("{label} training_forward_macs={training_forward}");
    println!("{label} backward_estimate={backward_estimate}");
    println!("{label} middle_gradient_adds_estimate={}", run.middle_gradient_adds);
    let (prompt, decode) = run.work.split_at(pair.prompt_len());
    for (phase, work) in [("prefill", prompt), ("decode", decode)] {
        let delayed_edges = work.iter().filter(|token| token.sidecar_read_bytes > 0).count();
        let replays = work.iter().filter(|token| token.provisional_blocks > 0).count();
        println!("{label} {phase} delay_edges={delayed_edges} replays={replays} work={work:?}");
    }
    println!("{label} timing=unmeasured peak_memory=unmeasured");
}

fn emit_pair(label: &str, reference: &Run, feedback: &Run) {
    let nll_deltas: Vec<_> = feedback
        .target_nll
        .iter()
        .zip(&reference.target_nll)
        .map(|(feedback, reference)| feedback - reference)
        .collect();
    let weights_delta = feedback.weights.abs_diff(reference.weights);
    let forward_delta = feedback.forward_macs().abs_diff(reference.forward_macs());
    let backward_delta =
        feedback.estimated_backward_macs().abs_diff(reference.estimated_backward_macs());
    println!("{label} weight_delta={weights_delta} forward_mac_delta={forward_delta}");
    println!("{label} backward_mac_delta={backward_delta}");
    println!("{label} initialized_nll_delta_by_target={nll_deltas:?}");
}

#[test]
fn matched_weight_driver() {
    let pair = Pair::load();
    let ordinary = baseline::run(&pair, pair.weight_control.config(&pair, MiddleWeights::Untied));
    assert_eq!(ordinary.weights, 2_224);
    assert_eq!(ordinary.forward_macs(), 12_616);
    emit("weight_matched_ordinary", &pair, &ordinary);

    let shared = &pair.shared_weight_control;
    let loop_run = baseline::run(&pair, shared.config.config(&pair, MiddleWeights::Shared));
    assert_eq!(loop_run.weights, 2_208);
    assert_eq!(loop_run.forward_macs(), 15_976);
    assert_eq!(loop_run.estimated_backward_macs(), 30_992);
    assert_eq!(loop_run.middle_gradient_adds, 6_192);
    assert_eq!(loop_run.work.last().unwrap().retained_kv_bytes, 384);
    assert_eq!(loop_run.work.iter().map(|work| work.cache_read_bytes).sum::<u128>(), 1_152);
    emit("weight_matched_shared_loop", &pair, &loop_run);

    for (name, arm) in [("delayed", Arm::Delayed), ("correction", Arm::Correction)] {
        for (control, bottleneck, reference) in [
            ("ordinary", pair.bottleneck, &ordinary),
            ("shared_loop", shared.bottleneck, &loop_run),
        ] {
            let feedback = exercise_feedback(&pair, arm, bottleneck);
            check_active_work(&feedback, arm, bottleneck);
            assert_eq!(feedback.weights, reference.weights);
            assert_ne!(feedback.forward_macs(), reference.forward_macs());
            let label = format!("{name}_weight_contrast_{control}");
            emit(&label, &pair, &feedback);
            emit_pair(&label, reference, &feedback);
        }
    }
}

fn check_work_budget(feedback: &Run, control: &Run, comparison: &WorkControl) {
    assert_ne!(feedback.weights, control.weights);
    let forward_delta = feedback.forward_macs().abs_diff(control.forward_macs());
    let backward_delta =
        feedback.estimated_backward_macs().abs_diff(control.estimated_backward_macs());
    assert!(forward_delta <= u128::from(comparison.forward_delta));
    assert!(backward_delta <= u128::from(comparison.backward_delta));
}

#[test]
fn matched_work_driver() {
    let pair = Pair::load();
    for (name, arm, comparison, forward, backward) in [
        ("delayed", Arm::Delayed, &pair.delayed_work, 32, 80),
        ("correction", Arm::Correction, &pair.correction_work, 360, 720),
    ] {
        assert_eq!(comparison.forward_delta, forward);
        assert_eq!(comparison.backward_delta, backward);
        let ordinary = baseline::run(&pair, comparison.config.config(&pair, MiddleWeights::Untied));
        let shared = baseline::run(&pair, comparison.config.config(&pair, MiddleWeights::Shared));
        assert_eq!(shared.work, ordinary.work);
        assert_ne!(shared.target_nll, ordinary.target_nll);
        let (weights, middle_adds, retained, historical) = if arm == Arm::Delayed {
            (1_344, 5_600, 480, 1_440)
        } else {
            (1_704, 12_480, 672, 2_016)
        };
        assert_eq!(shared.weights, weights);
        assert_eq!(shared.middle_gradient_adds, middle_adds);
        assert_eq!(shared.work.last().unwrap().retained_kv_bytes, retained);
        assert_eq!(shared.work.iter().map(|work| work.cache_read_bytes).sum::<u128>(), historical);
        let feedback = exercise_feedback(&pair, arm, pair.bottleneck);
        check_active_work(&feedback, arm, pair.bottleneck);
        emit(name, &pair, &feedback);
        for (control, reference) in [("ordinary", &ordinary), ("shared_loop", &shared)] {
            check_work_budget(&feedback, reference, comparison);
            let label = format!("{name}_work_matched_{control}");
            emit(&label, &pair, reference);
            emit_pair(&label, reference, &feedback);
        }
    }
}
