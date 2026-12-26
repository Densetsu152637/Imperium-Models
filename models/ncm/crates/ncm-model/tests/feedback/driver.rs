//! Checked, versioned paired drivers for initialized matrix-work and parameter budgets.

use burn::module::Module;
use burn::tensor::Device;
use ncm_model::looped::feedback::{Feedback, FeedbackMode, TokenWork};
use ncm_model::looped::{LoopConfig, SequenceLayout};
use serde::Deserialize;

use super::fixture::{config, model, values, weights};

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
    fn config(&self, backbone: &LoopConfig) -> LoopConfig {
        LoopConfig { middle_passes: self.middle_passes, ff: self.ff, ..backbone.clone() }
    }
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
    Ordinary,
    Delayed,
    Correction,
}

struct Run {
    weights: usize,
    work: Vec<TokenWork>,
    target_nll: Vec<f64>,
}

impl Run {
    fn forward_macs(&self) -> u128 {
        self.work.iter().map(TokenWork::forward_macs).sum()
    }

    // Two derivatives of each tracked matrix product, one for fixed RoPE.
    // A delayed compression after the last target has no downstream objective.
    fn estimated_backward_macs(&self, arm: Arm) -> u128 {
        let fixed_rotations = self.work.iter().map(|work| work.rotation_macs).sum::<u128>();
        let mut forward = self.forward_macs();
        if arm == Arm::Delayed {
            forward -= self.work.last().unwrap().feedback_macs / 2;
        }
        2 * forward - fixed_rotations
    }
}

fn exercise(pair: &Pair, cfg: LoopConfig, arm: Arm) -> Run {
    let device = Device::flex();
    let model = model(cfg.clone(), &device);
    assert_eq!(model.num_params(), cfg.weights().unwrap().unique);
    let feedback_weights = 2 * cfg.width * pair.bottleneck;
    let (mode, extra_weights) = match arm {
        Arm::Ordinary => (FeedbackMode::Disabled, 0),
        Arm::Delayed => (FeedbackMode::Delayed(weights(&device, false)), feedback_weights),
        Arm::Correction => (FeedbackMode::SingleCorrection(weights(&device, false)), feedback_weights),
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
    let target_nll = outputs
        .iter()
        .zip(&pair.targets)
        .map(|(output, &target)| {
            let logits = values(&output.trace.logits);
            assert!(logits.iter().all(|value| value.is_finite()));
            let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let partition = logits.iter().map(|&logit| (f64::from(logit) - max).exp()).sum::<f64>();
            max + partition.ln() - f64::from(logits[target])
        })
        .collect();
    let run = Run { weights: model.num_params() + extra_weights, work, target_nll };
    if arm == Arm::Ordinary {
        let expected = cfg
            .work(&vec![cfg.full_schedule(); pair.ids.len()], SequenceLayout::Streaming, 4)
            .unwrap();
        assert_eq!(run.forward_macs(), expected.forward_macs());
        assert_eq!(run.work.last().unwrap().retained_kv_bytes, expected.retained_kv_bytes);
    }
    run
}

fn check_active_work(run: &Run, arm: Arm) {
    let corrected = arm == Arm::Correction;
    let blocks = if corrected { 7 } else { 4 };
    let reads = |count| blocks as u128 * count * 32;
    let mut total = 0;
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
        assert_eq!(work.feedback_macs, (1 + expand as u128) * 48);
        assert_eq!(work.cache_read_bytes, reads(cached as u128));
        assert_eq!(work.cache_write_bytes, 128);
        assert_eq!(work.retained_kv_bytes, 128 * (position + 1).min(3) as u128);
        assert_eq!(work.sidecar_read_bytes, if !corrected && position > 0 { 24 } else { 0 });
        assert_eq!(work.sidecar_write_bytes, if corrected { 0 } else { 24 });
        assert_eq!(work.provisional_kv_bytes, if corrected { 96 } else { 0 });
        assert_eq!(work.provisional_residual_bytes, if corrected { 96 } else { 0 });
        assert_eq!(work.injection_bytes, expand as u128 * 32);
        assert_eq!(work.compression_bytes, 24);
        assert_eq!(work.score_scratch_bytes, scores * 4);
        assert_eq!(work.kv_scratch_bytes, (cached + 1) as u128 * 32);
        total += work.forward_macs();
    }
    assert_eq!(total, if corrected { 21_208 } else { 12_568 });
    assert_eq!(run.estimated_backward_macs(arm), if corrected { 40_736 } else { 24_080 });
    assert_eq!(run.weights, 2_224);
}

fn emit(label: &str, pair: &Pair, run: &Run, arm: Arm) {
    let training_forward = run.forward_macs();
    let backward_estimate = run.estimated_backward_macs(arm);
    println!("{label} weights={} initialized_target_nll={:?}", run.weights, run.target_nll);
    println!("{label} training_forward_macs={training_forward} backward_estimate={backward_estimate}");
    let (prompt, decode) = run.work.split_at(pair.prompt_len());
    println!("{label} prefill_work={prompt:?}");
    println!("{label} decode_work={decode:?}");
    for (phase, work) in [("prefill", prompt), ("decode", decode)] {
        let delayed_edges = work.iter().filter(|token| token.sidecar_read_bytes > 0).count();
        let replays = work.iter().filter(|token| token.provisional_blocks > 0).count();
        println!("{label} {phase} delay_edges={delayed_edges} replays={replays}");
    }
    println!("{label} timing=unmeasured peak_memory=unmeasured");
}

#[test]
fn matched_weight_driver() {
    let pair = Pair::load();
    let control = exercise(&pair, pair.weight_control.config(&pair.backbone), Arm::Ordinary);
    assert_eq!(control.weights, 2_224);
    assert_eq!(control.forward_macs(), 12_616);
    emit("weight_matched_ordinary", &pair, &control, Arm::Ordinary);
    for (name, arm) in [("delayed", Arm::Delayed), ("correction", Arm::Correction)] {
        let run = exercise(&pair, pair.backbone.clone(), arm);
        check_active_work(&run, arm);
        assert_eq!(run.weights, control.weights);
        assert_ne!(run.forward_macs(), control.forward_macs());
        emit(name, &pair, &run, arm);
    }
}

#[test]
fn matched_work_driver() {
    let pair = Pair::load();
    for (name, arm, comparison, forward, backward) in [
        ("delayed", Arm::Delayed, &pair.delayed_work, 32, 80),
        ("correction", Arm::Correction, &pair.correction_work, 360, 720),
    ] {
        let control = exercise(&pair, comparison.config.config(&pair.backbone), Arm::Ordinary);
        let run = exercise(&pair, pair.backbone.clone(), arm);
        check_active_work(&run, arm);
        assert_eq!(comparison.forward_delta, forward);
        assert_eq!(comparison.backward_delta, backward);
        assert_ne!(run.weights, control.weights);
        let forward_delta = run.forward_macs().abs_diff(control.forward_macs());
        let backward_delta = run
            .estimated_backward_macs(arm)
            .abs_diff(control.estimated_backward_macs(Arm::Ordinary));
        assert!(forward_delta <= u128::from(comparison.forward_delta));
        assert!(backward_delta <= u128::from(comparison.backward_delta));
        emit(name, &pair, &run, arm);
        emit(&format!("{name}_work_matched_ordinary"), &pair, &control, Arm::Ordinary);
    }
}
