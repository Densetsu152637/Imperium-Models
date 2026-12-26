use std::num::NonZeroUsize;

use burn::module::Module;
use burn::tensor::Device;
use ncm_model::looped::{
    BlockTrace, LoopConfig, LoopError, LoopLm, MiddleWeights, Schedule, SequenceLayout, WorkLedger,
};
use ncm_model::{TokenLm, tok_250m};
use serde::Deserialize;

use super::fixture::{IDS, config, distinguishable, initialized, inventory};
use super::oracle::{Oracle, assert_unroll};
use super::replay::{REQUEST, assert_untied_stream};

const SOURCE: &str = include_str!("../../../../../../experiments/princeps-loop/pair-v1.json");

#[derive(Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Input {
    tokens: Vec<usize>,
    targets: Vec<usize>,
    chunks: Vec<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Bounds {
    max_tokens: usize,
    unique_weight_delta: usize,
    forward_mac_delta: u64,
    backward_mac_delta: u64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Measurement {
    Unmeasured,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Record {
    Initialized { timing: Measurement, peak_memory: Measurement },
    Trained {
        #[serde(rename = "optimizer_steps")]
        _optimizer_steps: NonZeroUsize,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    version: u32,
    shared_config: LoopConfig,
    shared: Input,
    weight_matched: Input,
    work_matched: Input,
    bounds: Bounds,
    record: Record,
}

impl Pair {
    fn initialized_comparison(&self) -> Result<[LoopConfig; 3], &'static str> {
        if self.version != 1 {
            return Err("unsupported comparison version");
        }
        match self.record {
            Record::Initialized {
                timing: Measurement::Unmeasured,
                peak_memory: Measurement::Unmeasured,
            } => {}
            Record::Trained { .. } => {
                return Err("trained records cannot enter the initialized comparison");
            }
        }
        if self.shared != self.weight_matched || self.shared != self.work_matched {
            return Err("synthetic inputs differ between controls");
        }
        let n = self.shared.tokens.len();
        if n == 0 || n > self.bounds.max_tokens || self.shared.targets.len() != n {
            return Err("invalid token or target bounds");
        }
        if self.shared.chunks.contains(&0)
            || self.shared.chunks.iter().try_fold(0usize, |sum, n| sum.checked_add(*n)) != Some(n)
        {
            return Err("invalid chunk layout");
        }
        let mut ids = self.shared.tokens.iter().chain(&self.shared.targets);
        if ids.any(|&id| id >= self.shared_config.vocab)
            || self.shared.tokens[1..] != self.shared.targets[..n - 1]
        {
            return Err("invalid token or target values");
        }
        if self.shared_config.middle_weights != MiddleWeights::Shared
            || self.shared_config.middle_passes <= 1
        {
            return Err("comparison requires multiple applications of shared weights");
        }
        let shared = self.shared_config.clone();
        let weight = LoopConfig {
            middle_weights: MiddleWeights::Untied,
            middle_passes: 1,
            ..shared.clone()
        };
        let work = LoopConfig { middle_weights: MiddleWeights::Untied, ..shared.clone() };
        Ok([shared, weight, work])
    }
}

#[test]
fn versioned_pair_runs_distinct_weight_and_work_controls() {
    let pair: Pair = serde_json::from_str(SOURCE).unwrap();
    let [shared, weight, work] = pair.initialized_comparison().unwrap();
    assert_eq!(pair.shared.tokens, IDS);
    assert_eq!(pair.shared.chunks, [2, 2, 1]);
    assert_eq!(shared, config(3, Some(3), MiddleWeights::Shared));
    assert_eq!(pair.bounds.max_tokens, 5);
    assert_eq!(pair.bounds.unique_weight_delta, 0);
    assert_eq!(pair.bounds.forward_mac_delta, 0);
    assert_eq!(pair.bounds.backward_mac_delta, 0);
    let ledgers = [&shared, &weight, &work].map(|cfg| exercise(cfg, &pair.shared));
    let [shared_weights, weight_weights, work_weights] =
        [&shared, &weight, &work].map(|cfg| cfg.weights().unwrap().unique);
    assert_eq!([shared_weights, weight_weights, work_weights], [1_632, 1_632, 2_624]);
    assert!(shared_weights.abs_diff(weight_weights) <= pair.bounds.unique_weight_delta);
    assert!(shared_weights.abs_diff(work_weights) > pair.bounds.unique_weight_delta);

    let [shared_ledger, weights_ledger, work_ledger] = ledgers;
    assert_eq!(shared_ledger.0.backward_shared_parameter_adds, Some(992));
    assert_eq!(work_ledger.0.backward_shared_parameter_adds, Some(0));
    assert_eq!(
        shared_ledger.0,
        WorkLedger { backward_shared_parameter_adds: Some(992), ..work_ledger.0 }
    );
    assert_eq!(shared_ledger.1, work_ledger.1);
    assert_eq!(shared_ledger.0.tokens, weights_ledger.0.tokens);
    assert_eq!((shared_ledger.0.block_tokens, weights_ledger.0.block_tokens), (25, 15));
    let forward_bound = u128::from(pair.bounds.forward_mac_delta);
    let shared_forward = shared_ledger.0.forward_macs();
    assert!(shared_forward.abs_diff(work_ledger.0.forward_macs()) <= forward_bound);
    assert!(shared_forward.abs_diff(weights_ledger.0.forward_macs()) > forward_bound);
    let backward = |ledger: WorkLedger| ledger.backward_macs.unwrap();
    let backward_bound = u128::from(pair.bounds.backward_mac_delta);
    assert!(backward(shared_ledger.0).abs_diff(backward(work_ledger.0)) <= backward_bound);
    assert!(backward(shared_ledger.0).abs_diff(backward(weights_ledger.0)) > backward_bound);
    assert_eq!(shared_ledger.0.legal_pairs, 120);
    assert_eq!(shared_ledger.0.score_slots, 250);
    assert_eq!(shared_ledger.1.legal_pairs, 120);
    assert_eq!(shared_ledger.1.score_slots, 140);
    assert_eq!(shared_ledger.1.retained_kv_bytes, 480);
    assert_eq!(shared_ledger.1.score_scratch_bytes, 32);
    assert_eq!(shared_ledger.1.kv_scratch_bytes, 128);
    assert_eq!(shared_ledger.0.projection_macs, 12_000);
    assert_eq!(shared_ledger.0.rotation_macs, 1_200);
    assert_eq!(shared_ledger.1.rotation_macs, 1_200);
    assert_eq!(weights_ledger.0.rotation_macs, 720);
    assert_eq!(weights_ledger.1.rotation_macs, 720);
    assert_eq!(shared_ledger.0.attention_macs, 2_000);
    assert_eq!(shared_ledger.0.readout_macs, 680);
    assert_eq!(shared_forward, 15_880);
    assert_eq!(weights_ledger.0.forward_macs(), 9_800);
    assert_eq!(shared_ledger.1.forward_macs(), 15_000);
    assert_eq!(weights_ledger.1.forward_macs(), 9_272);
    assert_eq!(shared_ledger.0.backward_macs, Some(30_560));
    assert_eq!(weights_ledger.0.backward_macs, Some(18_880));
}

fn exercise(cfg: &LoopConfig, input: &Input) -> (WorkLedger, WorkLedger) {
    let device = Device::flex();
    let model = initialized(LoopLm::new(cfg.clone(), &device).unwrap(), &device, false);
    assert_eq!(model.num_params(), cfg.weights().unwrap().unique);
    if cfg.middle_weights == MiddleWeights::Untied && cfg.middle_passes > 1 {
        let weights = inventory(&model, None);
        assert_ne!(weights["middle.0.attn.qkv.weight"], weights["middle.1.attn.qkv.weight"]);
    }
    let sequence = model.forward(&input.tokens).unwrap();
    assert_eq!(sequence.logits.dims(), [1, input.targets.len(), cfg.vocab]);
    let schedule = cfg.full_schedule();
    let mut state = model.new_state(REQUEST, input.tokens.len()).unwrap();
    let mut traces = Vec::new();
    let mut start = 0;
    for &chunk in &input.chunks {
        let end = start + chunk;
        traces.extend(model.prefill(&mut state, &input.tokens[start..end], schedule).unwrap());
        start = end;
    }
    if cfg.middle_weights == MiddleWeights::Untied && cfg.middle_passes > 1 {
        let oracle = initialized(Oracle::new(cfg, &device), &device, false);
        let reuse = initialized(Oracle::new(cfg, &device), &device, true);
        let explicit = oracle.full(&input.tokens, cfg, &device);
        let repeated = reuse.full(&input.tokens, cfg, &device);
        assert_unroll(&sequence, &explicit);
        assert!(
            distinguishable(&repeated.logits, &explicit.logits),
            "untied sequence fixture must detect reuse of the first middle block"
        );
        assert_untied_stream(&oracle, &reuse, &input.tokens, &traces, cfg, &device);
    }
    let schedules: Vec<_> = traces.iter().map(|trace| trace.schedule).collect();
    let streaming = cfg.work(&schedules, SequenceLayout::Streaming, 4).unwrap();
    let uncached = cfg.work(&schedules, SequenceLayout::Uncached, 4).unwrap();
    let blocks: Vec<_> = traces.iter().flat_map(|trace| &trace.blocks).collect();
    assert_eq!(blocks.len() as u128, streaming.block_tokens);
    let slots = |block: &&BlockTrace| block.score_shape.iter().product::<usize>();
    let observed_slots: usize = blocks.iter().map(slots).sum();
    assert_eq!(observed_slots as u128, streaming.score_slots);
    let visible_keys: usize =
        blocks.iter().map(|block| block.visible.iter().filter(|&&key| key).count()).sum();
    let observed_pairs = cfg.heads * visible_keys;
    assert_eq!(observed_pairs as u128, streaming.legal_pairs);
    assert_eq!(state.position(), input.tokens.len());
    (uncached, streaming)
}

#[test]
fn pair_rejects_missing_bounds_mismatched_inputs_and_trained_records() {
    let source: serde_json::Value = serde_json::from_str(SOURCE).unwrap();
    for name in ["max_tokens", "unique_weight_delta", "forward_mac_delta", "backward_mac_delta"] {
        let mut bad = source.clone();
        bad["bounds"].as_object_mut().unwrap().remove(name);
        assert!(serde_json::from_value::<Pair>(bad).is_err(), "missing {name}");
    }
    let mut mismatched = source.clone();
    mismatched["work_matched"]["tokens"][2] = 1.into();
    let mismatched: Pair = serde_json::from_value(mismatched).unwrap();
    assert!(mismatched.initialized_comparison().is_err());
    let mut changed_chunks = source.clone();
    changed_chunks["weight_matched"]["chunks"] = serde_json::json!([1, 1, 3]);
    let changed_chunks: Pair = serde_json::from_value(changed_chunks).unwrap();
    assert!(changed_chunks.initialized_comparison().is_err());
    let mut mislabeled = source.clone();
    mislabeled["record"]["kind"] = "trained".into();
    assert!(serde_json::from_value::<Pair>(mislabeled).is_err());
    let mut trained = source;
    trained["record"] = serde_json::json!({"kind": "trained", "optimizer_steps": 1});
    let trained: Pair = serde_json::from_value(trained).unwrap();
    assert!(trained.initialized_comparison().is_err());
}

#[test]
fn anchor_and_schedule_accounting_are_exact() {
    let tok = tok_250m();
    let anchor = LoopConfig {
        vocab: tok.vocab_size,
        width: tok.d_model,
        heads: tok.n_heads,
        kv_heads: tok.n_kv_heads,
        head_dim: tok.head_dim,
        ff: tok.ff_dim,
        middle_passes: tok.n_layers - 2,
        middle_weights: MiddleWeights::Untied,
        window: None,
        rope_base: tok.rope_base_full,
        rope_scale: tok.rope_scale_full,
        norm_eps: tok.norm_eps,
    };
    let weights = anchor.weights().unwrap();
    assert_eq!(weights.embedding, 32_768_000);
    assert_eq!(weights.stored_blocks, 20);
    assert_eq!(weights.unique, 250_389_504);
    assert_eq!(weights.unique, TokenLm::new(&tok, &Device::flex()).parts().total());
    let schedule = anchor.full_schedule();
    let work = anchor.work(&[schedule; 5], SequenceLayout::Uncached, 4).unwrap();
    assert_eq!(work.block_tokens, 100);
    assert_eq!(work.block_weight_applications, 1_088_102_400);
    assert_eq!((work.legal_pairs, work.score_slots), (4_800, 8_000));
    assert_eq!(work.projection_macs, 1_087_897_600);
    assert_eq!(work.rotation_macs, 8_192_000);
    assert_eq!(work.attention_macs, 1_024_000);
    assert_eq!(work.readout_macs, 163_840_000);
    assert_eq!(work.forward_macs(), 1_260_953_600);
    assert_eq!(work.backward_macs, Some(2_513_715_200));
    let streamed = anchor.work(&[schedule; 5], SequenceLayout::Streaming, 4).unwrap();
    assert_eq!(streamed.rotation_macs, work.rotation_macs);
    assert_eq!(streamed.forward_macs(), 1_260_544_000);
}

#[test]
fn illustrative_shared_anchor_and_untied_controls_need_no_model_allocation() {
    let shared = LoopConfig {
        vocab: 32_000,
        width: 2_304,
        heads: 36,
        kv_heads: 9,
        head_dim: 64,
        ff: 6_592,
        middle_passes: 3,
        middle_weights: MiddleWeights::Shared,
        window: None,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-6,
    };
    let weight = LoopConfig {
        middle_weights: MiddleWeights::Untied,
        middle_passes: 1,
        ..shared.clone()
    };
    let work = LoopConfig { middle_weights: MiddleWeights::Untied, ..shared.clone() };
    let [share_count, weights_count, work_count] =
        [&shared, &weight, &work].map(|cfg| cfg.weights().unwrap());
    assert_eq!(share_count.block, 58_839_552);
    assert_eq!(share_count.embedding, 73_728_000);
    assert_eq!(share_count.unique, 250_248_960);
    assert_eq!(weights_count, share_count);
    assert_eq!(work_count.unique, 367_928_064);
    let [share_work, weights_work, work_work] = [&shared, &weight, &work].map(|cfg| {
        cfg.work(&[cfg.full_schedule(); 5], SequenceLayout::Uncached, 4).unwrap()
    });
    assert_eq!(share_work.backward_shared_parameter_adds, Some(117_679_104));
    assert_eq!(work_work.backward_shared_parameter_adds, Some(0));
    assert_eq!(
        share_work,
        WorkLedger { backward_shared_parameter_adds: Some(117_679_104), ..work_work }
    );
    assert_eq!([share_work.block_tokens, weights_work.block_tokens], [25, 15]);
    assert_eq!([share_work.legal_pairs, weights_work.legal_pairs], [2_700, 1_620]);
    assert_eq!([share_work.score_slots, weights_work.score_slots], [4_500, 2_700]);
    let forward = [share_work, weights_work].map(|arm| arm.forward_macs());
    assert_eq!(forward, [1_844_697_600, 1_254_274_560]);
    assert_eq!([share_work.rotation_macs, weights_work.rotation_macs], [4_608_000, 2_764_800]);
    assert_eq!(share_work.backward_macs, Some(3_684_787_200));
    assert_eq!(weights_work.backward_macs, Some(2_505_784_320));
    let [shared_stream, weight_stream, work_stream] = [&shared, &weight, &work]
        .map(|cfg| cfg.work(&[cfg.full_schedule(); 5], SequenceLayout::Streaming, 4).unwrap());
    assert_eq!(shared_stream, work_stream);
    assert_eq!(shared_stream.rotation_macs, share_work.rotation_macs);
    assert_eq!(weight_stream.rotation_macs, weights_work.rotation_macs);
    assert_eq!(shared_stream.forward_macs(), 1_844_467_200);
    assert_eq!(weight_stream.forward_macs(), 1_254_136_320);
    assert_eq!(shared_stream.retained_kv_bytes, 115_200);
    assert_eq!(weight_stream.retained_kv_bytes, 69_120);
}

#[test]
fn invalid_schedules_and_capacity_leave_state_unchanged() {
    let cfg = config(3, Some(3), MiddleWeights::Shared);
    let shallow = Schedule { readout: 1, executed: 1 };
    let extended = Schedule { readout: 1, executed: 3 };
    let shallow_ledger = cfg.work(&[shallow; 5], SequenceLayout::Streaming, 4).unwrap();
    let extended_ledger = cfg.work(&[extended; 5], SequenceLayout::Streaming, 4).unwrap();
    assert_eq!(shallow_ledger.inactive_middle, 10);
    assert_eq!(extended_ledger.inactive_middle, 0);
    assert_eq!(extended_ledger.block_tokens - shallow_ledger.block_tokens, 10);
    assert_eq!(extended_ledger.retained_kv_bytes - shallow_ledger.retained_kv_bytes, 192);

    let model = LoopLm::new(cfg, &Device::flex()).unwrap();
    let mut state = model.new_state(0, 2).unwrap();
    for schedule in [
        Schedule { readout: 0, executed: 1 },
        Schedule { readout: 1, executed: 0 },
        Schedule { readout: 3, executed: 1 },
        Schedule { readout: 1, executed: 4 },
    ] {
        assert!(matches!(model.step(&mut state, IDS[0], schedule), Err(LoopError::Schedule(_))));
        assert_eq!(state.position(), 0);
    }
    assert!(matches!(
        model.prefill(&mut state, &[2, 17], shallow),
        Err(LoopError::Token(17))
    ));
    assert_eq!(state.position(), 0);
    assert!(matches!(model.prefill(&mut state, &IDS, shallow), Err(LoopError::Bounds)));
    assert_eq!(state.position(), 0);
    let cfg = config(3, Some(3), MiddleWeights::Untied);
    let untied = LoopLm::new(cfg, &Device::flex()).unwrap();
    let mut state = untied.new_state(0, 2).unwrap();
    assert!(matches!(untied.step(&mut state, IDS[0], shallow), Err(LoopError::Schedule(_))));
}
