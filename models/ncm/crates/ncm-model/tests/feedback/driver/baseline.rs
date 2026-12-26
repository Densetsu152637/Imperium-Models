use burn::module::Module;
use burn::tensor::Device;
use ncm_model::looped::feedback::TokenWork;
use ncm_model::looped::{LoopConfig, MiddleWeights, SequenceLayout, TokenTrace, WorkLedger};

use super::{Pair, Run, estimated_middle_gradient_adds, model, score_targets};

const ITEM_BYTES: usize = 4;

pub(super) fn run(pair: &Pair, cfg: LoopConfig) -> Run {
    let device = Device::flex();
    let model = model(cfg.clone(), &device);
    let weights = cfg.weights().unwrap();
    assert_eq!(model.num_params(), weights.unique);
    if cfg.middle_weights == MiddleWeights::Shared {
        assert_eq!(weights.stored_blocks, 3);
        assert!(cfg.middle_passes > 1);
    }
    let mut state = model.new_state(9, pair.ids.len()).unwrap();
    let schedule = cfg.full_schedule();
    let mut traces = Vec::new();
    let mut offset = 0;
    for &chunk in &pair.prompt_chunks {
        let end = offset + chunk;
        traces.extend(model.prefill(&mut state, &pair.ids[offset..end], schedule).unwrap());
        offset = end;
    }
    for &id in &pair.ids[offset..] {
        traces.push(model.step(&mut state, id, schedule).unwrap());
    }
    assert_eq!(state.position(), pair.ids.len());
    assert_eq!(offset, pair.prompt_len());
    let work = account(&cfg, &traces);
    let retained_rows: usize = state.tokens().iter().map(|token| token.middle.len() + 2).sum();
    let retained_kv = retained_rows as u128 * kv_row_bytes(&cfg);
    assert_eq!(work.last().unwrap().retained_kv_bytes, retained_kv);
    let target_nll = score_targets(traces.iter().map(|token| &token.logits), &pair.targets);
    let sequence = model.forward(&pair.ids).unwrap();
    let sequence_logits: Vec<_> =
        (0..pair.ids.len()).map(|t| sequence.logits.clone().narrow(1, t, 1)).collect();
    let sequence_nll = score_targets(sequence_logits.iter(), &pair.targets);
    for (cached, uncached) in target_nll.iter().zip(sequence_nll) {
        assert!((cached - uncached).abs() <= 2e-4 + 1e-3 * uncached.abs());
    }
    let middle_gradient_adds = estimated_middle_gradient_adds(&cfg, &work);
    Run { weights: model.num_params(), work, target_nll, middle_gradient_adds }
}

fn kv_row_bytes(cfg: &LoopConfig) -> u128 {
    2 * cfg.kv_heads as u128 * cfg.head_dim as u128 * ITEM_BYTES as u128
}

fn account(cfg: &LoopConfig, traces: &[TokenTrace]) -> Vec<TokenWork> {
    let schedules: Vec<_> = traces.iter().map(|token| token.schedule).collect();
    let row_bytes = kv_row_bytes(cfg);
    let mut previous = WorkLedger::default();
    traces
        .iter()
        .enumerate()
        .map(|(t, token)| {
            let cumulative = cfg
                .work(&schedules[..=t], SequenceLayout::Streaming, ITEM_BYTES)
                .unwrap();
            let slots = |block: &ncm_model::looped::BlockTrace| {
                block.score_shape.into_iter().map(|size| size as u128).product::<u128>()
            };
            let blocks = &token.blocks;
            let score_slots: u128 = blocks.iter().map(slots).sum();
            let visible: usize =
                blocks.iter().map(|block| block.visible.iter().filter(|&&key| key).count()).sum();
            let historical: usize = blocks.iter().map(|block| block.sources.len() - 1).sum();
            let max_keys = blocks.iter().map(|block| block.sources.len()).max().unwrap();
            let legal_pairs = visible as u128 * cfg.heads as u128;
            assert_eq!(blocks.len() as u128, cumulative.block_tokens - previous.block_tokens);
            assert_eq!(score_slots, cumulative.score_slots - previous.score_slots);
            assert_eq!(legal_pairs, cumulative.legal_pairs - previous.legal_pairs);
            let work = TokenWork {
                scalar_bytes: ITEM_BYTES as u128,
                block_tokens: blocks.len(),
                readouts: 1,
                legal_pairs,
                score_slots,
                projection_macs: cumulative.projection_macs - previous.projection_macs,
                rotation_macs: cumulative.rotation_macs - previous.rotation_macs,
                attention_macs: cumulative.attention_macs - previous.attention_macs,
                readout_macs: cumulative.readout_macs - previous.readout_macs,
                cache_read_bytes: historical as u128 * row_bytes,
                cache_write_bytes: blocks.len() as u128 * row_bytes,
                retained_kv_bytes: cumulative.retained_kv_bytes,
                score_scratch_bytes: blocks.iter().map(slots).max().unwrap() * ITEM_BYTES as u128,
                kv_scratch_bytes: max_keys as u128 * row_bytes,
                ..TokenWork::default()
            };
            assert_eq!(work.forward_macs(), cumulative.forward_macs() - previous.forward_macs());
            assert_eq!(work.score_scratch_bytes, cumulative.score_scratch_bytes);
            assert_eq!(work.kv_scratch_bytes, cumulative.kv_scratch_bytes);
            previous = cumulative;
            work
        })
        .collect()
}
