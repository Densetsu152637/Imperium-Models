use burn::tensor::{Device, Tensor};
use cursus_model::layers::Rope;
use cursus_model::looped::{
    CachedToken, Depth, DepthFork, KvRow, LoopConfig, LoopError, LoopLm, LoopState, MiddleWeights,
    RowTag, Schedule, TokenTrace,
};

use super::fixture::{IDS, config, distinguishable, initialized, tensor_close, values};
use super::oracle::{Kv, Oracle};

pub(super) const REQUEST: u64 = 7;
const NEXT: usize = 16;
const LIMIT: usize = 12;
const SHALLOW: Schedule = Schedule { readout: 1, executed: 1 };
const DEEP: Schedule = Schedule { readout: 3, executed: 3 };
const DEEP_SHALLOW: Schedule = Schedule { readout: 1, executed: 3 };

struct RefToken {
    rows: Vec<Kv>,
    schedule: Schedule,
    activations: Vec<Tensor<3>>,
    logits: Tensor<3>,
}

/// Independent replay keeps all history and supplies only legal K/V to existing Attention.
fn explicit(
    oracle: &Oracle,
    cfg: &LoopConfig,
    ids: &[usize],
    schedules: &[Schedule],
    device: &Device,
) -> Vec<RefToken> {
    let mut history = Vec::<RefToken>::new();
    for (position, (&token, &schedule)) in ids.iter().zip(schedules).enumerate() {
        let start = (position + 1).saturating_sub(cfg.window.unwrap_or(ids.len()));
        let prefix = &history[start..];
        let rope = Rope::new(position, 1, cfg.head_dim, cfg.rope_base, cfg.rope_scale, device);
        let past_lead: Vec<_> = prefix.iter().map(|token| &token.rows[0]).collect();
        let (lead, row) = oracle.lead.token(oracle.embed(&[token], device), &rope, &past_lead, cfg);
        let mut rows = vec![row];
        let mut activations = vec![lead];
        for (index, block) in oracle.middle.iter().take(schedule.executed).enumerate() {
            let pass = index + 1;
            let past: Vec<_> = prefix
                .iter()
                .map(|token| {
                    &token.rows[if token.schedule.executed < pass {
                        token.schedule.executed
                    } else {
                        pass
                    }]
                })
                .collect();
            let (output, row) = block.token(activations[index].clone(), &rope, &past, cfg);
            rows.push(row);
            activations.push(output);
        }
        let past_tail: Vec<_> = prefix.iter().map(|token| token.rows.last().unwrap()).collect();
        let (tail, row) =
            oracle.tail.token(activations[schedule.readout].clone(), &rope, &past_tail, cfg);
        rows.push(row);
        let (_, logits) = oracle.readout(tail.clone());
        activations.push(tail);
        history.push(RefToken { rows, schedule, activations, logits });
    }
    history
}

fn row_matches(row: &KvRow, expected: &Kv, position: usize, depth: Depth) {
    assert_eq!(row.tag, RowTag { request: REQUEST, position, depth });
    tensor_close(&row.key, &expected.0);
    tensor_close(&row.value, &expected.1);
}

fn trace_matches(trace: &TokenTrace, history: &[RefToken], position: usize, cfg: &LoopConfig) {
    let expected = &history[position];
    let start = position.saturating_sub(cfg.window.unwrap_or(history.len()));
    let visible_from = (position + 1).saturating_sub(cfg.window.unwrap_or(history.len()));
    assert_eq!(trace.schedule, expected.schedule);
    assert_eq!(trace.blocks.len(), expected.rows.len());
    tensor_close(&trace.logits, &expected.logits);
    for (index, block) in trace.blocks.iter().enumerate() {
        let tail = index == expected.rows.len() - 1;
        tensor_close(&block.activation, &expected.activations[index]);
        assert_eq!(block.sources.len(), position + 1 - start);
        assert_eq!(block.visible.len(), block.sources.len());
        assert_eq!(
            block.score_shape,
            [1, cfg.kv_heads, cfg.heads / cfg.kv_heads, position + 1 - start]
        );
        for (offset, source) in block.sources.iter().enumerate() {
            let past = start + offset;
            let token = &history[past];
            let (row_index, depth) = if index == 0 {
                (0, Depth::Lead)
            } else if tail {
                (token.rows.len() - 1, Depth::Tail { readout: token.schedule.readout })
            } else {
                let supplied = index.min(token.schedule.executed);
                (supplied, Depth::Middle(supplied))
            };
            row_matches(source, &token.rows[row_index], past, depth);
            assert_eq!(block.visible[offset], past >= visible_from);
        }
        compare_row(&block.row, block.sources.last().unwrap());
    }
}

pub fn assert_untied_stream(
    oracle: &Oracle,
    reused_first: &Oracle,
    ids: &[usize],
    traces: &[TokenTrace],
    cfg: &LoopConfig,
    device: &Device,
) {
    let schedules = vec![cfg.full_schedule(); ids.len()];
    let expected = explicit(oracle, cfg, ids, &schedules, device);
    let reused = explicit(reused_first, cfg, ids, &schedules, device);
    assert_eq!(traces.len(), expected.len());
    for (position, trace) in traces.iter().enumerate() {
        trace_matches(trace, &expected, position, cfg);
    }
    assert!(
        reused.iter().zip(&expected).any(|(a, b)| distinguishable(&a.logits, &b.logits)),
        "untied streaming fixture must detect reuse of the first middle block"
    );
}

fn compare_row(left: &KvRow, right: &KvRow) {
    assert_eq!(left.tag, right.tag);
    tensor_close(&left.key, &right.key);
    tensor_close(&left.value, &right.value);
}

fn compare_token(left: &CachedToken, right: &CachedToken) {
    assert_eq!(left.schedule, right.schedule);
    compare_row(&left.lead, &right.lead);
    compare_row(&left.tail, &right.tail);
    assert_eq!(left.middle.len(), right.middle.len());
    for (l, r) in left.middle.iter().zip(&right.middle) {
        compare_row(l, r);
    }
}

fn compare_state(left: &LoopState, right: &LoopState) {
    assert_eq!(left.position(), right.position());
    assert_eq!(left.request(), right.request());
    assert_eq!(left.tokens().len(), right.tokens().len());
    for (l, r) in left.tokens().iter().zip(right.tokens()) {
        compare_token(l, r);
    }
}

fn compare_trace(got: &TokenTrace, expected: &TokenTrace) {
    assert_eq!(got.schedule, expected.schedule);
    assert_eq!(got.blocks.len(), expected.blocks.len());
    tensor_close(&got.logits, &expected.logits);
    tensor_close(&got.hidden, &expected.hidden);
    for (actual, wanted) in got.blocks.iter().zip(&expected.blocks) {
        compare_row(&actual.row, &wanted.row);
        tensor_close(&actual.activation, &wanted.activation);
        assert_eq!(actual.visible, wanted.visible);
        assert_eq!(actual.sources.len(), wanted.sources.len());
        for (a, w) in actual.sources.iter().zip(&wanted.sources) {
            compare_row(a, w);
        }
    }
}

#[test]
fn causal_prefix_sequence_step_and_chunked_prefill_agree() {
    let device = Device::flex();
    for window in [None, Some(3)] {
        let cfg = config(3, window, MiddleWeights::Shared);
        let model = initialized(LoopLm::new(cfg.clone(), &device).unwrap(), &device, false);
        let input = IDS;
        let perturbed = [2, 11, 5, 13, 16];
        let full = model.forward(&input).unwrap();
        let other = model.forward(&perturbed).unwrap();
        tensor_close(&full.logits.clone().narrow(1, 0, 4), &other.logits.narrow(1, 0, 4));
        let mut stepped = model.new_state(REQUEST, LIMIT).unwrap();
        let mut chunked = stepped.fork();
        let mut different = stepped.fork();
        let steps: Vec<_> =
            input.iter().map(|&token| model.step(&mut stepped, token, DEEP).unwrap()).collect();
        let chunks: Vec<_> = input
            .chunks(2)
            .flat_map(|chunk| model.prefill(&mut chunked, chunk, DEEP).unwrap())
            .collect();
        let perturbed_traces = model.prefill(&mut different, &perturbed, DEEP).unwrap();
        for (position, (trace, chunk)) in steps.iter().zip(&chunks).enumerate() {
            compare_trace(trace, chunk);
            if position < 4 {
                compare_trace(trace, &perturbed_traces[position]);
            }
            tensor_close(&trace.logits, &full.logits.clone().narrow(1, position, 1));
            for (depth, block) in trace.blocks.iter().enumerate() {
                let (key, value) = &full.rows[depth];
                tensor_close(&block.row.key, &key.clone().narrow(2, position, 1));
                tensor_close(&block.row.value, &value.clone().narrow(2, position, 1));
                tensor_close(
                    &block.activation,
                    &full.activations[depth].clone().narrow(1, position, 1),
                );
            }
        }
        compare_state(&stepped, &chunked);
        assert_eq!(stepped.tokens().len(), window.unwrap_or(input.len()));
    }
}

fn branch(model: &LoopLm, root: &DepthFork, schedule: Schedule) -> (LoopState, TokenTrace) {
    let staged = model.advance(root, schedule.executed).unwrap();
    model.finish(staged, schedule.readout).unwrap()
}

fn suffix(
    model: &LoopLm,
    state: &mut LoopState,
    cfg: &LoopConfig,
    oracle: &Oracle,
    prior: Schedule,
    device: &Device,
) -> (TokenTrace, TokenTrace) {
    let replay = explicit(oracle, cfg, &IDS, &[SHALLOW, SHALLOW, prior, SHALLOW, DEEP], device);
    let shallow = model.step(state, IDS[3], SHALLOW).unwrap();
    trace_matches(&shallow, &replay, 3, cfg);
    let deep = model.step(state, IDS[4], DEEP).unwrap();
    trace_matches(&deep, &replay, 4, cfg);
    (shallow, deep)
}

fn assert_bad_restores(
    model: &LoopLm,
    branch: &mut LoopState,
    cfg: &LoopConfig,
    oracle: &Oracle,
    device: &Device,
) {
    let position = branch.position();
    let original = branch.fork();
    let snapshot = branch.snapshot();
    let mut foreign = model.new_state(REQUEST, LIMIT).unwrap();
    model.prefill(&mut foreign, &IDS[..position], DEEP).unwrap();
    let foreign_before = foreign.fork();
    assert_eq!(foreign.position(), branch.position());
    assert!(matches!(branch.restore(&foreign.snapshot()), Err(LoopError::ForeignState)));
    compare_state(&foreign, &foreign_before);
    assert!(matches!(
        branch.restore(&snapshot.clone().position_only()),
        Err(LoopError::PositionOnly)
    ));
    assert!(matches!(
        foreign.restore(&snapshot.clone().position_only()),
        Err(LoopError::ForeignState)
    ));

    let mut wrong_depth = snapshot;
    let first = wrong_depth.tokens().unwrap()[0].lead.tag.position;
    *wrong_depth.middle_depth_tag_mut(first, 1).unwrap() = Depth::Middle(2);
    assert!(matches!(branch.restore(&wrong_depth), Err(LoopError::CacheRows(at)) if at == first));
    compare_state(branch, &original);
    compare_state(&foreign, &foreign_before);

    let input = [IDS[0], IDS[1], IDS[2], IDS[3], IDS[4], NEXT];
    let mixed = [SHALLOW, SHALLOW, DEEP_SHALLOW, SHALLOW, DEEP, DEEP];
    for (mut target, schedules) in [(branch.fork(), mixed), (foreign, [DEEP; 6])] {
        let reference = explicit(oracle, cfg, &input, &schedules, device);
        let trace = model.step(&mut target, NEXT, DEEP).unwrap();
        trace_matches(&trace, &reference, position, cfg);
    }
}

#[test]
fn intermediate_forks_and_complete_restores_match_explicit_growing_and_wrapped_replay() {
    let device = Device::flex();
    for window in [None, Some(3)] {
        let cfg = config(3, window, MiddleWeights::Shared);
        let model = initialized(LoopLm::new(cfg.clone(), &device).unwrap(), &device, false);
        let oracle = initialized(Oracle::new(&cfg, &device), &device, true);
        let mut prefix = model.new_state(REQUEST, LIMIT).unwrap();
        model.prefill(&mut prefix, &IDS[..2], SHALLOW).unwrap();
        let prefix_before = prefix.fork();

        let staged = model.stage(&prefix, IDS[2], 1).unwrap();
        assert_eq!((staged.position(), staged.depth(), staged.traces().count()), (2, 1, 2));
        let deep = branch(&model, &staged, DEEP);
        let (mut shallow, early) = branch(&model, &staged, SHALLOW);
        let (mut extended, late) = branch(&model, &staged, DEEP_SHALLOW);
        let sibling = deep.0.fork();
        let branches = [
            (DEEP_SHALLOW, &extended, &late),
            (SHALLOW, &shallow, &early),
            (DEEP, &deep.0, &deep.1),
        ];
        for (schedule, state, trace) in branches {
            let replay = explicit(&oracle, &cfg, &IDS[..3], &[SHALLOW, SHALLOW, schedule], &device);
            trace_matches(trace, &replay, 2, &cfg);
            let (reverse, reverse_trace) = branch(&model, &staged, schedule);
            compare_state(state, &reverse);
            compare_trace(trace, &reverse_trace);
        }
        compare_state(&prefix, &prefix_before);
        assert_eq!((staged.depth(), staged.traces().count()), (1, 2));
        compare_row(&early.blocks[1].row, &late.blocks[1].row);
        tensor_close(&early.logits, &late.logits);

        let saved = extended.snapshot();
        let (shallow_first, shallow_next) =
            suffix(&model, &mut shallow, &cfg, &oracle, SHALLOW, &device);
        let (extended_first, extended_next) =
            suffix(&model, &mut extended, &cfg, &oracle, DEEP_SHALLOW, &device);
        compare_trace(&shallow_first, &extended_first);
        compare_deep_sources(window, &shallow_next, &extended_next);
        assert_bad_restores(&model, &mut extended, &cfg, &oracle, &device);
        let untouched_extended = extended.fork();

        let mut restored = deep.0.fork();
        restored.restore(&saved).unwrap();
        let (_, replay) = suffix(&model, &mut restored, &cfg, &oracle, DEEP_SHALLOW, &device);
        compare_trace(&extended_next, &replay);
        compare_state(&extended, &restored);

        extended.restore(&saved).unwrap();
        assert_eq!(extended.position(), 3);
        let (_, replay) = suffix(&model, &mut extended, &cfg, &oracle, DEEP_SHALLOW, &device);
        compare_trace(&extended_next, &replay);
        compare_state(&extended, &untouched_extended);
        compare_state(&deep.0, &sibling);
        compare_state(&prefix, &prefix_before);

        extended.reset(REQUEST + 1);
        let mut fresh = model.new_state(REQUEST + 1, LIMIT).unwrap();
        assert!(matches!(extended.restore(&saved), Err(LoopError::ForeignState)));
        let old = model.prefill(&mut extended, &IDS, DEEP).unwrap();
        let new = model.prefill(&mut fresh, &IDS, DEEP).unwrap();
        for (old, new) in old.iter().zip(&new) {
            compare_trace(old, new);
        }
    }
}

fn compare_deep_sources(window: Option<usize>, shallow: &TokenTrace, extended: &TokenTrace) {
    let shallow = &shallow.blocks[3];
    let extended = &extended.blocks[3];
    let earlier = shallow.sources.iter().find(|row| row.tag.position == 2).unwrap();
    let later = extended.sources.iter().find(|row| row.tag.position == 2).unwrap();
    assert_eq!(earlier.tag.depth, Depth::Middle(1));
    assert_eq!(later.tag.depth, Depth::Middle(3));
    assert!(
        values(&earlier.value).iter().zip(values(&later.value)).any(|(a, b)| (a - b).abs() > 2e-4),
        "different supplying depths must have observably different values",
    );
    let expired = extended.sources.iter().position(|row| row.tag.position == 1).unwrap();
    assert_eq!(extended.visible[expired], window.is_none());
}
