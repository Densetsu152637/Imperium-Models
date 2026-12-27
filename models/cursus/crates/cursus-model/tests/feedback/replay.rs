use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Device, Tensor};
use cursus_model::looped::feedback::{Feedback, FeedbackError, FeedbackMode, FeedbackOutput};
use cursus_model::looped::{CachedToken, Depth, KvRow, LoopError, TokenTrace};

use super::fixture::{assert_tensor, config, model, values, weights};

const IDS: [usize; 5] = [2, 11, 5, 13, 3];
const REQUEST: u64 = 12;

fn compare_rows(actual: &KvRow, expected: &KvRow) {
    assert_eq!(actual.tag, expected.tag);
    assert_tensor(&actual.key, &expected.key);
    assert_tensor(&actual.value, &expected.value);
}

fn compare_traces(actual: &TokenTrace, expected: &TokenTrace) {
    assert_eq!(actual.schedule, expected.schedule);
    assert_eq!(actual.blocks.len(), expected.blocks.len());
    assert_tensor(&actual.logits, &expected.logits);
    assert_tensor(&actual.hidden, &expected.hidden);
    for (got, want) in actual.blocks.iter().zip(&expected.blocks) {
        assert_tensor(&got.activation, &want.activation);
        compare_rows(&got.row, &want.row);
        assert_eq!(got.visible, want.visible);
        assert_eq!(got.score_shape, want.score_shape);
        assert_eq!(got.sources.len(), want.sources.len());
        for (got, want) in got.sources.iter().zip(&want.sources) {
            compare_rows(got, want);
        }
    }
}

fn row(token: &CachedToken, depth: Depth) -> &KvRow {
    match depth {
        Depth::Lead => &token.lead,
        Depth::Middle(depth) => &token.middle[depth - 1],
        Depth::Tail { .. } => &token.tail,
    }
}

fn check_sources(output: &FeedbackOutput, prior: &[CachedToken], window: Option<usize>) {
    for block in &output.trace.blocks {
        let tag = block.row.tag;
        assert_eq!(tag.request, REQUEST);
        assert_eq!(block.sources.len(), prior.len() + 1);
        assert_eq!(block.visible.len(), block.sources.len());
        for (index, source) in block.sources.iter().enumerate() {
            assert_eq!(source.tag.depth, tag.depth);
            assert_eq!(source.tag.request, REQUEST);
            if let Some(historical) = prior.get(index) {
                assert!(source.tag.position < tag.position);
                compare_rows(source, row(historical, tag.depth));
            } else {
                compare_rows(source, &block.row);
            }
            let distance = tag.position - source.tag.position;
            assert_eq!(block.visible[index], distance < window.unwrap_or(usize::MAX));
        }
    }
}

#[test]
fn disabled_and_zero_feedback_match_ordinary_attention_and_kv() {
    let device = Device::flex();
    for window in [None, Some(1), Some(2)] {
        let cfg = config(window);
        let model = model(cfg.clone(), &device);
        let uncached = model.forward(&IDS).unwrap();
        let mut ordinary = model.new_state(REQUEST, IDS.len()).unwrap();
        let baseline = model.prefill(&mut ordinary, &IDS, cfg.full_schedule()).unwrap();
        let modes = [
            FeedbackMode::Disabled,
            FeedbackMode::Delayed(weights(&device, true)),
            FeedbackMode::SingleCorrection(weights(&device, true)),
        ];
        for (index, mode) in modes.into_iter().enumerate() {
            let decoder = Feedback::new(&model, mode).unwrap();
            let mut state = decoder.new_state(REQUEST, IDS.len()).unwrap();
            let outputs = decoder.prefill(&mut state, &IDS).unwrap();
            for (position, actual) in outputs.iter().enumerate() {
                compare_traces(&actual.trace, &baseline[position]);
                let expected = uncached.logits.clone().narrow(1, position, 1);
                assert_tensor(&actual.trace.logits, &expected);
                for (block, (key, value)) in actual.trace.blocks.iter().zip(&uncached.rows) {
                    assert_tensor(&block.row.key, &key.clone().narrow(2, position, 1));
                    assert_tensor(&block.row.value, &value.clone().narrow(2, position, 1));
                }
                assert_eq!(actual.work.provisional_blocks, if index == 2 { 3 } else { 0 });
                assert_eq!(actual.work.readouts, 1);
            }
        }
    }
}

#[derive(Default)]
struct Weights(Vec<Vec<f32>>);

impl ModuleVisitor for Weights {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        self.0.push(values(&parameter.val()));
    }
}

fn inventory(module: &impl Module) -> Vec<Vec<f32>> {
    let mut weights = Weights::default();
    module.visit(&mut weights);
    weights.0
}

#[test]
fn active_arms_keep_parameters_frozen_with_mixed_request_lengths() {
    let device = Device::flex();
    let model = model(config(Some(2)), &device);
    let backbone = inventory(&model);
    for corrected in [false, true] {
        let matrices = weights(&device, false);
        let down = matrices.down.clone();
        let up = matrices.up.clone();
        let before = (values(&down), values(&up));
        let mode = if corrected {
            FeedbackMode::SingleCorrection(matrices)
        } else {
            FeedbackMode::Delayed(matrices)
        };
        let decoder = Feedback::new(&model, mode).unwrap();
        let mut left = decoder.new_state(REQUEST, IDS.len()).unwrap();
        let mut right = decoder.new_state(REQUEST, 2).unwrap();
        let mut isolated_left = decoder.new_state(REQUEST, IDS.len()).unwrap();
        let mut isolated_right = decoder.new_state(REQUEST, 2).unwrap();
        let last = [7, 4];
        let left_expected = decoder.prefill(&mut isolated_left, &IDS).unwrap();
        let right_expected = decoder.prefill(&mut isolated_right, &last).unwrap();
        for (t, (&token, expected)) in IDS.iter().zip(&left_expected).enumerate() {
            let held: Vec<_> = left.tokens().iter().cloned().collect();
            let output = decoder.step(&mut left, token).unwrap();
            compare_traces(&output.trace, &expected.trace);
            check_sources(&output, &held, Some(2));
            let retained = left.tokens().back().unwrap();
            for block in &output.trace.blocks {
                compare_rows(&block.row, row(retained, block.row.tag.depth));
            }
            if let Some(&token) = last.get(t) {
                let actual = decoder.step(&mut right, token).unwrap();
                compare_traces(&actual.trace, &right_expected[t].trace);
            }
        }
        assert_eq!((left.position(), right.position()), (5, 2));
        assert!(matches!(decoder.step(&mut right, 1), Err(FeedbackError::Loop(LoopError::Bounds))));
        assert_eq!((values(&down), values(&up)), before);
        assert_eq!(inventory(&model), backbone);
    }
}

#[test]
fn active_arms_replay_chunks_and_rollback_across_eviction() {
    let device = Device::flex();
    let model = model(config(Some(2)), &device);
    for mode in [
        FeedbackMode::Delayed(weights(&device, false)),
        FeedbackMode::SingleCorrection(weights(&device, false)),
    ] {
        let decoder = Feedback::new(&model, mode).unwrap();
        let mut state = decoder.new_state(REQUEST, IDS.len()).unwrap();
        let mut fresh = decoder.new_state(REQUEST, IDS.len()).unwrap();
        let mut changed = decoder.new_state(REQUEST, IDS.len()).unwrap();
        let full = decoder.prefill(&mut fresh, &IDS).unwrap();
        let changed = decoder.prefill(&mut changed, &[2, 11, 7, 8, 9]).unwrap();
        let first = decoder.prefill(&mut state, &IDS[..2]).unwrap();
        for (index, output) in first.iter().enumerate() {
            compare_traces(&output.trace, &full[index].trace);
            compare_traces(&output.trace, &changed[index].trace);
        }
        assert_ne!(values(&full[2].trace.logits), values(&changed[2].trace.logits));

        let boundary = state.snapshot();
        assert_eq!(boundary.position(), 2);
        let mut branch = state.fork();
        let alternate = decoder.prefill(&mut branch, &[7, 8, 9]).unwrap();
        compare_traces(&alternate[2].trace, &changed[4].trace);
        assert_eq!(branch.tokens().front().unwrap().lead.tag.position, 3);
        assert_eq!(state.tokens().front().unwrap().lead.tag.position, 0);
        branch.restore(&boundary).unwrap();
        assert_eq!(branch.tokens().front().unwrap().lead.tag.position, 0);
        let resumed = decoder.prefill(&mut branch, &IDS[2..]).unwrap();
        for (output, expected) in resumed.iter().zip(&full[2..]) {
            compare_traces(&output.trace, &expected.trace);
            assert_eq!(output.work, expected.work);
        }
    }
}

#[test]
fn drops_and_rejects_unpublished_outputs_and_preserves_the_committed_prefix() {
    let device = Device::flex();
    let model = model(config(Some(2)), &device);
    for mode in [
        FeedbackMode::Delayed(weights(&device, false)),
        FeedbackMode::SingleCorrection(weights(&device, false)),
    ] {
        let decoder = Feedback::new(&model, mode).unwrap();
        let mut state = decoder.new_state(REQUEST, 4).unwrap();
        drop(decoder.stage(&state, 7).unwrap());
        assert_eq!(state.position(), 0);
        assert!(state.tokens().is_empty());
        decoder.step(&mut state, IDS[0]).unwrap();
        let saved = state.snapshot();
        let mut same_prefix = state.fork();
        let mut foreign = decoder.new_state(REQUEST, 4).unwrap();
        let wrong_lineage = foreign.restore(&saved);
        assert!(matches!(wrong_lineage, Err(FeedbackError::Loop(LoopError::ForeignState))));

        let other = Feedback::new(&model, FeedbackMode::Disabled).unwrap();
        let mut other_state = other.new_state(REQUEST, 4).unwrap();
        assert!(matches!(other.stage(&state, 8), Err(FeedbackError::ForeignState)));
        assert!(matches!(other_state.restore(&saved), Err(FeedbackError::ForeignState)));

        let rejected = decoder.stage(&state, 7).unwrap();
        let wrong_revision = decoder.commit(&mut same_prefix, rejected);
        assert!(matches!(wrong_revision, Err(FeedbackError::StaleStage)));
        let rejected = decoder.stage(&state, 7).unwrap();
        state.restore(&saved).unwrap();
        assert!(matches!(decoder.commit(&mut state, rejected), Err(FeedbackError::StaleStage)));
        let invalid_chunk = decoder.prefill(&mut state, &[3, 17]);
        assert!(matches!(invalid_chunk, Err(FeedbackError::Loop(LoopError::Token(17)))));
        drop(decoder.stage(&state, 9).unwrap());
        assert_eq!(state.position(), 1);

        let stale = decoder.stage(&state, 3).unwrap();
        let actual = decoder.step(&mut state, IDS[1]).unwrap();
        let expected = decoder.step(&mut same_prefix, IDS[1]).unwrap();
        compare_traces(&actual.trace, &expected.trace);
        assert!(matches!(decoder.commit(&mut state, stale), Err(FeedbackError::StaleStage)));

        let replaced = decoder.stage(&state, 8).unwrap();
        state.reset(REQUEST);
        assert!(matches!(decoder.commit(&mut state, replaced), Err(FeedbackError::StaleStage)));
        assert!(matches!(state.restore(&saved), Err(FeedbackError::Loop(LoopError::ForeignState))));
        assert_eq!(state.position(), 0);
        let actual = decoder.step(&mut state, IDS[1]).unwrap();
        let expected = decoder.step(&mut foreign, IDS[1]).unwrap();
        compare_traces(&actual.trace, &expected.trace);
        assert_eq!(actual.work.sidecar_read_bytes, 0);
    }
}

#[test]
fn rejects_shared_backbone_and_incompatible_feedback_map() {
    let device = Device::flex();
    let mut cfg = config(None);
    cfg.middle_weights = cursus_model::looped::MiddleWeights::Shared;
    let shared = model(cfg, &device);
    let shared_result = Feedback::new(&shared, FeedbackMode::Disabled);
    assert!(matches!(shared_result, Err(FeedbackError::UntiedRequired)));
    let untied = model(config(None), &device);
    let mut wrong = weights(&device, false);
    wrong.up = Tensor::zeros([5, 8], &device);
    let wrong_shape = Feedback::new(&untied, FeedbackMode::Delayed(wrong));
    assert!(matches!(wrong_shape, Err(FeedbackError::Weights)));
    for invalid in [f32::NAN, f32::INFINITY] {
        let mut wrong = weights(&device, false);
        wrong.down = Tensor::full([8, 6], invalid, &device);
        assert!(matches!(
            Feedback::new(&untied, FeedbackMode::SingleCorrection(wrong)),
            Err(FeedbackError::Weights)
        ));
    }
}
