//! Labelled analysis runs after the causal paired rollouts.

use burn::tensor::Device;
use ncm_model::halting::{
    AdaptivePolicy, Decision, DecisionRule, GainEstimator, HaltingArm, HaltingMode, PredictedGains,
    Route,
};
use ncm_model::looped::{Depth, LoopError, LoopLm, LoopState, Schedule, SequenceLayout, TokenTrace};

use super::fixture::{
    BOUNDS, D, DEEP, H, RETAINED, RULE, SHALLOW, head, model, policy, prediction, same_row,
    same_tensor, same_trace, values,
};

const HORIZON: usize = 3;
const REQUEST: u64 = 91;
const WITH_STATE: f64 = 0.5;
const HIGH_PRICE: f64 = 0.5;

struct Branch {
    state: LoopState,
    source: TokenTrace,
    suffix: Vec<TokenTrace>,
}

struct Pair {
    ids: [usize; HORIZON],
    shallow: Branch,
    retained: Branch,
    deep: Branch,
}

fn same_fork(
    model: &LoopLm,
    prefix: &LoopState,
    token: usize,
    ids: [usize; HORIZON],
    suffix: [Schedule; HORIZON],
) -> Pair {
    let d = model.stage(prefix, token, D).unwrap();
    let h = model.advance(&d, H).unwrap();
    let run = |(state, source): (LoopState, TokenTrace)| Branch {
        suffix: force_suffix(model, &mut state.fork(), ids, suffix),
        state,
        source,
    };
    Pair {
        ids,
        shallow: run(model.finish(d, D).unwrap()),
        retained: run(model.finish(h.clone(), D).unwrap()),
        deep: run(model.finish(h, H).unwrap()),
    }
}

fn force_suffix(
    model: &LoopLm,
    state: &mut LoopState,
    ids: [usize; HORIZON],
    schedule: [Schedule; HORIZON],
) -> Vec<TokenTrace> {
    ids.into_iter()
        .zip(schedule)
        .map(|(id, schedule)| model.step(state, id, schedule).unwrap())
        .collect()
}

#[test]
fn source_readout_and_retained_passes_are_isolated_on_identical_suffix_ids() {
    let model = model(Some(4), &Device::flex());
    let prefix = model.new_state(REQUEST, 8).unwrap();
    let ids = [1, 0, 2];
    let pair = same_fork(&model, &prefix, 0, ids, [SHALLOW; HORIZON]);
    assert_eq!(prefix.position(), 0);
    assert!(prefix.tokens().is_empty());
    assert_eq!(pair.shallow.source.schedule, SHALLOW);
    assert_eq!(pair.retained.source.schedule, RETAINED);
    assert_eq!(pair.deep.source.schedule, DEEP);
    assert_eq!(prediction(&pair.shallow.source), 1);
    assert_eq!(prediction(&pair.deep.source), 2);

    for (left, right) in pair.shallow.source.blocks[..=D].iter().zip(&pair.retained.source.blocks) {
        same_row(&left.row, &right.row);
        same_tensor(&left.activation, &right.activation);
    }
    for (left, right) in pair.retained.source.blocks[..=H].iter().zip(&pair.deep.source.blocks) {
        same_row(&left.row, &right.row);
        same_tensor(&left.activation, &right.activation);
    }
    same_row(&pair.shallow.state.tokens()[0].tail, &pair.retained.state.tokens()[0].tail);
    same_tensor(&pair.shallow.source.logits, &pair.retained.source.logits);
    assert_eq!(pair.ids, ids);
    for (left, right) in pair.shallow.suffix.iter().zip(&pair.retained.suffix) {
        same_trace(left, right);
    }

    let shallow = model.config().work(&[SHALLOW], SequenceLayout::Streaming, 4).unwrap();
    let retained = model.config().work(&[RETAINED], SequenceLayout::Streaming, 4).unwrap();
    let deep = model.config().work(&[DEEP], SequenceLayout::Streaming, 4).unwrap();
    assert_eq!(retained, deep);
    assert_eq!(retained.block_tokens - shallow.block_tokens, (H - D) as u128);
    assert_eq!(retained.retained_kv_bytes - shallow.retained_kv_bytes, 32);
    let scratch_bytes = |source: &TokenTrace| {
        source.blocks.iter().map(|block| block.activation.dims()[2] * 4).sum::<usize>()
    };
    assert_eq!(scratch_bytes(&pair.retained.source), scratch_bytes(&pair.deep.source));
    assert_eq!(scratch_bytes(&pair.retained.source) - scratch_bytes(&pair.shallow.source), 16);
}

#[test]
fn forced_delayed_deep_query_sees_actual_rows_after_edits_and_rollback() {
    let model = model(Some(4), &Device::flex());
    let prefix = model.new_state(REQUEST, 8).unwrap();
    let before_source = prefix.snapshot();
    let ids = [1, 0, 2];
    let forced = [SHALLOW, SHALLOW, DEEP];
    let pair = same_fork(&model, &prefix, 0, ids, forced);
    check_delayed_source(&pair.shallow.suffix, &pair.shallow.state, D);
    check_delayed_source(&pair.retained.suffix, &pair.retained.state, H);
    check_delayed_source(&pair.deep.suffix, &pair.deep.state, H);
    for (left, right) in pair.shallow.suffix[..2].iter().zip(&pair.retained.suffix[..2]) {
        same_trace(left, right);
    }
    let d = &pair.shallow.suffix[2].blocks[H].activation;
    let h = &pair.retained.suffix[2].blocks[H].activation;
    assert!(values(d).into_iter().zip(values(h)).any(|(x, y)| (x - y).abs() > 2e-4));

    let committed = pair.retained.state.snapshot();
    let mut edit = pair.retained.state.fork();
    let _ = force_suffix(&model, &mut edit, ids, forced);
    edit.restore(&before_source).unwrap();
    model.step(&mut edit, 3, SHALLOW).unwrap();
    let edited_source = edit.fork();
    let edited = force_suffix(&model, &mut edit, ids, forced);
    check_delayed_source(&edited, &edited_source, D);
    assert_ne!(
        values(&edited[2].blocks[H].sources[0].value),
        values(&pair.shallow.suffix[2].blocks[H].sources[0].value),
    );

    let mut corrupt = committed.clone();
    *corrupt.middle_depth_tag_mut(0, H).unwrap() = Depth::Middle(D);
    assert!(matches!(edit.restore(&corrupt), Err(LoopError::CacheRows(0))));
    assert_eq!(edit.position(), 4);
    assert_eq!(edit.tokens()[0].schedule, SHALLOW);
    edit.restore(&committed).unwrap();
    let restored = force_suffix(&model, &mut edit, ids, forced);
    check_delayed_source(&restored, &pair.retained.state, H);
    same_trace(&restored[2], &pair.retained.suffix[2]);
}

fn check_delayed_source(suffix: &[TokenTrace], source_state: &LoopState, depth: usize) {
    let query = &suffix[HORIZON - 1].blocks[H];
    let source = &query.sources[0];
    assert!(query.visible[0]);
    assert_eq!((source.tag.request, source.tag.position), (REQUEST, 0));
    assert_eq!(source.tag.depth, Depth::Middle(depth));
    same_row(source, &source_state.tokens()[0].middle[depth - 1]);
}

struct LabelledPair {
    repaired: bool,
    damaged: bool,
    later: f64,
    retained_only: f64,
}

fn label(pair: &Pair, next: [usize; HORIZON]) -> Result<LabelledPair, &'static str> {
    if pair.ids[1..] != next[..HORIZON - 1] || next.iter().any(|&id| id >= 4) {
        return Err("targets must follow the same forced suffix");
    }
    let shallow = prediction(&pair.shallow.source) == pair.ids[0];
    let deep = prediction(&pair.deep.source) == pair.ids[0];
    let suffix_score = |branch: &Branch| {
        branch.suffix.iter().zip(next).map(|(trace, id)| target_probability(trace, id)).sum::<f64>()
            / HORIZON as f64
    };
    Ok(LabelledPair {
        repaired: !shallow && deep,
        damaged: shallow && !deep,
        later: suffix_score(&pair.deep) - suffix_score(&pair.shallow),
        retained_only: suffix_score(&pair.retained) - suffix_score(&pair.shallow),
    })
}

fn target_probability(trace: &TokenTrace, target: usize) -> f64 {
    let logits = values(&trace.logits);
    let center = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<_> = logits.into_iter().map(|x| (f64::from(x - center)).exp()).collect();
    weights[target] / weights.iter().sum::<f64>()
}

fn event(value: bool) -> f64 {
    if value { 1.0 } else { 0.0 }
}

impl LabelledPair {
    fn gain(&self) -> f64 {
        event(self.repaired) - event(self.damaged)
    }
}

fn score_policy(samples: &[(PredictedGains, LabelledPair)], rule: DecisionRule) -> (usize, f64) {
    let price = rule.incremental_price(BOUNDS).unwrap();
    let continued = samples
        .iter()
        .filter(|(p, _)| rule.decide(BOUNDS, Some(*p)).unwrap() == Decision::Continue);
    let (count, total) = continued.fold((0, 0.0), |(count, total), (_, outcome)| {
        (count + 1, total + outcome.gain() + rule.state_weight * outcome.later - price)
    });
    (count, total / samples.len() as f64)
}

#[test]
fn paired_calibration_uses_one_population_and_frozen_price_state_arms() {
    let model = model(None, &Device::flex());
    let mut candidate = policy(head([0.0; 2], 0.0));
    candidate.scorer.repair = head([0.25, 0.0], 0.0);
    candidate.scorer.damage = head([-0.25, 0.0], 0.0);
    let arm = HaltingArm::new(&model, HaltingMode::Adaptive(candidate.clone())).unwrap();
    let prefix = model.new_state(REQUEST, 8).unwrap();
    let cases = [(0, [2, 1, 0]), (0, [1, 2, 0]), (1, [3, 0, 1]), (1, [0, 3, 1])];
    let samples: Vec<_> = cases
        .into_iter()
        .map(|(source, ids)| {
            let candidate = arm.step(&mut arm.new_state(REQUEST, 8).unwrap(), source).unwrap();
            let pair = same_fork(&model, &prefix, source, ids, [SHALLOW, SHALLOW, DEEP]);
            assert_eq!(candidate.route, Route::Adaptive(Decision::Stop));
            same_trace(&candidate.token, &pair.shallow.source);
            assert!(label(&pair, [(ids[1] + 1) % 4, ids[2], 0]).is_err());
            let outcome = label(&pair, [ids[1], ids[2], 2]).unwrap();
            (candidate.predictions.unwrap(), outcome)
        })
        .collect();

    let count = samples.len() as f64;
    let actual_signed = samples.iter().map(|(_, outcome)| outcome.gain()).sum::<f64>() / count;
    let actual_repair =
        samples.iter().filter(|(_, outcome)| outcome.repaired).count() as f64 / count;
    let actual_damage =
        samples.iter().filter(|(_, outcome)| outcome.damaged).count() as f64 / count;
    assert_eq!((actual_signed, actual_repair, actual_damage), (0.25, 0.5, 0.25));
    assert_eq!(actual_signed, actual_repair - actual_damage);
    assert!(samples.iter().any(|(_, outcome)| {
        (outcome.later - outcome.retained_only).abs() > 1e-6
    }));

    let mean = |value: fn(&PredictedGains) -> f64| {
        samples.iter().map(|(p, _)| value(p)).sum::<f64>() / count
    };
    let signed = mean(|p| p.signed);
    let repair = mean(|p| p.repair);
    let damage = mean(|p| p.damage);
    let net_events = mean(|p| p.repair - p.damage);
    assert!((net_events - (repair - damage)).abs() < 1e-12);
    assert_ne!(signed, net_events);
    let signed_error = (signed - actual_signed).abs();
    let decomposed_error = (net_events - actual_signed).abs();
    assert_ne!(signed_error, decomposed_error);
    assert!(repair < actual_repair && damage > actual_damage);

    compare_policy_arms(&model, candidate, &samples);
}

fn compare_policy_arms(
    model: &LoopLm,
    candidate: AdaptivePolicy,
    samples: &[(PredictedGains, LabelledPair)],
) {

    for (estimator, expected) in [(GainEstimator::Signed, 4), (GainEstimator::RepairMinusDamage, 2)]
    {
        let no_state = DecisionRule { estimator, ..RULE };
        let with_state = DecisionRule { state_weight: WITH_STATE, ..no_state };
        let expensive = DecisionRule { price_per_pass: HIGH_PRICE, ..with_state };
        for (rule, expected) in [(no_state, 0), (with_state, expected), (expensive, 0)] {
            let mode = HaltingMode::Adaptive(AdaptivePolicy { rule, ..candidate.clone() });
            let arm = HaltingArm::new(model, mode).unwrap();
            let routed = [0, 0, 1, 1]
                .map(|id| arm.step(&mut arm.new_state(REQUEST, 8).unwrap(), id).unwrap());
            let count = routed
                .iter()
                .filter(|r| r.route == Route::Adaptive(Decision::Continue))
                .count();
            let (predicted_count, mean_benefit) = score_policy(samples, rule);
            assert_eq!((count, predicted_count), (expected, expected));
            assert!(mean_benefit.is_finite());
        }
    }
}

#[test]
fn free_generation_uses_separate_branches_from_the_labelled_suffix() {
    let model = model(None, &Device::flex());
    let prefix = model.new_state(REQUEST, 8).unwrap();
    let pair = same_fork(&model, &prefix, 0, [3, 2, 1], [SHALLOW; HORIZON]);
    let generate = |branch: &Branch| {
        let mut state = branch.state.fork();
        let mut next = prediction(&branch.source);
        std::array::from_fn::<_, HORIZON, _>(|_| {
            let id = next;
            next = prediction(&model.step(&mut state, id, SHALLOW).unwrap());
            id
        })
    };
    let shallow = generate(&pair.shallow);
    assert_eq!(shallow, generate(&pair.retained));
    assert_ne!(shallow[0], generate(&pair.deep)[0]);
    assert_eq!(pair.ids, [3, 2, 1]);
    assert_eq!(pair.shallow.state.position(), 1);
    assert_eq!(pair.retained.state.position(), 1);
    assert_eq!(pair.deep.state.position(), 1);
}
