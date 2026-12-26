use std::collections::BTreeMap;

use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Device, Gradients, Tensor, TensorData};

use super::fixture::{assert_tensor, close, config, model, values, weights};
use super::oracle::{Arm, unroll};
use super::{Feedback, FeedbackMode, FeedbackWeights};

const IDS: [usize; 3] = [2, 11, 5];
const ABS: f32 = 2e-5;
const REL: f32 = 2e-3;

fn tracked(device: &Device) -> FeedbackWeights {
    let weights = weights(device, false);
    FeedbackWeights { down: weights.down.require_grad(), up: weights.up.require_grad() }
}

fn weighted_loss(logits: Vec<Tensor<3>>) -> Tensor<1> {
    let logits = Tensor::cat(logits, 1);
    let shape = logits.dims();
    let count = shape.into_iter().product::<usize>();
    let factors: Vec<_> = (0..count).map(|i| ((i * 17 % 31) as f32 - 12.0) / 17.0).collect();
    let weights = Tensor::from_data(TensorData::new(factors, shape), &logits.device());
    (logits * weights).sum()
}

struct Inventory<'a> {
    gradients: &'a Gradients,
    path: Vec<String>,
    values: BTreeMap<String, Vec<f32>>,
}

impl ModuleVisitor for Inventory<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let tensor = param.val();
        if let Some(grad) = tensor.grad(self.gradients) {
            let key = self.path.join(".");
            assert!(self.values.insert(key, values(&grad)).is_none());
        }
    }
}

fn inventory(module: &impl Module, gradients: &Gradients) -> BTreeMap<String, Vec<f32>> {
    let mut visitor = Inventory { gradients, path: Vec::new(), values: BTreeMap::new() };
    module.visit(&mut visitor);
    visitor.values
}

fn gradient(tensor: &Tensor<2>, grads: &Gradients) -> Vec<f32> {
    values(&tensor.grad(grads).expect("projection gradient"))
}

fn distinguishes(sum: f32, omitted: f32) -> bool {
    (sum - omitted).abs() > ABS + REL * sum.abs()
}

fn check_projection_sum<'a>(
    actual: &Tensor<2>,
    actual_grads: &Gradients,
    uses: impl Iterator<Item = (&'a Tensor<2>, bool)>,
    oracle_grads: &Gradients,
    label: &str,
) {
    let got = gradient(actual, actual_grads);
    let mut sum = vec![0.0; got.len()];
    let mut terms = Vec::new();
    for (position, (matrix, should_contribute)) in uses.enumerate() {
        let gradient = matrix.grad(oracle_grads);
        assert_eq!(gradient.is_some(), should_contribute, "{label} at position {position}");
        if let Some(gradient) = gradient {
            let term = values(&gradient);
            assert_eq!(term.len(), sum.len());
            for (sum, part) in sum.iter_mut().zip(&term) {
                *sum += part;
            }
            terms.push(term);
        }
    }
    close(&got, &sum, ABS, REL, label);
    for (position, term) in terms.iter().enumerate() {
        assert!(
            sum.iter().zip(term).any(|(&total, &part)| distinguishes(total, total - part)),
            "{label}: used contribution {position} falls inside the sum tolerance"
        );
    }
    assert!(
        sum.iter().enumerate().any(|(index, &total)| {
            terms.iter().filter(|term| distinguishes(total, total - term[index])).count() >= 2
        }),
        "{label}: no element requires at least two independent contributions"
    );
}

fn check_feedback_gradients(
    arm: Arm,
    actual: &FeedbackWeights,
    actual_grads: &Gradients,
    uses: &[FeedbackWeights],
    oracle_grads: &Gradients,
) {
    let corrected = matches!(arm, Arm::Correction);
    let last = uses.len() - 1;
    let down = uses.iter().enumerate().map(|(t, weights)| (&weights.down, corrected || t < last));
    let up = uses.iter().enumerate().map(|(t, weights)| (&weights.up, corrected || t > 0));
    check_projection_sum(&actual.down, actual_grads, down, oracle_grads, "compression gradient");
    check_projection_sum(&actual.up, actual_grads, up, oracle_grads, "expansion gradient");
}

fn check_unroll(arm: Arm, chunks: &[&[usize]]) {
    let device = Device::flex().autodiff();
    let cfg = config(Some(2));
    let actual = model(cfg.clone(), &device);
    let expected = model(cfg.clone(), &device);
    let draft = matches!(arm, Arm::Correction).then(|| model(cfg, &device));
    let expected_weights: Vec<_> = IDS.iter().map(|_| tracked(&device)).collect();
    let actual_weights = tracked(&device);
    let weights =
        FeedbackWeights { down: actual_weights.down.clone(), up: actual_weights.up.clone() };
    let mode = match arm {
        Arm::Delayed => FeedbackMode::Delayed(weights),
        Arm::Correction => FeedbackMode::SingleCorrection(weights),
    };
    let feedback = Feedback::new(&actual, mode).unwrap();
    let mut state = feedback.new_state(1, IDS.len()).unwrap();
    let got: Vec<_> =
        chunks.iter().flat_map(|ids| feedback.prefill(&mut state, ids).unwrap()).collect();
    assert_eq!(state.position(), IDS.len());
    let want = unroll(&expected, draft.as_ref(), arm, &expected_weights, &IDS);
    if matches!(arm, Arm::Delayed) {
        assert_eq!(got.first().unwrap().work.expansions, 0);
        assert_eq!(got.last().unwrap().work.compressions, 1);
    }
    for (output, reference) in got.iter().zip(&want) {
        assert_tensor(&output.trace.logits, &reference.logits);
        for ((actual, wanted), (key, value)) in output
            .trace
            .blocks
            .iter()
            .zip(&reference.activations)
            .zip(&reference.rows)
        {
            assert_tensor(&actual.activation, wanted);
            assert_tensor(&actual.row.key, key);
            assert_tensor(&actual.row.value, value);
        }
    }
    let actual_loss = weighted_loss(got.into_iter().map(|out| out.trace.logits).collect());
    let expected_loss = weighted_loss(want.into_iter().map(|out| out.logits).collect());
    let actual_grads = actual_loss.backward();
    let expected_grads = expected_loss.backward();
    check_feedback_gradients(
        arm,
        &actual_weights,
        &actual_grads,
        &expected_weights,
        &expected_grads,
    );
    let final_grads = inventory(&expected, &expected_grads);
    let draft_grads = draft.map_or_else(BTreeMap::new, |m| inventory(&m, &expected_grads));
    let run_grads = inventory(&actual, &actual_grads);
    assert_eq!(run_grads.len(), 26);
    assert_eq!(run_grads.keys().collect::<Vec<_>>(), final_grads.keys().collect::<Vec<_>>());
    if matches!(arm, Arm::Correction) {
        assert_eq!(draft_grads.len(), 18);
    }
    let mut both_passes = false;
    for (name, got) in run_grads {
        let mut sum = final_grads[&name].clone();
        if let Some(early) = draft_grads.get(&name) {
            for (final_term, &provisional_term) in sum.iter_mut().zip(early) {
                let total = *final_term + provisional_term;
                both_passes |=
                    distinguishes(total, *final_term) && distinguishes(total, provisional_term);
                *final_term = total;
            }
        }
        close(&got, &sum, ABS, REL, &name);
    }
    assert_eq!(both_passes, matches!(arm, Arm::Correction));
}

#[test]
fn delayed_gradients_match_explicit_time_unroll() {
    check_unroll(Arm::Delayed, &[&IDS]);
}

#[test]
fn correction_gradients_equal_the_sum_of_independent_pass_gradients() {
    check_unroll(Arm::Correction, &[&IDS]);
}

#[test]
fn delayed_projection_gradients_sum_across_prefill_chunks() {
    check_unroll(Arm::Delayed, &[&IDS[..1], &IDS[1..]]);
}

#[test]
fn correction_projection_gradients_sum_across_prefill_chunks() {
    check_unroll(Arm::Correction, &[&IDS[..1], &IDS[1..]]);
}

fn delayed_embedding_gradient(reset: bool) -> Vec<f32> {
    let device = Device::flex().autodiff();
    let model = model(config(Some(1)), &device);
    let decoder = Feedback::new(&model, FeedbackMode::Delayed(weights(&device, false))).unwrap();
    let mut state = decoder.new_state(7, 2).unwrap();
    decoder.step(&mut state, IDS[0]).unwrap();
    if reset {
        state.reset(7);
    }
    let current = decoder.step(&mut state, IDS[1]).unwrap();
    // An objective on the tail residual avoids the tied vocabulary head's gradient
    // to every embedding row. Window 1 excludes all prior attention rows.
    let tail = current.trace.blocks.last().unwrap().activation.clone();
    let coefficients = Tensor::from_data(
        TensorData::new(vec![0.5_f32, -0.7, 1.4, -0.9, 0.2, 1.1, -0.8, 0.3], [1, 1, 8]),
        &device,
    );
    let grads = (tail * coefficients).sum().backward();
    gradient(&model.embedding_weight(), &grads)
}

#[test]
fn delayed_gradients_cross_commits_and_stop_at_a_segment_reset() {
    let connected = delayed_embedding_gradient(false);
    let reset = delayed_embedding_gradient(true);
    let prior_id = IDS[0] * 8..(IDS[0] + 1) * 8;
    assert!(
        connected[prior_id.clone()]
            .iter()
            .zip(&reset[prior_id.clone()])
            .any(|(&connected, &reset)| distinguishes(connected, reset))
    );
    close(&reset[prior_id], &[0.0; 8], 0.0, 0.0, "reset upstream boundary");
}
