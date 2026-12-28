use std::collections::BTreeMap;

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::{LoopLm, TrainingBatch, TrainingLane};

use crate::{
    Error,
    manifest::{Adam, Selection},
    parameters::{grads, replace, weights},
    state::StopReason,
    step::{Accumulated, Optimizer, apply},
};

use super::parity::{FIRST, SECOND, assert_close, scalar_reference};

const ADAM: Adam = Adam { beta1: 0.8, beta2: 0.95, epsilon: 0.05 };
const RATE: f64 = 0.03;
const FIRST_MASK: &[bool] = &[true, false, true];
const SECOND_MASK: &[bool] = &[true, false];

fn batches(model: &LoopLm) -> [TrainingBatch; 2] {
    [
        TrainingBatch::new(model.config(), &[TrainingLane::single(FIRST, FIRST_MASK)]).unwrap(),
        TrainingBatch::new(model.config(), &[TrainingLane::single(SECOND, SECOND_MASK)]).unwrap(),
    ]
}

fn accumulate(model: &LoopLm) -> Accumulated {
    let mut result = Accumulated::default();
    for batch in batches(model) {
        result.add(model, &batch).unwrap();
    }
    result
}

fn read(tensor: &Tensor<1>) -> Vec<f32> {
    tensor.to_data().try_to_vec().unwrap()
}

fn per_sequence(model: &LoopLm, device: &Device) -> BTreeMap<String, Tensor<1>> {
    let left = scalar_reference(model.forward(FIRST).unwrap().logits, FIRST, FIRST_MASK, device);
    let right =
        scalar_reference(model.forward(SECOND).unwrap().logits, SECOND, SECOND_MASK, device);
    grads(model, &(left + right).backward()).unwrap()
}

type ScalarMoments = BTreeMap<String, Vec<(f64, f64)>>;

fn independently_update(
    model: &LoopLm,
    next: &LoopLm,
    actual: &Optimizer,
    explicit: &BTreeMap<String, Tensor<1>>,
    oracle: &mut ScalarMoments,
    time: i32,
) -> u128 {
    let mut changed = 0;
    let output = weights(next).unwrap();
    for (name, initial) in weights(model).unwrap() {
        let before = read(&initial);
        let observed = read(&output[&name]);
        let derivatives = read(&explicit[&name]);
        let state = oracle.entry(name.clone()).or_insert_with(|| vec![(0.0, 0.0); before.len()]);
        let mut expected = Vec::new();
        for ((value, gradient), (first, second)) in
            before.iter().zip(derivatives).zip(state.iter_mut())
        {
            let g = f64::from(gradient) / 3.0;
            *first = ADAM.beta1 * (*first) + (1.0 - ADAM.beta1) * g;
            *second = ADAM.beta2 * (*second) + (1.0 - ADAM.beta2) * g * g;
            let corrected_first = *first / (1.0 - ADAM.beta1.powi(time));
            let corrected_second = *second / (1.0 - ADAM.beta2.powi(time));
            expected.push(
                (f64::from(*value)
                    - RATE * corrected_first / (corrected_second.sqrt() + ADAM.epsilon))
                    as f32,
            );
        }
        assert_close(&observed, &expected);
        let expected_first: Vec<_> = state.iter().map(|(first, _)| *first as f32).collect();
        let expected_second: Vec<_> = state.iter().map(|(_, second)| *second as f32).collect();
        assert_eq!(actual[&name].time, time as u64);
        assert_close(&read(&actual[&name].first), &expected_first);
        assert_close(&read(&actual[&name].second), &expected_second);
        changed += observed.iter().zip(before).filter(|(new, old)| **new != *old).count() as u128;
    }
    changed
}

#[test]
fn ordinary_update_reference() {
    for shared in [false, true] {
        let device = Device::flex().autodiff();
        let mut model = crate::parameters::seeded_model(&super::tiny(shared), &device, 1).unwrap();
        let mut optimizer = Optimizer::new();
        let mut oracle = ScalarMoments::new();
        for time in 1..=2 {
            let accumulated = accumulate(&model);
            assert_eq!(accumulated.work.target_tokens, 3);
            let explicit = per_sequence(&model, &device);
            let mut wrong = accumulate(&model);
            wrong.work.target_tokens += 1;
            let (wrong, _, _) =
                apply(&model, &optimizer, wrong, ADAM, RATE, &Selection::All).unwrap();
            let (next, moments, stats) =
                apply(&model, &optimizer, accumulated, ADAM, RATE, &Selection::All).unwrap();
            let expected =
                independently_update(&model, &next, &moments, &explicit, &mut oracle, time);
            assert_eq!(stats.changed_values, expected);
            assert_eq!(stats.optimizer_states, moments.len() as u128);
            let planted = read(&weights(&wrong).unwrap()["emb.weight"]);
            let correct = read(&weights(&next).unwrap()["emb.weight"]);
            assert!(
                planted.iter().zip(correct).any(|(wrong, correct)| (*wrong - correct).abs() > 1e-5)
            );
            model = next;
            optimizer = moments;
        }
        let missing = TrainingLane::single(FIRST, &[false; 3]);
        assert!(TrainingBatch::new(model.config(), &[missing]).is_err());
    }
}

#[test]
fn nonfinite_execution_separates_forward_from_backward() {
    let device = Device::flex().autodiff();
    let model = crate::parameters::seeded_model(&super::tiny(true), &device, 1).unwrap();
    let mut invalid = weights(&model).unwrap();
    let [len] = invalid["emb.weight"].dims();
    invalid.insert(
        "emb.weight".into(),
        Tensor::from_data(TensorData::new(vec![f32::NAN; len], [len]), &device),
    );
    let invalid = replace(model.clone(), invalid).unwrap();
    let [first, _] = batches(&invalid);
    let mut accumulated = Accumulated::default();
    assert!(matches!(
        accumulated.add(&invalid, &first),
        Err(Error::Stop(StopReason::NonFiniteLoss))
    ));
    assert!(accumulated.work.forward_macs > 0);
    assert_eq!(accumulated.work.backward_macs, 0);

    let regular = model.forward_training(&first).unwrap().loss_sum;
    let embedding = weights(&model).unwrap().remove("emb.weight").unwrap();
    let zero = embedding.clone() - embedding.detach();
    let singular = zero.sqrt().sum();
    let finite_loss = regular + singular;
    assert!(crate::parameters::finite(&finite_loss));
    assert!(matches!(
        grads(&model, &finite_loss.backward()),
        Err(Error::Stop(StopReason::NonFiniteGradient))
    ));
}
