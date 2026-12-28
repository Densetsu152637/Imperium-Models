use burn::tensor::{Device, Tensor, TensorData, activation::log_softmax};
use cursus_model::looped::{LoopLm, TrainingBatch, TrainingLane};

use crate::parameters::{grads, weights};
use crate::step::sgd_reference_step;

const FIRST: &[usize] = &[1, 4, 7, 3];
const SECOND: &[usize] = &[2, 5, 9];

fn assert_close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= 1e-4, "{i} {a} != {b}");
    }
}

fn scalar_reference(
    logits: Tensor<3>,
    tokens: &[usize],
    observed: &[bool],
    device: &Device,
) -> Tensor<1> {
    let mut terms = Vec::new();
    for (position, (&token, &live)) in tokens[1..].iter().zip(observed).enumerate() {
        if live {
            let row = logits.clone().narrow(1, position, 1).flatten::<2>(0, 1);
            let target = Tensor::from_data(TensorData::new(vec![token as i32], [1, 1]), device);
            terms.push(log_softmax(row, 1).gather(1, target).sum() * -1.0);
        }
    }
    terms.into_iter().reduce(|a, b| a + b).unwrap()
}

fn gradients(shared: bool, dropped_lane: bool) -> (bool, bool) {
    let device = Device::flex().autodiff();
    let model = LoopLm::new(super::tiny(shared), &device).unwrap();
    let first = TrainingLane::single(FIRST, &[true, false, true]);
    let second_mask = [true, !dropped_lane];
    let second = TrainingLane::single(SECOND, &second_mask);
    let batch = TrainingBatch::new(model.config(), &[first, second]).unwrap();
    let actual = model.forward_training(&batch).unwrap();
    let left = model.forward(FIRST).unwrap().logits;
    let right = model.forward(SECOND).unwrap().logits;
    let expected_loss = scalar_reference(left.clone(), FIRST, &[true, false, true], &device)
        + scalar_reference(right.clone(), SECOND, &[true, true], &device);
    let left_len = FIRST.len() * model.config().vocab;
    let right_len = SECOND.len() * model.config().vocab;
    let all = actual.logits.to_data().try_to_vec::<f32>().unwrap();
    assert_close(&all[..left_len], &left.to_data().try_to_vec::<f32>().unwrap());
    assert_close(
        &all[left_len..left_len + right_len],
        &right.to_data().try_to_vec::<f32>().unwrap(),
    );
    let actual = grads(&model, &actual.loss_sum.backward()).unwrap();
    let expected = grads(&model, &expected_loss.backward()).unwrap();
    assert_eq!(actual.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>());
    let equal = actual.iter().all(|(name, value)| {
        let a = value.to_data().try_to_vec::<f32>().unwrap();
        let b = expected[name].to_data().try_to_vec::<f32>().unwrap();
        a.iter().zip(b).all(|(left, right)| (left - right).abs() <= 1e-4)
    });
    (equal, actual.contains_key("emb.weight"))
}

#[test]
fn batched_forward_parity() {
    for shared in [false, true] {
        assert_eq!(gradients(shared, false), (true, true));
    }
    let bad = TrainingLane::single(FIRST, &[true, false]);
    assert!(TrainingBatch::new(&super::tiny(true), &[bad]).is_err());
}

#[test]
fn planted_parity_error() {
    for shared in [false, true] {
        assert_eq!(gradients(shared, true), (false, true));
    }
}

#[test]
fn ordinary_update_reference() {
    let device = Device::flex().autodiff();
    let model = LoopLm::new(super::tiny(false), &device).unwrap();
    let observed = &[true, false, true];
    let batch =
        TrainingBatch::new(model.config(), &[TrainingLane::single(FIRST, observed)]).unwrap();
    let oracle = scalar_reference(model.forward(FIRST).unwrap().logits, FIRST, observed, &device);
    let explicit = grads(&model, &oracle.backward()).unwrap();
    let before = weights(&model).unwrap();
    let (next, stats) = sgd_reference_step(&model, &batch, 0.01).unwrap();
    assert_eq!(stats.target_tokens, 2);
    let after = weights(&next).unwrap();
    for (name, initial) in &before {
        let initial = initial.to_data().try_to_vec::<f32>().unwrap();
        let grad = explicit[name].to_data().try_to_vec::<f32>().unwrap();
        let expected: Vec<_> = initial.iter().zip(grad).map(|(w, g)| w - 0.005 * g).collect();
        assert_close(&after[name].to_data().try_to_vec::<f32>().unwrap(), &expected);
    }
    let no_targets = TrainingLane::single(FIRST, &[false; 3]);
    assert!(TrainingBatch::new(model.config(), &[no_targets]).is_err());
}
