use burn::tensor::{Tensor, TensorData, activation::log_softmax};

use super::*;
use crate::{
    manifest::Selection,
    parameters::{grads, weights},
    step::{Accumulated, Optimizer, apply},
};

#[test]
fn arms_off_is_baseline() {
    let bytes = fixture().run_bytes();
    let m = ArmManifest::parse(&bytes, None).unwrap();
    assert_eq!(m.switches(), Switches::default());
    assert_eq!(m.dense_controls(), ArmId::ALL);
    let model = baseline(&m);
    let lanes = lanes();
    let wrapped = batch(model.config(), &lanes);
    let ordinary = cursus_model::looped::TrainingBatch::new(model.config(), &lanes).unwrap();
    let direct = model.forward_training(&ordinary).unwrap();
    let extension_off = model.forward_training(wrapped.dense()).unwrap();
    assert_eq!(values(&direct.logits), values(&extension_off.logits));

    let left = grads(&model, &direct.loss_sum.backward()).unwrap();
    let right = grads(&model, &extension_off.loss_sum.backward()).unwrap();
    for (name, value) in &left {
        assert_eq!(values(value), values(&right[name]));
    }
    let update = |batch| {
        let mut accumulated = Accumulated::default();
        accumulated.add(&model, batch).unwrap();
        apply(
            &model,
            &Optimizer::new(),
            accumulated,
            m.baseline().optimizer,
            m.baseline().schedule.learning_rate,
            &Selection::All,
        )
        .unwrap()
        .0
    };
    let left = weights(&update(&ordinary)).unwrap();
    let right = weights(&update(wrapped.dense())).unwrap();
    for (name, value) in left {
        assert_eq!(values(&value), values(&right[&name]));
    }

    let mut wrong = sidecar(&bytes);
    wrong["baseline_sha256"] = json!(sha256(b"other"));
    assert!(ArmManifest::parse(&bytes, Some(&serde_json::to_vec(&wrong).unwrap())).is_err());
}

fn native_logits(reference: &ModelArm<'_>, ids: &[usize]) -> Tensor<3> {
    let rows: Vec<_> = match reference {
        ModelArm::Halting(arm) => {
            let mut state = arm.new_state(18, ids.len()).unwrap();
            ids.iter().map(|&id| arm.step(&mut state, id).unwrap().token.logits).collect()
        }
        ModelArm::Delayed(arm) | ModelArm::Correction(arm) => {
            let mut state = arm.new_state(18, ids.len()).unwrap();
            ids.iter()
                .map(|&id| {
                    let candidate = arm.stage(&state, id).unwrap();
                    arm.commit(&mut state, candidate).unwrap().trace.logits
                })
                .collect()
        }
        ModelArm::Mixing(arm) => {
            let mut state = arm.new_state(18, ids.len()).unwrap();
            ids.iter().map(|&id| arm.step(&mut state, id).unwrap().output.logits).collect()
        }
    };
    Tensor::cat(rows, 1)
}

fn explicit_loss(arm: &SyntheticArm, input: &ArmTrainingBatch<'_>, got: &Tensor<3>) -> Tensor<1> {
    let reference = arm.evaluator().unwrap();
    let mut terms = Vec::new();
    for segment in input.segments() {
        let logits = native_logits(&reference, segment.tokens);
        let actual =
            got.clone().narrow(0, segment.lane, 1).narrow(1, segment.start, segment.tokens.len());
        assert!(close(&values(&actual), &values(&logits)));
        for query in 0..segment.tokens.len() {
            if let Some(target) = segment.target(query) {
                let label = Tensor::from_data(
                    TensorData::new(vec![target as i32], [1, 1, 1]),
                    &logits.device(),
                );
                let row = logits.clone().narrow(1, query, 1);
                terms.push(-log_softmax(row, 2).gather(2, label).sum());
            }
        }
    }
    terms.into_iter().reduce(|total, term| total + term).unwrap()
}

#[test]
fn arm_training_parity() {
    for mechanism in Mechanism::ALL {
        let arm = start(mechanism, None);
        let examples = lanes();
        let input = batch(arm.model.config(), &examples);
        let actual = arm.forward(&input).unwrap().output;
        let reference = explicit_loss(&arm, &input, &actual.logits);
        let actual = actual.loss_sum.backward();
        let reference = reference.backward();
        let observed = grads(&arm.model, &actual).unwrap();
        let expected = grads(&arm.model, &reference).unwrap();
        for (name, value) in observed {
            assert!(close(&values(&value), &values(&expected[&name])), "{mechanism:?} {name}");
        }
        for (name, weight) in &arm.side.values {
            let actual = weight.grad(&actual).unwrap();
            let expected = weight.grad(&reference).unwrap();
            assert!(close(&values(&actual), &values(&expected)), "{mechanism:?} {name}");
        }
        let wrong = [
            TrainingLane { observed: &[true, false, false, true, true], ..lanes()[0] },
            TrainingLane::single(&SHORT, &[true, true]),
        ];
        let altered = arm.forward(&batch(arm.model.config(), &wrong)).unwrap().output;
        let original = arm.forward(&input).unwrap().output;
        assert!(!close(&values(&original.loss_sum), &values(&altered.loss_sum)));
        let full = grads(&arm.model, &original.loss_sum.backward()).unwrap();
        let missing = grads(&arm.model, &altered.loss_sum.backward()).unwrap();
        assert!(full.iter().any(|(name, value)| !close(&values(value), &values(&missing[name]))));
    }
}

#[test]
fn arm_causal_isolation() {
    for mechanism in Mechanism::ALL {
        let arm = start(mechanism, None);
        let forward = |data| arm.forward(&batch(arm.model.config(), data)).unwrap().output.logits;
        let examples = lanes();
        let original = forward(&examples);

        let future = [
            TrainingLane { tokens: &[1, 4, 7, 3, 6, 5], ..lanes()[0] },
            TrainingLane::single(&SHORT, &[true, true]),
        ];
        let future = forward(&future);
        let rows = |logits: &Tensor<3>, lane, start, len| {
            values(&logits.clone().narrow(0, lane, 1).narrow(1, start, len))
        };
        assert!(close(&rows(&original, 0, 0, 5), &rows(&future, 0, 0, 5)));
        assert_ne!(rows(&original, 0, 5, 1), rows(&future, 0, 5, 1));

        let neighbor =
            [lanes().into_iter().next().unwrap(), TrainingLane::single(&[12, 4, 8], &[true, true])];
        assert!(close(&rows(&original, 0, 0, 6), &rows(&forward(&neighbor), 0, 0, 6)));

        let segment = [
            TrainingLane { tokens: &[12, 4, 7, 3, 6, 2], ..lanes()[0] },
            TrainingLane::single(&SHORT, &[true, true]),
        ];
        let segment = forward(&segment);
        assert_ne!(rows(&original, 0, 0, 2), rows(&segment, 0, 0, 2));
        assert!(close(&rows(&original, 0, 2, 4), &rows(&segment, 0, 2, 4)));

        let less_padding = [
            TrainingLane { tokens: &IDS[..5], observed: &MASK[..4], segment_starts: &[2] },
            TrainingLane::single(&SHORT, &[true, true]),
        ];
        let less_padding = forward(&less_padding);
        assert_eq!(original.dims()[1], 6);
        assert_eq!(less_padding.dims()[1], 5);
        assert!(close(&rows(&original, 1, 0, 3), &rows(&less_padding, 1, 0, 3)));
    }
}
