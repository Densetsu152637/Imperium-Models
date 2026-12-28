use std::{collections::BTreeMap, fs};

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::feedback::{Feedback, FeedbackControl, FeedbackMode, FeedbackWeights};

use super::{Case, connect, no_cost};
use crate::{
    admission::Purpose,
    arms::{ArmSpec, LoadedArm, Mechanism, ModelArm},
    checkpoint::{Checkpoint, TensorState},
    evaluation::Decoded,
    parameters::{Values, replace, seeded_model},
};

type WeightBits = BTreeMap<String, Vec<u32>>;

#[derive(Clone, Debug, PartialEq)]
struct Row {
    passes: usize,
    logits: Vec<u32>,
}

#[test]
fn selected_evaluation_and_export_replay_committed_weights() {
    let case = Case::small(Mechanism::DelayedFeedback, None);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("selected");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let train = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &train, &mut no_cost).unwrap();
    let captured = trainer.checkpoint(&auth, &mut no_cost).unwrap();
    assert_eq!(captured.header.state.step, 1);
    assert_eq!(captured, Checkpoint::read(&path).unwrap());

    let dev = case.stage(&mut trainer, &auth, Purpose::Evaluate).unwrap();
    let (index, tokens) = development_input(&case);
    let prediction = trainer.evaluate(&auth, &dev, index, 1, None, &mut no_cost).unwrap();
    let output = dir.path().join("arm-weights");
    trainer.export_weights(&auth, &output, &mut no_cost).unwrap();
    let bytes = fs::read(&output).unwrap();
    assert!(trainer.export_weights(&auth, &output, &mut no_cost).is_err());
    assert_eq!(bytes, fs::read(output).unwrap());

    let selected = case.selected_plan();
    let arms = selected.selected.as_ref().unwrap();
    let spec: ArmSpec = serde_json::from_slice(&case.arm_spec).unwrap();
    let loaded = LoadedArm::load_cpu(&arms.manifest, spec, &bytes).unwrap();
    let (dense, side) = loaded.weights_for_test().unwrap();
    let actual_bits = dense
        .into_iter()
        .chain(side)
        .map(|(name, value)| (name, bits(value)))
        .collect::<WeightBits>();
    assert_eq!(actual_bits, checkpoint_weights(&captured));
    let ModelArm::Delayed(exported_decoder) = loaded.evaluator().unwrap() else {
        panic!("wrong export arm")
    };
    let emitted = decode_rows(&exported_decoder, &tokens);
    let expected = committed_rows(&case, &captured, &tokens);
    assert!(records_match(&prediction, &tokens, &expected));
    assert!(logits_match(&emitted, &expected));
    reject_missing_or_edited_rows(prediction, &tokens, emitted, &expected);

    trainer.step(&auth, &train, &mut no_cost).unwrap();
    let later = Checkpoint::read(&path).unwrap();
    assert_eq!(later.header.state.step, 2);
    assert_ne!(actual_bits, checkpoint_weights(&later));
    assert!(!logits_match(
        &decode_rows(&exported_decoder, &tokens),
        &committed_rows(&case, &later, &tokens)
    ));
}

fn reject_missing_or_edited_rows(
    mut prediction: Decoded,
    tokens: &[usize],
    mut edited: Vec<Row>,
    expected: &[Row],
) {
    prediction.records.pop();
    assert!(!records_match(&prediction, tokens, expected));
    let winning = winner(&edited[0].logits);
    let other = (winning.0 + 1) % edited[0].logits.len();
    // Keep the winning ID and score, and change one different logit.
    let old = f32::from_bits(edited[0].logits[other]);
    edited[0].logits[other] = (old - 1.0).to_bits();
    assert_eq!(winner(&edited[0].logits), winning);
    assert!(!logits_match(&edited, expected));
}

fn development_input(case: &Case) -> (usize, Vec<usize>) {
    let (index, shard) = case
        .plan
        .input()
        .token_shards
        .iter()
        .enumerate()
        .find(|(_, shard)| shard.partition == crate::manifest::Partition::Development)
        .unwrap();
    let object = case
        .objects
        .iter()
        .find(|object| crate::manifest::sha256(&object.bytes) == shard.sha256)
        .unwrap();
    let ids: Vec<_> = object.bytes[shard.range.start..shard.range.end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_le_bytes(*bytes) as usize)
        .collect();
    assert_eq!(ids, [1, 11, 13]);
    (index, ids)
}

fn checkpoint_weights(frame: &Checkpoint) -> WeightBits {
    let weights: WeightBits =
        frame.tensors.iter().map(|tensor| (tensor.name.clone(), tensor.weight.clone())).collect();
    assert_eq!(weights.len(), frame.tensors.len());
    assert!(!weights.is_empty());
    weights
}

fn bits<const D: usize>(value: Tensor<D>) -> Vec<u32> {
    value.to_data().try_into_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
}

fn from_checkpoint(tensor: &TensorState, device: &Device) -> Tensor<1> {
    let data: Vec<_> = tensor.weight.iter().copied().map(f32::from_bits).collect();
    Tensor::from_data(TensorData::new(data, [tensor.weight.len()]), device)
}

fn committed_rows(case: &Case, frame: &Checkpoint, ids: &[usize]) -> Vec<Row> {
    // Construct the reference directly from the frame tensor inventory, without
    // passing through either the trainer restore path or the arm export reader.
    let device = Device::flex();
    let config = &case.plan.run().arm(case.arm).model;
    let shapes = crate::parameters::shapes(config).unwrap();
    let dense: Values = frame
        .tensors
        .iter()
        .filter(|tensor| shapes.contains_key(&tensor.name))
        .map(|tensor| {
            assert_eq!(tensor.shape, shapes[&tensor.name]);
            (tensor.name.clone(), from_checkpoint(tensor, &device))
        })
        .collect();
    assert_eq!(dense.len(), shapes.len());
    assert_eq!(frame.tensors.len(), dense.len() + 2);
    let selected_tensor = |name: &str, shape: [usize; 2]| {
        let tensor = frame.tensors.iter().find(|tensor| tensor.name == name).unwrap();
        assert_eq!(tensor.shape, shape);
        assert_eq!(tensor.moment_step, frame.header.state.step);
        from_checkpoint(tensor, &device).reshape(shape)
    };
    let model = replace(seeded_model(config, &device, 0).unwrap(), dense).unwrap();
    let maps = FeedbackWeights {
        down: selected_tensor("feedback.down", [config.width, 2]),
        up: selected_tensor("feedback.up", [2, config.width]),
    };
    let decoder = Feedback::new(&model, FeedbackMode::Delayed(maps))
        .unwrap()
        .with_control(FeedbackControl::Inject)
        .unwrap();
    decode_rows(&decoder, ids)
}

fn decode_rows(decoder: &Feedback<'_>, tokens: &[usize]) -> Vec<Row> {
    let mut state = decoder.new_state(0, tokens.len()).unwrap();
    tokens
        .iter()
        .map(|&token| {
            let actual = decoder.step(&mut state, token).unwrap();
            Row { passes: actual.trace.schedule.executed, logits: bits(actual.trace.logits) }
        })
        .collect()
}

fn winner(row: &[u32]) -> (usize, u32) {
    assert!(row.iter().all(|&value| f32::from_bits(value).is_finite()));
    row.iter()
        .copied()
        .enumerate()
        .reduce(|a, b| if f32::from_bits(b.1) > f32::from_bits(a.1) { b } else { a })
        .unwrap()
}

fn records_match(prediction: &Decoded, tokens: &[usize], rows: &[Row]) -> bool {
    if tokens.is_empty() || rows.len() != tokens.len() || prediction.records.len() != tokens.len() {
        return false;
    }
    let final_id = winner(&rows.last().unwrap().logits).0;
    prediction.generated.as_slice() == [final_id]
        && prediction.records.iter().zip(tokens).zip(rows).enumerate().all(
            |(position, ((record, &observed_id), row))| {
                let (next_id, score_bits) = winner(&row.logits);
                record.position == position
                    && record.observed_id == observed_id
                    && record.next_id == next_id
                    && record.score_bits == score_bits
                    && record.logical_passes == row.passes
            },
        )
}

fn logits_match(exported: &[Row], committed: &[Row]) -> bool {
    !committed.is_empty()
        && committed.iter().all(|row| !row.logits.is_empty())
        && exported == committed
}
