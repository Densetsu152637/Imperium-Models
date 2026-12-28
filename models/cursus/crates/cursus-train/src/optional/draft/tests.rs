use std::num::NonZeroUsize;

use burn::tensor::{Device, Tensor};
use cursus_model::{
    draft::measurement::{Binding, Case, Identity, Policy},
    draft::{Auxiliary, TrainingBatch as DraftBatch, training_loss},
    looped::TrainingLane,
    verification::{Control, Request, Sampling, Slot, Target, Verify},
};

use super::*;
use crate::optional::fixture::{
    REJECT, TOP, VOCAB, WIDTH, fixed_head, head_derivative, head_parameter, mask, model, values,
};

const CONFIG: TrainConfig = TrainConfig {
    head: DraftConfig { target_width: WIDTH, state_width: WIDTH, vocab: VOCAB },
    horizon: 2,
    weight: 0.8,
    learning_rate: 0.005,
    momentum: 0.4,
};
const BASELINE: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const ADAM: Adam = Adam { beta1: 0.8, beta2: 0.95, epsilon: 0.001 };

fn target_step() -> TargetStep<'static> {
    TargetStep { adam: ADAM, learning_rate: 0.002, selection: &Selection::All }
}

fn head(config: TrainConfig, device: &Device) -> DraftTrial {
    let mut trial = DraftTrial::new(config, device).unwrap();
    trial.head = fixed_head(trial.head);
    trial
}

#[test]
fn draft_head_train_resume_remove() {
    let device = Device::flex().autodiff();
    let start = model(&device);
    let mut off = MatchedTrainer::new(start.clone());
    let mut on = MatchedTrainer::new(start);
    let mut trial = head(CONFIG, &device);
    let initial = head_parameter(trial.head(), "output.weight");
    let lanes = [TrainingLane::single(&[16, TOP, REJECT, TOP], &[true, true, true])];
    let batches = &[lanes.as_slice()];
    let encoded = layout_bytes(batches);
    let layout =
        TrainingLayout::parse(&encoded, &crate::manifest::sha256(&encoded), BASELINE).unwrap();
    let tokens = batch_ids(batches);
    let step = layout.bind(&views(&tokens)).unwrap();
    let mut off_work = DraftWork::default();
    let mut on_work = DraftWork::default();
    let ordinary = off.step(target_step(), &step, None, &mut off_work).unwrap();
    let auxiliary = on.step(target_step(), &step, Some(&mut trial), &mut on_work).unwrap();
    assert_eq!(off_work, DraftWork::default());
    assert_eq!(ordinary.target_tokens, 3);
    assert_eq!(auxiliary.auxiliary_targets, 5);
    assert!(on_work.target_replay_macs > 0);
    assert!(on_work.head_forward_macs > 0);
    assert_eq!(trial.progress(), (1, 5));
    assert_ne!(initial, head_parameter(trial.head(), "output.weight"));
    same_target(&off, &on);

    let mut resumed = resume_on_disk(&device, &trial);
    // Run both from the same target and identical target optimizer boundary. This isolates head
    // resume and ensures its independent optimizer history is necessary for the next update.
    let optimizer = on.optimizer.clone();
    let mut replay = MatchedTrainer { model: on.model().clone(), optimizer };
    on.step(target_step(), &step, Some(&mut trial), &mut DraftWork::default()).unwrap();
    replay.step(target_step(), &step, Some(&mut resumed), &mut DraftWork::default()).unwrap();
    assert_eq!(trial.progress(), (2, 10));
    assert_eq!(trial.sidecar(BASELINE).unwrap(), resumed.sidecar(BASELINE).unwrap());
    same_target(&on, &replay);
    let ids = check_decode(on.model(), &resumed);
    drop(resumed);
    assert_eq!(ids, serial_ids(on.model()));
}

fn resume_on_disk(device: &Device, trial: &DraftTrial) -> DraftTrial {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("head.sidecar");
    trial.save_sidecar(&path, BASELINE).unwrap();
    assert!(trial.save_sidecar(&path, BASELINE).is_err());
    let blob = std::fs::read(&path).unwrap();
    let different = &"f".repeat(64);
    assert!(DraftTrial::resume(&blob, different, CONFIG, device).is_err());
    assert!(
        DraftTrial::resume(&blob, BASELINE, TrainConfig { horizon: 1, ..CONFIG }, device).is_err()
    );
    let mut damaged = blob.clone();
    let last_payload = damaged.len() - 33;
    damaged[last_payload] ^= 1;
    assert!(DraftTrial::resume(&damaged, BASELINE, CONFIG, device).is_err());
    DraftTrial::resume(&blob, BASELINE, CONFIG, device).unwrap()
}

fn same_target(off: &MatchedTrainer, on: &MatchedTrainer) {
    let left = crate::parameters::weights(off.model()).unwrap();
    let right = crate::parameters::weights(on.model()).unwrap();
    assert_eq!(left.keys().collect::<Vec<_>>(), right.keys().collect::<Vec<_>>());
    for (name, weight) in left {
        assert_eq!(values(weight), values(right[&name].clone()), "{name}");
        let a = &off.optimizer[&name];
        let b = &on.optimizer[&name];
        assert_eq!(a.time, b.time);
        assert_eq!(values(a.first.clone()), values(b.first.clone()));
        assert_eq!(values(a.second.clone()), values(b.second.clone()));
    }
}

fn controls() -> (Request, Control, Verify) {
    let request = Request { id: 51, max_positions: 8, draft_limit: 3, sampling: Sampling::Greedy };
    let mut control = Control::new(mask(&[TOP]), None, None);
    // The first proposal must be accepted. At the second the target prefers TOP
    // while the fixed head favors REJECT. The serial continuation remains available.
    control.set_mask(2, mask(&[TOP, REJECT])).unwrap();
    let output = Verify { budget: 3, bonus: false };
    (request, control, output)
}

fn serial_ids(model: &LoopLm) -> Vec<usize> {
    let (request, control, output) = controls();
    let target = Target::Loop { model, schedule: model.config().full_schedule() };
    let mut slot = Slot::new(target, request, Some(control), &[16]).unwrap();
    let mut inference = decode::DecodeArm::Serial.start().unwrap();
    let mut ledger = decode::DecodeLedger::default();
    let mut ids = Vec::new();
    for _ in 0..output.budget {
        ids.extend(ledger.step(&mut slot, &mut inference, output).unwrap().batch.tokens);
    }
    assert_eq!(ledger.work.head_scores, 0);
    ids
}

fn check_decode(model: &LoopLm, trial: &DraftTrial) -> Vec<usize> {
    let model = model.clone().no_grad();
    let (request, control, output) = controls();
    let target = Target::Loop { model: &model, schedule: model.config().full_schedule() };
    let identity = Identity {
        target: "test-target".into(),
        model: "test-looped".into(),
        layers: "full".into(),
        target_parameters: "test-target-update".into(),
        tokenizer: "test-literal-ids".into(),
        head_parameters: crate::manifest::sha256(&trial.head().save_weights().unwrap().tensors),
        workload: "test-shared-prompt".into(),
    };
    let expected = Binding { identity, request, control, prompt: vec![16], output };
    let case = Case {
        target,
        identity: &expected.identity,
        request,
        control: &expected.control,
        prompt: &expected.prompt,
        output,
    };
    let policy = Policy { horizon: 2, reject_after: NonZeroUsize::MIN };
    let matched = decode::measure(case, trial, policy, &expected, |ids| {
        Some(ids.iter().map(|&id| id as u8).collect())
    })
    .unwrap();
    decode::validate_pair(&matched.pair, &expected, policy).unwrap();
    let wrong_horizon = Policy { horizon: 3, ..policy };
    let wrong_threshold = Policy { reject_after: NonZeroUsize::new(2).unwrap(), ..policy };
    assert!(decode::validate_pair(&matched.pair, &expected, wrong_horizon).is_err());
    assert!(decode::validate_pair(&matched.pair, &expected, wrong_threshold).is_err());
    assert_eq!(matched.pair.arms()[0].ids, [TOP; 3]);
    assert_eq!(matched.pair.arms()[1].ids, [TOP; 3]);
    assert_eq!(matched.pair.arms()[2].ids, [TOP; 3]);
    let rejected = &matched.batches[2][0];
    assert_eq!(rejected.accepted_prefix, 1);
    assert_eq!(rejected.first_rejection, Some(2));
    assert_eq!(rejected.correction, Some(TOP));
    assert_eq!(rejected.proposals, 2);
    assert_eq!(matched.replay[2].prefill_rows, 1);
    assert_eq!(matched.replay[2].committed_rows, 3);
    assert_eq!(matched.replay[2].continuation_rows, 2);
    matched.pair.arms()[2].ids.clone()
}

#[test]
fn auxiliary_masks() {
    let device = Device::flex().autodiff();
    let target = model(&device);
    let mut actual = MatchedTrainer::new(target.clone());
    let mut off = MatchedTrainer::new(target.clone());
    let mut trial = head(CONFIG, &device);
    let mut work = DraftWork::default();
    let left = [16, TOP, REJECT, 17, 18, 19, 22, 23];
    let right = [16, REJECT, 24];
    let last = [TOP, 22, 23];
    let first = [
        TrainingLane {
            tokens: &left,
            observed: &[true, true, false, true, false, true, true],
            segment_starts: &[3],
        },
        TrainingLane::single(&right, &[true, false]),
    ];
    let second = [TrainingLane::single(&last, &[false, true])];
    let batches = &[first.as_slice(), second.as_slice()];
    let encoded = layout_bytes(batches);
    let layout =
        TrainingLayout::parse(&encoded, &crate::manifest::sha256(&encoded), BASELINE).unwrap();
    let tokens = batch_ids(batches);
    let step = layout.bind(&views(&tokens)).unwrap();
    reject_changed_layout(&encoded, &layout, &tokens);
    let groups = [
        (&left[..3], &[false, true, true][..]),
        (&left[3..], &[false, true, false, true, true][..]),
        (&right[..], &[false, true, false][..]),
        (&last[..], &[false, false, true][..]),
    ];
    let (expected_loss, expected_output) = explicit_update(&target, &trial, &groups);
    let observed = actual.step(target_step(), &step, Some(&mut trial), &mut work).unwrap();
    let baseline = off.step(target_step(), &step, None, &mut DraftWork::default()).unwrap();
    assert_eq!(observed.target_tokens, 7);
    assert_eq!(baseline.target_tokens, observed.target_tokens);
    assert_eq!(work.head_starts, 7);
    assert_eq!(work.head_scores, 9);
    assert_eq!(work.head_transitions, 7);
    assert_eq!(observed.auxiliary_targets, 9);
    assert!((work.loss_sum - expected_loss).abs() < 1e-4);
    let output = head_parameter(trial.head(), "output.weight");
    for (actual, expected) in output.iter().zip(expected_output) {
        assert!((actual - expected).abs() < 1e-6, "head weights {actual} vs {expected}");
    }
    same_target(&off, &actual);
    check_gradient_masks(&device, &target);
    check_inactive_position(&device, target);
}

fn explicit_update(
    target: &LoopLm,
    trial: &DraftTrial,
    groups: &[(&[usize], &[bool])],
) -> (f64, Vec<f32>) {
    let mut total: Option<Tensor<1>> = None;
    let mut counts = Vec::new();
    for &(ids, eligible) in groups {
        let hidden = target.forward(ids).unwrap().hidden.detach();
        let zero = Tensor::zeros([1], &hidden.device());
        let mut boundary = vec![false; ids.len()];
        boundary[0] = true;
        let result = training_loss(
            zero,
            Auxiliary::Enabled { head: trial.head(), horizon: 2, weight: 1.0 },
            DraftBatch {
                hidden: &hidden,
                ids,
                context_allowed: &vec![true; ids.len()],
                eligible,
                document_starts: &boundary,
            },
        )
        .unwrap();
        counts.push(result.labels);
        let sum = result.auxiliary.unwrap() * result.labels as f64;
        total = Some(match total {
            Some(previous) => previous + sum,
            None => sum,
        });
    }
    assert_eq!(counts, [3, 4, 1, 1]);
    let total = total.unwrap();
    let sum = f64::from(total.clone().into_scalar::<f32>());
    let gradients = total.backward();
    let derivative = head_derivative(trial.head(), "output.weight", &gradients);
    let expected = head_parameter(trial.head(), "output.weight")
        .into_iter()
        .zip(derivative)
        .map(|(weight, grad)| {
            let step = f64::from(grad) * CONFIG.weight * CONFIG.learning_rate / 9.0;
            (f64::from(weight) - step) as f32
        })
        .collect();
    (sum, expected)
}
fn check_gradient_masks(device: &Device, target: &LoopLm) {
    // Even with the longer configured horizon, the isolated labels leave recurrent weights
    // and the token table inactive. A first-step token need not be teacher-forced again.
    let mut trial = head(CONFIG, device);
    let token_before = head_parameter(trial.head(), "token.weight");
    let recurrent_before = head_parameter(trial.head(), "recurrent.weight");
    let output_before = head_parameter(trial.head(), "output.weight");
    let mut update = MatchedTrainer::new(target.clone());
    let isolated = [TrainingLane {
        tokens: &[16, TOP, 17, REJECT, 1],
        observed: &[true, false, true, false],
        segment_starts: &[2],
    }];
    checked_step(&mut update, &[&isolated], &mut trial).unwrap();
    assert_eq!(token_before, head_parameter(trial.head(), "token.weight"));
    assert_eq!(recurrent_before, head_parameter(trial.head(), "recurrent.weight"));
    assert_ne!(output_before, head_parameter(trial.head(), "output.weight"));
    assert_eq!(
        trial.velocity.keys().map(String::as_str).collect::<Vec<_>>(),
        ["input.weight", "output.weight"]
    );

    // The existing optimizer still owns the entire disabled target step.
    let batch = TrainingBatch::new(target.config(), &isolated).unwrap();
    let mut ordinary = Accumulated::default();
    ordinary.add(target, &batch).unwrap();
    let settings = target_step();
    let (model, optimizer, _) = apply(
        target,
        &Optimizer::new(),
        ordinary,
        settings.adam,
        settings.learning_rate,
        settings.selection,
    )
    .unwrap();
    same_target(&update, &MatchedTrainer { model, optimizer });
}

fn check_inactive_position(device: &Device, target: LoopLm) {
    let mut first = head(CONFIG, device);
    let mut second = head(CONFIG, device);
    let mut lhs = MatchedTrainer::new(target.clone());
    let mut rhs = MatchedTrainer::new(target);
    let a = [TrainingLane::single(&[16, TOP, 22], &[true, false])];
    let b = [TrainingLane::single(&[16, TOP, 23], &[true, false])];
    checked_step(&mut lhs, &[&a], &mut first).unwrap();
    checked_step(&mut rhs, &[&b], &mut second).unwrap();
    assert_eq!(first.sidecar(BASELINE).unwrap(), second.sidecar(BASELINE).unwrap());
    let bad =
        [TrainingLane { tokens: &[16, TOP, 22], observed: &[true, true], segment_starts: &[2] }];
    assert!(checked_step(&mut lhs, &[&bad], &mut first).is_err());
    assert_eq!(first.progress(), (1, 1));
}

fn checked_step(
    trainer: &mut MatchedTrainer,
    batches: &[&[TrainingLane<'_>]],
    trial: &mut DraftTrial,
) -> Result<Work> {
    let bytes = layout_bytes(batches);
    let layout = TrainingLayout::parse(&bytes, &crate::manifest::sha256(&bytes), BASELINE)?;
    let ids = batch_ids(batches);
    let step = layout.bind(&views(&ids))?;
    trainer.step(target_step(), &step, Some(trial), &mut DraftWork::default())
}

fn layout_bytes(batches: &[&[TrainingLane<'_>]]) -> Vec<u8> {
    use serde_json::{Value, json};
    let layout: Vec<Vec<Value>> = batches
        .iter()
        .map(|&lanes| {
            lanes
                .iter()
                .map(|lane| {
                    json!({
                        "ids_sha256": lane_digest(lane.tokens).unwrap(),
                        "observed": lane.observed,
                        "segment_starts": lane.segment_starts,
                    })
                })
                .collect()
        })
        .collect();
    serde_json::to_vec(&json!({
        "version": 1, "input_sha256": BASELINE, "microbatches": layout,
    }))
    .unwrap()
}

fn batch_ids<'a>(batches: &[&[TrainingLane<'a>]]) -> Vec<Vec<&'a [usize]>> {
    batches.iter().map(|lanes| lanes.iter().map(|lane| lane.tokens).collect()).collect()
}

fn views<'a, 'b>(batches: &'b [Vec<&'a [usize]>]) -> Vec<&'b [&'a [usize]]> {
    batches.iter().map(Vec::as_slice).collect()
}

fn reject_changed_layout(encoded: &[u8], layout: &TrainingLayout, ids: &[Vec<&[usize]>]) {
    use serde_json::{Value, json};
    let mut changed: Value = serde_json::from_slice(encoded).unwrap();
    changed["microbatches"][0][0]["segment_starts"] = json!([]);
    let changed_bytes = serde_json::to_vec(&changed).unwrap();
    assert!(TrainingLayout::parse(&changed_bytes, layout.digest(), BASELINE).is_err());
    changed["microbatches"][0][0]["segment_starts"] = json!([3]);
    changed["microbatches"][0][0]["observed"][0] = json!(false);
    let changed_bytes = serde_json::to_vec(&changed).unwrap();
    assert!(TrainingLayout::parse(&changed_bytes, layout.digest(), BASELINE).is_err());

    let replacement = [16, TOP, 22];
    let mut changed_ids = ids.to_vec();
    changed_ids[0][1] = &replacement;
    assert!(layout.bind(&views(&changed_ids)).is_err());
}
