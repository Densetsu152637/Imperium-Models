use std::num::NonZeroUsize;

use burn::{
    module::Module,
    tensor::{Device, Tensor},
};
use cursus_model::{
    draft::measurement::{Binding, Case, Identity, Outcome, Policy},
    draft::{Auxiliary, TrainingBatch as DraftBatch, training_loss},
    looped::TrainingLane,
    verification::{Control, Request, Sampling, Slot, Target, Verify},
};

use super::*;
use crate::optional::fixture::{
    REJECT, TOP, VOCAB, WIDTH, fixed_head, head_derivative, head_parameter, mask, model, values,
};

mod sidecar;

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

fn all_parameters(model: LoopLm) -> MatchedTrainer {
    MatchedTrainer::new(model, Selection::All).unwrap()
}

fn head(config: TrainConfig, device: &Device) -> DraftTrial {
    let mut trial = DraftTrial::new(config, device).unwrap();
    trial.head = fixed_head(trial.head);
    trial
}

#[test]
fn standalone_draft_config_requires_a_restorable_frame_bound() {
    let near = TrainConfig {
        head: DraftConfig { target_width: 1021, state_width: 512, vocab: 32_000 },
        ..CONFIG
    };
    assert!(near.validate().is_ok());
    let oversized = TrainConfig { head: DraftConfig { target_width: 1024, ..near.head }, ..near };
    assert!(matches!(oversized.validate(), Err(Error::Invalid("draft frame size exceeds bound"))));
}

#[test]
fn recurrent_draft_velocity_survives_an_isolated_update() {
    let device = Device::flex().autodiff();
    let mut target = all_parameters(model(&device));
    let mut trial = head(CONFIG, &device);
    let recurrent = [TrainingLane::single(&[16, TOP, REJECT], &[true, true])];
    checked_step(&mut target, &[&recurrent], &mut trial).unwrap();
    let token = bits(values(trial.velocity["token.weight"].clone()));
    let transition = bits(values(trial.velocity["recurrent.weight"].clone()));
    let isolated = [TrainingLane::single(&[16, TOP, REJECT], &[true, false])];
    checked_step(&mut target, &[&isolated], &mut trial).unwrap();
    assert_eq!(bits(values(trial.velocity["token.weight"].clone())), token);
    assert_eq!(bits(values(trial.velocity["recurrent.weight"].clone())), transition);
    let artifact = trial.sidecar(BASELINE).unwrap();
    let progress =
        inspect_frame(&artifact, &crate::manifest::sha256(&artifact), BASELINE, CONFIG).unwrap();
    assert_eq!(progress, DraftProgress { updates: 2, labels: 4, recurrent: true });
}

#[test]
fn selected_draft_checks_unpadded_supervision_in_both_treatments() {
    let invalid = [TrainingLane::single(&[16, TOP, 1], &[true, false])];
    assert!(matches!(
        DraftAccumulator::check_declared_documents(&invalid),
        Err(Error::Admission("selected draft supervision requires unpadded documents")),
    ));
    let inert_padding =
        [TrainingLane { tokens: &[1, 16, TOP], observed: &[false, true], segment_starts: &[1] }];
    DraftAccumulator::check_declared_documents(&inert_padding).unwrap();
}

#[test]
fn draft_head_train_resume_remove() {
    let device = Device::flex().autodiff();
    let start = model(&device);
    let mut off = all_parameters(start.clone());
    let mut on = all_parameters(start);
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

    let mut resumed = sidecar::resume_on_disk(&device, &trial);
    // Run both from the same target and identical target optimizer boundary. This isolates head
    // resume and ensures its independent optimizer history is necessary for the next update.
    let optimizer = on.optimizer.clone();
    let mut replay =
        MatchedTrainer { model: on.model().clone(), optimizer, selection: Selection::All };
    on.step(target_step(), &step, Some(&mut trial), &mut DraftWork::default()).unwrap();
    replay.step(target_step(), &step, Some(&mut resumed), &mut DraftWork::default()).unwrap();
    assert_eq!(trial.progress(), (2, 10));
    same_draft(&trial, &resumed);
    same_target(&on, &replay);
    let (published, digest) = sidecar::reload_published(&device, &resumed);
    same_draft(&resumed, &published);
    let ids = check_decode(on.model(), &published, digest);
    drop(published);
    drop(resumed);
    assert_eq!(ids, serial_ids(on.model()));
}

fn bits(value: Vec<f32>) -> Vec<u32> {
    value.into_iter().map(f32::to_bits).collect()
}

fn same_draft(left: &DraftTrial, right: &DraftTrial) {
    assert_eq!(left.config, right.config);
    assert_eq!(left.progress(), right.progress());
    for name in ["input.weight", "output.weight", "token.weight", "recurrent.weight"] {
        assert_eq!(
            bits(head_parameter(left.head(), name)),
            bits(head_parameter(right.head(), name)),
            "{name}"
        );
    }
    assert_eq!(left.velocity.keys().collect::<Vec<_>>(), right.velocity.keys().collect::<Vec<_>>());
    for (name, value) in &left.velocity {
        assert_eq!(
            bits(values(value.clone())),
            bits(values(right.velocity[name].clone())),
            "{name}"
        );
    }
}

fn same_target(off: &MatchedTrainer, on: &MatchedTrainer) {
    let left = crate::parameters::weights(off.model()).unwrap();
    let right = crate::parameters::weights(on.model()).unwrap();
    assert_eq!(left.keys().collect::<Vec<_>>(), right.keys().collect::<Vec<_>>());
    for (name, weight) in left {
        assert_eq!(bits(values(weight)), bits(values(right[&name].clone())), "{name}");
    }
    assert_eq!(off.optimizer.keys().collect::<Vec<_>>(), on.optimizer.keys().collect::<Vec<_>>());
    for (name, a) in &off.optimizer {
        let b = &on.optimizer[name];
        assert_eq!(a.time, b.time);
        assert_eq!(bits(values(a.first.clone())), bits(values(b.first.clone())));
        assert_eq!(bits(values(a.second.clone())), bits(values(b.second.clone())));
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

fn check_decode(model: &LoopLm, trial: &DraftTrial, head_artifact: String) -> Vec<usize> {
    let model = model.clone().no_grad();
    let (request, control, output) = controls();
    let target = Target::Loop { model: &model, schedule: model.config().full_schedule() };
    let identity = Identity {
        target: "test-target".into(),
        model: "test-looped".into(),
        layers: "full".into(),
        target_parameters: "test-target-update".into(),
        tokenizer: "test-literal-ids".into(),
        head_parameters: head_artifact,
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
    let observed =
        decode::measure(case, trial, policy, |ids| Some(ids.iter().map(|&id| id as u8).collect()))
            .unwrap();
    let matched = observed.validate(&expected, policy).unwrap();
    let mut wrong_identity = expected.identity.clone();
    wrong_identity.head_parameters = "other-file".into();
    let wrong_case = Case { identity: &wrong_identity, ..case };
    assert!(decode::measure(wrong_case, trial, policy, |_| panic!("misbound head ran")).is_err());
    let wrong_horizon = Policy { horizon: 3, ..policy };
    let wrong_threshold = Policy { reject_after: NonZeroUsize::new(2).unwrap(), ..policy };
    assert!(observed.validate(&expected, wrong_horizon).is_err());
    assert!(observed.validate(&expected, wrong_threshold).is_err());
    check_failed_receipt(case, trial, policy, &expected);
    assert_eq!(matched.pair.arms()[0].ids, [TOP; 3]);
    assert_eq!(matched.pair.arms()[1].ids, [TOP; 3]);
    assert_eq!(matched.pair.arms()[2].ids, [TOP; 3]);
    let rejected = &matched.batches[2][0];
    assert_eq!(rejected.accepted_prefix, 1);
    assert_eq!(rejected.first_rejection, Some(2));
    assert_eq!(rejected.correction, Some(TOP));
    assert_eq!(rejected.proposals, 2);
    assert_eq!(matched.replay[2].prefill.completed, 1);
    assert_eq!(matched.replay[2].committed.target.completed, 3);
    assert_eq!(matched.replay[2].reference_continuation.target.attempted, 1);
    assert_eq!(matched.replay[2].candidate_continuation.target.attempted, 1);
    matched.pair.arms()[2].ids.clone()
}

fn check_failed_receipt(case: Case<'_>, trial: &DraftTrial, policy: Policy, expected: &Binding) {
    let failed = decode::measure(case, trial, policy, |_| None).unwrap();
    assert!(failed.validate(expected, policy).is_err());
    let attempted = &failed.evidence().arms()[2];
    assert_eq!(attempted.outcome, Outcome::TokenizerFailed);
    assert_eq!(attempted.decode.accepted, 2);
    assert_eq!(attempted.batches[0].batch.accepted, 1);
    assert_eq!(attempted.decode.corrections, 1);
    assert_eq!(attempted.decode.proposed, 3);
    assert_eq!(attempted.replay.committed.target.completed, 3);
    assert_eq!(attempted.replay.reference_continuation.target.completed, 1);
    assert_eq!(attempted.replay.candidate_continuation.target.completed, 1);
}

#[test]
fn auxiliary_masks() {
    let device = Device::flex().autodiff();
    let target = model(&device);
    let mut actual = all_parameters(target.clone());
    let mut off = all_parameters(target.clone());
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
    check_target_subset(&device, &target);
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
    let mut update = all_parameters(target.clone());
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
    same_target(&update, &MatchedTrainer { model, optimizer, selection: Selection::All });
}

fn check_target_subset(device: &Device, target: &LoopLm) {
    let selected = Selection::Only(vec!["emb.weight".into()]);
    let missing = Selection::Only(vec!["unknown.weight".into()]);
    let duplicate = Selection::Only(vec!["emb.weight".into(), "emb.weight".into()]);
    let empty = Selection::Only(Vec::new());
    for bad in [&missing, &duplicate, &empty] {
        assert!(MatchedTrainer::new(target.clone(), (*bad).clone()).is_err());
    }
    let mut trainer = MatchedTrainer::new(target.clone(), selected.clone()).unwrap();
    let mut trial = head(CONFIG, device);
    let batch = [TrainingLane::single(&[16, TOP, REJECT], &[true, true])];
    let batches = &[batch.as_slice()];
    let encoded = layout_bytes(batches);
    let layout =
        TrainingLayout::parse(&encoded, &crate::manifest::sha256(&encoded), BASELINE).unwrap();
    let tokens = batch_ids(batches);
    let step = layout.bind(&views(&tokens)).unwrap();
    trainer
        .step(
            TargetStep { selection: &selected, ..target_step() },
            &step,
            Some(&mut trial),
            &mut DraftWork::default(),
        )
        .unwrap();
    assert_eq!(trainer.optimizer.keys().map(String::as_str).collect::<Vec<_>>(), ["emb.weight"]);
    let snapshot = MatchedTrainer {
        model: trainer.model.clone(),
        optimizer: trainer.optimizer.clone(),
        selection: selected,
    };
    let blob = trial.sidecar(BASELINE).unwrap();
    let pinned = crate::manifest::sha256(&blob);
    let head_before = DraftTrial::resume(&blob, &pinned, BASELINE, CONFIG, device).unwrap();
    let different = Selection::Only(vec!["norm.gamma".into()]);
    for rejected in [&missing, &empty, &different] {
        let mut work = DraftWork::default();
        assert!(
            trainer
                .step(
                    TargetStep { selection: rejected, ..target_step() },
                    &step,
                    Some(&mut trial),
                    &mut work
                )
                .is_err()
        );
        assert_eq!(work, DraftWork::default());
        same_target(&snapshot, &trainer);
        same_draft(&head_before, &trial);
    }
}

fn check_inactive_position(device: &Device, target: LoopLm) {
    let mut first = head(CONFIG, device);
    let mut second = head(CONFIG, device);
    let mut lhs = all_parameters(target.clone());
    let mut rhs = all_parameters(target);
    let a = [TrainingLane::single(&[16, TOP, 22], &[true, false])];
    let b = [TrainingLane::single(&[16, TOP, 23], &[true, false])];
    checked_step(&mut lhs, &[&a], &mut first).unwrap();
    checked_step(&mut rhs, &[&b], &mut second).unwrap();
    same_draft(&first, &second);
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
