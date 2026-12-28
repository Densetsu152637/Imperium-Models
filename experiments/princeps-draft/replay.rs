#[path = "shapes.rs"]
mod shapes;
#[path = "workloads.rs"]
mod workloads;

use std::num::NonZeroUsize;

use burn::tensor::Device;
use serde::Serialize;
use serde_json::{Value, json};

use crate::draft::measurement::{
    Arm, Case, Identity, Outcome, PairError, PairMeasurement, Policy, measure_cancelled_branch,
    measure_pair,
};
use crate::draft::{DecodePath, DraftConfig, DraftHead};
use crate::looped::MiddleWeights;
use crate::verification::{Control, RandomStream, Sampling, Slot, StepWork};

use super::fixture::{A, B, FULL, VOCAB, ZERO, head, mask, model, options, request, serial};
use shapes::{Parameters, Shape};
use workloads::{CASES, TOKENIZER, Workload, decode_bytes};

const POLICY: Policy = Policy { horizon: 3, reject_after: NonZeroUsize::MIN };

fn checksum(value: &impl Serialize) -> String {
    let sum = serde_json::to_vec(value)
        .unwrap()
        .into_iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        });
    format!("{sum:016x}")
}

fn identity(shape: &Shape<'_>, workload: Workload, head: &DraftHead) -> Identity {
    Identity {
        target: shape.name.into(),
        model: serde_json::to_string(shape.model.config()).unwrap(),
        layers: shape.layers.to_string(),
        target_parameters: checksum(&shape.parameters),
        tokenizer: checksum(&TOKENIZER),
        head_parameters: checksum(&Parameters::module(head)),
        workload: workload.name.into(),
    }
}

fn pair(
    shape: &Shape<'_>,
    workload: Workload,
    sampling: Sampling,
    head: &DraftHead,
) -> PairMeasurement {
    let identity = identity(shape, workload, head);
    let control = workload.control();
    let case = Case {
        target: shape.target(),
        identity: &identity,
        request: request(sampling),
        control: &control,
        prompt: workload.prompt,
        output: options(workload.budget, true),
    };
    measure_pair(case, head, POLICY, decode_bytes).unwrap()
}

fn record(shape: &Shape<'_>, kind: &str, receipt: &impl Serialize, report: bool) -> Value {
    let value = json!({
        "schema": "cursus-draft-replay/2",
        "kind": kind,
        "device": "cpu-flex-f32",
        "tokenizer": TOKENIZER,
        "target_parameter_scalars": shape.parameters.scalar_count(),
        "measurement": serde_json::to_value(receipt).unwrap(),
    });
    if report {
        println!("{value}");
    }
    value
}

fn require_observed_shape_costs(name: &str, work: StepWork) {
    assert!(work.completed > 0);
    assert_eq!(work.unknown_calls, 0);
    match name {
        "halting-adaptive" => assert_eq!(work.halting_gates, work.completed),
        "feedback-delayed" => assert!(work.feedback_projections >= work.completed),
        "feedback-correction" => {
            assert_eq!(work.feedback_projections, 2 * work.completed);
            assert_eq!(work.block_tokens, 7 * work.completed);
        }
        "mix-previous-and-current" => {
            assert!(work.extra_qkv_rows > 0);
            assert!(work.mix_blend_ops > 0);
        }
        "mix-gated" => {
            assert!(work.extra_qkv_rows > 0);
            assert!(work.mix_blend_ops > 0);
            assert!(work.mix_gate_mean_ops > 0);
            assert!(work.mix_gate_sigmoids > 0);
        }
        _ => assert!(work.block_tokens >= 3 * work.completed),
    }
}

fn check_pair(
    shape: &Shape<'_>,
    workload: Workload,
    sampling: Sampling,
    device: &Device,
    report: bool,
) -> PairMeasurement {
    let head = head(device, if workload.name == "rejection-heavy" { ZERO } else { FULL });
    let measured = pair(shape, workload, sampling, &head);
    let receipt = record(shape, "paired-request", &measured, report);
    measured.validate().unwrap();
    for arm in measured.arms() {
        require_observed_shape_costs(shape.name, arm.prefill);
        require_observed_shape_costs(shape.name, arm.decode.verification.target);
    }
    if workload.name == "rejection-heavy" && sampling == Sampling::Greedy {
        assert!(
            measured.arms()[2]
                .batches
                .iter()
                .any(|batch| batch.path == DecodePath::RejectionSerial)
        );
    }
    assert_eq!(receipt["measurement"]["arms"].as_array().unwrap().len(), 3);
    assert_eq!(receipt["measurement"]["binding"]["identity"]["target"], shape.name);
    measured
}

fn check_branch_controls(shape: &Shape<'_>, reference: &PairMeasurement, report: bool) {
    let bound = reference.binding();
    let case = Case {
        target: shape.target(),
        identity: &bound.identity,
        request: bound.request,
        control: &bound.control,
        prompt: &bound.prompt,
        output: options(2, false),
    };
    let first = reference.arms()[0].ids[0];
    let cancelled = measure_cancelled_branch(case, &[first]);
    let failed = measure_cancelled_branch(case, &[first, usize::MAX]);
    let failed_prompt = measure_cancelled_branch(Case { prompt: &[A, usize::MAX], ..case }, &[]);

    for (kind, measurement) in [
        ("cancelled-branch", &cancelled),
        ("failed-branch", &failed),
        ("failed-prefill", &failed_prompt),
    ] {
        let value = record(shape, kind, measurement, report);
        assert_eq!(value["measurement"]["binding"]["identity"]["target"], shape.name);
        assert_eq!(
            value["measurement"]["prefill"]["attempted"],
            measurement.receipt().prefill.attempted
        );
        assert_eq!(measurement.binding().identity.target, shape.name);
    }
    let cancelled = cancelled.receipt();
    let failed = failed.receipt();
    let failed_prompt = failed_prompt.receipt();
    assert_eq!(cancelled.outcome, Outcome::Cancelled);
    assert!(matches!(failed.outcome, Outcome::DecodeFailed(_)));
    assert!(matches!(failed_prompt.outcome, Outcome::PrefillFailed(_)));
    assert_eq!(failed_prompt.prefill.attempted, 2);
    assert_eq!(failed_prompt.prefill.completed, 1);
    assert_eq!(failed_prompt.prefill.unknown_calls, 1);
    assert_eq!(failed_prompt.verify.target.attempted, 0);
    assert!(!failed_prompt.rollback_checked);
    assert_eq!(cancelled.staged.as_ref().unwrap().tokens, [first]);
    assert!(failed.staged.is_none());
    assert_eq!((cancelled.verify.examined, failed.verify.examined), (1, 2));
    for measurement in [cancelled.verify, failed.verify] {
        assert_eq!(measurement.target.completed, 1);
        require_observed_shape_costs(shape.name, measurement.target);
    }
    assert!(cancelled.rollback_checked && failed.rollback_checked);
}

fn matrix(report: bool) {
    let device = Device::flex();
    let shared = model(&device, MiddleWeights::Shared);
    let untied = model(&device, MiddleWeights::Untied);
    let shapes = shapes::shapes(&shared, &untied, &device);
    for shape in &shapes {
        let reference = check_pair(shape, CASES[0], Sampling::Greedy, &device, report);
        check_branch_controls(shape, &reference, report);
        for workload in CASES.into_iter().skip(1) {
            check_pair(shape, workload, Sampling::Greedy, &device, report);
        }
        check_pair(
            shape,
            CASES[4],
            Sampling::Serial(RandomStream { seed: 92, counter: 0 }),
            &device,
            report,
        );
    }
    check_internal_failure(&untied, &device, report);
}

#[test]
fn matched_cpu_stages_and_workloads() {
    matrix(false);
}

#[test]
#[ignore = "opt-in CPU measurement and JSONL receipt"]
fn report_cpu_matrix() {
    println!();
    matrix(true);
}

#[test]
fn rejects_missing_duplicate_and_inactive_treatments() {
    let device = Device::flex();
    let shared = model(&device, MiddleWeights::Shared);
    let untied = model(&device, MiddleWeights::Untied);
    let shapes = shapes::shapes(&shared, &untied, &device);
    let valid = head(&device, FULL);
    let mut evidence = pair(&shapes[0], CASES[0], Sampling::Greedy, &valid);
    assert_eq!(evidence.validate(), Ok(()));
    let off = evidence.arms_mut().remove(1);
    assert_eq!(evidence.validate(), Err(PairError::Arms));
    let duplicate = evidence.arms()[1].clone();
    evidence.arms_mut().insert(1, duplicate);
    assert_eq!(evidence.validate(), Err(PairError::Arms));
    evidence.arms_mut()[1] = off;
    evidence.arms_mut()[1].decode.invalid_head = 1;
    assert_eq!(evidence.validate(), Err(PairError::Treatment));

    for broken in [
        head(&device, [f32::NAN; VOCAB]),
        DraftHead::new(DraftConfig { target_width: 1, state_width: 1, vocab: VOCAB }, &device)
            .unwrap(),
    ] {
        let evidence = pair(&shapes[0], CASES[0], Sampling::Greedy, &broken);
        assert_eq!(evidence.arms()[2].outcome, Outcome::Complete);
        assert_eq!(evidence.arms()[2].ids, evidence.arms()[0].ids);
        assert!(evidence.arms()[2].decode.invalid_head > 0);
        assert!(
            evidence.arms()[2]
                .batches
                .iter()
                .all(|batch| batch.path == DecodePath::InvalidHeadSerial)
        );
        assert!(evidence.validate().is_err());
    }
}

#[test]
fn rejects_each_changed_binding_identity() {
    let device = Device::flex();
    let shared = model(&device, MiddleWeights::Shared);
    let untied = model(&device, MiddleWeights::Untied);
    let shapes = shapes::shapes(&shared, &untied, &device);
    let head = head(&device, FULL);
    let mut evidence = pair(&shapes[0], CASES[0], Sampling::Greedy, &head);
    let original = evidence.binding().clone();
    assert_eq!(evidence.validate_against(&original), Ok(()));
    let changes: [fn(&mut Identity); 7] = [
        |id| id.target.push('!'),
        |id: &mut Identity| id.model.push('!'),
        |id: &mut Identity| id.layers.push('!'),
        |id: &mut Identity| id.target_parameters.push('!'),
        |id: &mut Identity| id.tokenizer.push('!'),
        |id: &mut Identity| id.head_parameters.push('!'),
        |id: &mut Identity| id.workload.push('!'),
    ];
    for change in changes {
        let mut changed = original.clone();
        change(&mut changed.identity);
        assert_eq!(evidence.validate_against(&changed), Err(PairError::Identity));
    }
    let mut changed = original.clone();
    changed.request.sampling = Sampling::Serial(RandomStream { seed: 9, counter: 0 });
    assert_eq!(evidence.validate_against(&changed), Err(PairError::Identity));
    changed = original.clone();
    changed.prompt[0] += 1;
    assert_eq!(evidence.validate_against(&changed), Err(PairError::Identity));
    let off = evidence.arms_mut().iter_mut().find(|arm| arm.arm == Arm::HeadOff).unwrap();
    off.head.as_mut().unwrap().parameters.push('!');
    assert_eq!(evidence.validate(), Err(PairError::Identity));
}

#[test]
fn rejects_underreported_draft_corrections_bonus_and_prefill() {
    let device = Device::flex();
    let shared = model(&device, MiddleWeights::Shared);
    let untied = model(&device, MiddleWeights::Untied);
    let shapes = shapes::shapes(&shared, &untied, &device);
    let zero = head(&device, ZERO);
    let mut rejected = pair(&shapes[0], CASES[5], Sampling::Greedy, &zero);
    assert_eq!(rejected.validate(), Ok(()));
    assert!(rejected.arms()[2].decode.corrections > 0);
    rejected.arms_mut()[2].decode.corrections -= 1;
    assert_eq!(rejected.validate(), Err(PairError::Cost));

    let full = head(&device, FULL);
    let mut accepted = pair(&shapes[0], CASES[1], Sampling::Greedy, &full);
    assert_eq!(accepted.validate(), Ok(()));
    assert!(accepted.arms()[2].decode.bonuses > 0);
    assert!(accepted.arms()[2].decode.proposed > 0);
    accepted.arms_mut()[2].decode.bonuses -= 1;
    assert_eq!(accepted.validate(), Err(PairError::Cost));
    accepted.arms_mut()[2].decode.bonuses += 1;
    accepted.arms_mut()[2].decode.proposed -= 1;
    assert_eq!(accepted.validate(), Err(PairError::Cost));
    accepted.arms_mut()[2].decode.proposed += 1;
    accepted.arms_mut()[2].prefill.completed -= 1;
    assert_eq!(accepted.validate(), Err(PairError::Incomplete));
}

#[test]
fn rejects_dropped_active_arm_operations() {
    let device = Device::flex();
    let shared = model(&device, MiddleWeights::Shared);
    let untied = model(&device, MiddleWeights::Untied);
    let shapes = shapes::shapes(&shared, &untied, &device);
    let head = head(&device, FULL);
    type CostControl = (&'static str, fn(&mut StepWork));
    let controls: [CostControl; 3] = [
        ("halting-adaptive", |work| work.halting_gates = 0),
        ("mix-gated", |work| work.extra_qkv_rows = 0),
        ("feedback-correction", |work| work.feedback_projections = 0),
    ];
    for (name, remove) in controls {
        let shape = shapes.iter().find(|shape| shape.name == name).unwrap();
        let mut observed = pair(shape, CASES[0], Sampling::Greedy, &head);
        assert_eq!(observed.validate(), Ok(()));
        require_observed_shape_costs(name, observed.arms()[2].decode.verification.target);
        remove(&mut observed.arms_mut()[2].decode.verification.target);
        assert_eq!(observed.validate(), Err(PairError::Cost));
    }
}

fn check_internal_failure(model: &crate::looped::LoopLm, device: &Device, report: bool) {
    let shape = shapes::failing_feedback(model, device);
    let head = head(device, FULL);
    let identity = identity(&shape, CASES[0], &head);
    let control = Control::new(mask(&[B]), None, None);
    let case = Case {
        target: shape.target(),
        identity: &identity,
        request: request(Sampling::Greedy),
        control: &control,
        prompt: &[A],
        output: options(2, false),
    };
    let measurement = measure_pair(case, &head, POLICY, decode_bytes).unwrap();
    let value = record(&shape, "failed-paired-request", &measurement, report);
    assert_eq!(value["measurement"]["arms"].as_array().unwrap().len(), 3);
    assert_eq!(measurement.validate(), Err(PairError::Incomplete));
    for arm in measurement.arms() {
        assert!(matches!(arm.outcome, Outcome::DecodeFailed(_)));
        assert_eq!(arm.prefill.completed, 1);
        assert_eq!(arm.decode.attempts, 1);
        assert_eq!(arm.decode.failed, 1);
        assert_eq!(arm.decode.committed, 0);
        assert_eq!(arm.decode.verification.target.attempted, 1);
        assert_eq!(arm.decode.verification.target.unknown_calls, 1);
        assert!(arm.ids.is_empty());
    }
}

#[test]
fn sampled_pair_requires_a_committed_draw_with_room_and_budget() {
    let device = Device::flex();
    let shared = model(&device, MiddleWeights::Shared);
    let untied = model(&device, MiddleWeights::Untied);
    let shapes = shapes::shapes(&shared, &untied, &device);
    let shape = &shapes[0];
    let head = head(&device, FULL);
    let workload = CASES[0];
    let identity = identity(shape, workload, &head);
    let control = workload.control();
    let initial = RandomStream { seed: 92, counter: 11 };
    let request = request(Sampling::Serial(initial));
    let case = Case {
        target: shape.target(),
        identity: &identity,
        request,
        control: &control,
        prompt: workload.prompt,
        output: options(1, false),
    };

    for terminal in [
        Case {
            request: crate::verification::Request {
                max_positions: workload.prompt.len(),
                ..request
            },
            ..case
        },
        Case { output: options(0, false), ..case },
    ] {
        let diagnostic = measure_pair(terminal, &head, POLICY, decode_bytes).unwrap();
        assert_eq!(diagnostic.validate(), Err(PairError::Treatment));
        for arm in diagnostic.arms() {
            assert_eq!(arm.outcome, Outcome::Complete);
            assert_eq!(arm.prefill.completed, workload.prompt.len());
            assert_eq!(arm.decode.committed, 0);
            assert_eq!(arm.decode.verification.target.attempted, 0);
            assert!(arm.batches.is_empty());
        }
    }

    let mut oracle =
        Slot::new(case.target, request, Some(control.clone()), workload.prompt).unwrap();
    let expected = serial(&mut oracle, 1);
    assert_eq!(oracle.sampling(), Sampling::Serial(RandomStream { counter: 12, ..initial }));
    let observed = measure_pair(case, &head, POLICY, decode_bytes).unwrap();
    assert_eq!(observed.validate(), Ok(()));
    for arm in observed.arms() {
        assert_eq!(arm.ids, expected.tokens);
        assert_eq!(arm.decode.committed, 1);
        assert_eq!(arm.decode.verification.target.completed, 1);
        assert_eq!(arm.decode.head_scores, 0);
    }
    assert_eq!(observed.arms()[2].batches[0].path, DecodePath::SampledSerial);
}
