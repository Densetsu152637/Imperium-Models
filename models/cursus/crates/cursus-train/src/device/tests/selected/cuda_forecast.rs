use std::{
    fs,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use serde_json::{Value, json};

use super::{Case, connect, draft::TRAIN, no_cost};
use crate::{
    Error, Result,
    admission::Purpose,
    arms::{Control, Mechanism},
    checkpoint::{DraftCheckpoint, ExpectedFrame, LockedJournal},
    device::{
        CheckedSelectedCase, CudaBackendBounds, CudaCapacityAxis, CudaCapacityBytes,
        CudaCapacityPressure, CudaCapacityScenario, FitReply, FitTransport, SelectedCudaForecast,
        SelectedCudaForecastError, VerifiedFit, forecast_selected_cuda,
        receiver::connect_selected_pinned, schedule::ScheduleLimits,
    },
    ledger::evidence::SelectedAttemptLog,
    optional::draft::TrainConfig,
    state::{Observation, ObservationPhase, Operation, StopReason},
    trainer::{RunIo, TestFault, Trainer, accelerator::Tripwire, effects::effects},
};

use super::super::{cpu_only::connected_fixture, signed::AuthorityFixture, support::D4};

const SMALL: TrainConfig =
    TrainConfig { head: cursus_model::draft::DraftConfig { vocab: 16, ..TRAIN.head }, ..TRAIN };

const MINIMAL: ScheduleLimits = ScheduleLimits {
    resumes: 1,
    stages: 1,
    evaluations: 0,
    captures: 0,
    exports: 0,
    failed_steps: 0,
};

fn case(mechanism: Mechanism, control: Option<Control>, steps: u64, tokens: usize) -> Case {
    let mut data = crate::tests::fixtures::fixture();
    data.run["schedule"]["steps"] = json!(steps);
    data.run["max_eval_positions"] = json!(tokens);
    Case::small_from(data, mechanism, control, 17, true, None)
}

fn draft_case(steps: u64, training: Option<TrainConfig>) -> Case {
    let mut data = crate::tests::fixtures::fixture();
    data.run["schedule"]["steps"] = json!(steps);
    Case::small_from(data, Mechanism::DelayedFeedback, None, 17, true, Some(("literal-copy", 1)))
        .with_draft(training)
}

fn prepare(case: &Case, fit: &VerifiedFit) -> Result<CheckedSelectedCase> {
    let grants = [case.grant()];
    CheckedSelectedCase::prepare(&case.plan, case.inputs(), &case.authority(&grants), fit)
}

fn bytes(device: u64, host: u64, storage: u64) -> CudaCapacityBytes {
    CudaCapacityBytes { device, host, storage }
}

fn scenario() -> CudaCapacityScenario {
    let pressure = bytes(1_024, 1_024, 1_024);
    CudaCapacityScenario {
        ceiling: bytes(12_000_000, 12_000_000, 12_000_000),
        available: Some(bytes(12_000_000, 12_000_000, 12_000_000)),
        reserve: bytes(65_536, 65_536, 65_536),
        pressure: Some(CudaCapacityPressure {
            transfers: pressure,
            pinned_buffers: pressure,
            fragmentation: pressure,
            cache_churn: pressure,
            interrupted_writes: pressure,
            harness: pressure,
            workers: Vec::new(),
            simultaneous_workers: 0,
        }),
        backend: Some(CudaBackendBounds {
            residual: bytes(1_048_576, 1_048_576, 0),
            floor: bytes(0, 0, 0),
            requires_spill: false,
        }),
        cumulative_write_limit: Some(96_000_000),
    }
}

#[test]
fn selected_cuda_arm_control_matrix() {
    use Control::{
        ComputeAndDiscard, EarlierInputWeights, FixedSharedMiddle, Identity, NormMatchedShallow,
        WorkMatchedFixedDepth, ZeroInjection,
    };
    use Mechanism::{AdaptiveHalting, DelayedFeedback, DepthMixing, OneCorrection};
    // Independent constants use 8-wide dense tensors, 4 applications, and 16 padded positions.
    // The host column excludes the caller's exact JSON bytes and parser allowance.
    let rows = [
        (
            AdaptiveHalting,
            None,
            [
                2_606_592, 7_525_116, 4_062_480, 25_729_440, 31_401, 157_184, 1_486_336, 83_456,
                84_480,
            ],
        ),
        (
            AdaptiveHalting,
            Some(FixedSharedMiddle),
            [
                2_606_592, 7_525_116, 4_062_480, 25_729_440, 31_401, 157_184, 1_486_336, 83_456,
                84_480,
            ],
        ),
        (
            AdaptiveHalting,
            Some(WorkMatchedFixedDepth),
            [
                2_606_592, 7_525_116, 4_062_480, 25_729_440, 31_401, 157_184, 1_486_336, 83_456,
                84_480,
            ],
        ),
        (
            DelayedFeedback,
            None,
            [
                2_727_424, 7_559_164, 4_088_016, 25_746_464, 23_209, 162_816, 1_607_168, 116_224,
                117_760,
            ],
        ),
        (
            DelayedFeedback,
            Some(NormMatchedShallow),
            [
                2_727_424, 7_559_164, 4_088_016, 25_746_464, 23_209, 162_816, 1_607_168, 116_224,
                117_760,
            ],
        ),
        (
            DelayedFeedback,
            Some(ZeroInjection),
            [
                2_723_328, 7_559_164, 4_088_016, 25_746_464, 23_209, 160_768, 1_603_072, 112_128,
                113_664,
            ],
        ),
        (
            DelayedFeedback,
            Some(ComputeAndDiscard),
            [
                2_723_328, 7_559_164, 4_088_016, 25_746_464, 23_209, 160_768, 1_603_072, 112_128,
                113_664,
            ],
        ),
        (
            OneCorrection,
            None,
            [
                3_710_464, 7_559_164, 4_088_016, 25_746_464, 23_209, 230_400, 2_590_208, 116_224,
                117_760,
            ],
        ),
        (
            OneCorrection,
            Some(NormMatchedShallow),
            [
                3_710_464, 7_559_164, 4_088_016, 25_746_464, 23_209, 230_400, 2_590_208, 116_224,
                117_760,
            ],
        ),
        (
            OneCorrection,
            Some(ZeroInjection),
            [
                3_706_368, 7_559_164, 4_088_016, 25_746_464, 23_209, 228_352, 2_586_112, 112_128,
                113_664,
            ],
        ),
        (
            OneCorrection,
            Some(ComputeAndDiscard),
            [
                3_706_368, 7_559_164, 4_088_016, 25_746_464, 23_209, 228_352, 2_586_112, 112_128,
                113_664,
            ],
        ),
        (
            DepthMixing,
            None,
            [
                1_405_952, 7_553_084, 4_083_456, 25_743_424, 23_209, 242_176, 284_672, 112_640,
                114_176,
            ],
        ),
        (
            DepthMixing,
            Some(Identity),
            [
                1_402_880, 7_553_084, 4_083_456, 25_743_424, 23_209, 241_152, 282_624, 110_592,
                112_128,
            ],
        ),
        (
            DepthMixing,
            Some(EarlierInputWeights),
            [
                1_402_880, 7_553_084, 4_083_456, 25_743_424, 23_209, 241_152, 282_624, 110_592,
                112_128,
            ],
        ),
        (
            DepthMixing,
            Some(ComputeAndDiscard),
            [
                1_402_880, 7_553_084, 4_083_456, 25_743_424, 23_209, 241_152, 282_624, 110_592,
                112_128,
            ],
        ),
    ];
    for (mechanism, control, expected) in rows {
        let case = case(mechanism, control, 1, 8);
        assert_matrix_row(&case, expected);
    }
    assert_matrix_row(
        &draft_case(1, Some(SMALL)),
        [1_356_800, 7_587_395, 4_089_171, 25_747_234, 23_209, 153_088, 155_648, 93_696, 95_232],
    );
    assert_matrix_row(
        &draft_case(1, None),
        [1_332_224, 7_525_116, 4_062_480, 25_729_440, 23_209, 148_992, 151_552, 83_456, 84_480],
    );
}

fn metadata(case: &Case) -> u64 {
    let raw = case.arm_manifest.len()
        + case.arm_spec.len()
        + case.preregistration.len()
        + case.positions.len();
    16 * raw as u64 + 4_096
}

fn assert_matrix_row(case: &Case, expected: [u64; 9]) {
    let schedule = ScheduleLimits { stages: 2, evaluations: 1, captures: 1, exports: 1, ..MINIMAL };
    let fit = connect(&case.issuer_for(u64::MAX, schedule, true)).unwrap();
    let case_checked = prepare(case, &fit).unwrap();
    let report = forecast_selected_cuda(&case_checked, &scenario(), None).unwrap();
    assert_eq!(report.scope.shape, [2, 8]);
    assert_eq!(report.scope.mask.selection, crate::manifest::Selection::All);
    assert_eq!(
        [
            report.required.device,
            report.required.host - metadata(case),
            report.required.storage,
            report.schedule.cumulative_writes,
            report.schedule.planned_journal_bytes,
            report.phases.evaluate.unwrap().device,
            report.phases.backward.device,
            report.phases.capture_or_publish.device,
            report.phases.restore.unwrap().device,
        ],
        expected,
        "matrix byte inventory for {}",
        String::from_utf8_lossy(&case.arm_spec)
    );
    assert!(report.phases.evaluate.is_some() && report.phases.restore.is_some());
    assert_eq!(report.schedule.max_additional_steps, 1);
}

struct CountedTransport {
    fixture: Arc<AuthorityFixture>,
    calls: AtomicUsize,
}

impl FitTransport for CountedTransport {
    fn exchange(&self, request: &[u8]) -> Result<FitReply> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.fixture.exchange(request)
    }
}

#[test]
fn selected_cuda_exact_scope_refuses_changed_inputs_without_effects() {
    let case = case(Mechanism::AdaptiveHalting, None, 1, 8);
    let issuer = case.issuer_for(u64::MAX, MINIMAL, true);
    let transport =
        Arc::new(CountedTransport { fixture: issuer.clone(), calls: AtomicUsize::new(0) });
    let fit = connect_selected_pinned(D4, transport.clone(), issuer.anchor()).unwrap();
    let calls = transport.calls.load(Ordering::Relaxed);
    let tripwire = Tripwire::arm();
    let before = effects();
    let checked = prepare(&case, &fit).unwrap();
    let report: SelectedCudaForecast = forecast_selected_cuda(&checked, &scenario(), None).unwrap();
    assert_eq!(report.scope.run_sha256, case.plan.digest());
    assert!(report.scope.resume_reference_sha256.is_some());
    changed_inputs(&case, &fit);
    assert!(matches!(
        prepare(&case, &connected_fixture()),
        Err(Error::Admission("legacy FIT authority is absent"))
    ));
    assert_eq!(transport.calls.load(Ordering::Relaxed), calls, "forecast contacted FIT transport");
    assert_eq!(tripwire.calls(), 0, "forecast reached an accelerator");
    assert_eq!(effects(), before, "forecast reached model, sample or publication code");
    let calibration =
        crate::parameters::seeded_model_on_device(&case.plan.run().arm(case.arm).model, 17, || {
            Err(Error::Invalid("model factory calibration"))
        });
    assert!(matches!(calibration, Err(Error::Invalid("model factory calibration"))));
    assert_eq!(effects().model_creation, before.model_creation + 1, "model witness calibration");
}

fn changed_inputs(case: &Case, fit: &VerifiedFit) {
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let encode = |bytes: &[u8], key: &str, value: Value| {
        let mut parsed: Value = serde_json::from_slice(bytes).unwrap();
        parsed[key] = value;
        serde_json::to_vec(&parsed).unwrap()
    };
    let sidecar = encode(&case.arm_manifest, "halting_policy_sha256", json!("0".repeat(64)));
    let spec = encode(&case.arm_spec, "control", json!("fixed_shared_middle"));
    let mut positions = case.positions.clone();
    positions.push(b' ');
    for (name, selection) in [
        ("sidecar policy", crate::arms::SelectedInputs { arm_manifest: &sidecar, ..case.inputs() }),
        ("mechanism spec", crate::arms::SelectedInputs { arm_spec: &spec, ..case.inputs() }),
        ("positions", crate::arms::SelectedInputs { positions: &positions, ..case.inputs() }),
    ] {
        assert!(
            matches!(
                CheckedSelectedCase::prepare(&case.plan, selection, &auth, fit),
                Err(Error::Admission("selected metadata differs from independent FIT approval"))
            ),
            "forecast allowed changed {name}"
        );
    }
    let mut source = crate::tests::fixtures::fixture();
    source.run["schedule"]["steps"] = json!(1);
    source.run["arms"][2]["mask"]["selection"] = json!({"only": ["norm.gamma"]});
    let narrowed = Case::small_from(source, Mechanism::AdaptiveHalting, None, 17, true, None);
    assert!(matches!(
        prepare(&narrowed, fit),
        Err(Error::Admission("selected metadata differs from independent FIT approval"))
    ));
    let mut wrong_shape = self::case(Mechanism::AdaptiveHalting, None, 1, 8);
    wrong_shape.shape = [2, 9];
    assert!(matches!(
        prepare(&wrong_shape, &connect(&wrong_shape.issuer()).unwrap()),
        Err(Error::Admission("independent pilot reference differs"))
    ));
    let no_resume = connect(&case.issuer_for(u64::MAX, MINIMAL, false)).unwrap();
    assert!(matches!(
        prepare(case, &no_resume),
        Err(Error::Admission("independent pilot reference differs"))
    ));
}

#[test]
fn selected_cuda_exact_caps_and_unknowns() {
    let case = draft_case(1, Some(SMALL));
    let fit = connect(&case.issuer_for(u64::MAX, MINIMAL, true)).unwrap();
    let checked = prepare(&case, &fit).unwrap();
    let report = forecast_selected_cuda(&checked, &scenario(), None).unwrap();
    assert_eq!(report.required, bytes(1_356_800, 6_715_664 + metadata(&case), 3_798_594));
    assert_eq!(report.schedule.planned_journal_bytes, 14_889);
    assert_eq!(report.schedule.cumulative_writes, 12_873_617);
    assert_eq!(report.schedule.frame_bytes, 290_577);
    signed_caps(report.required, report.schedule.cumulative_writes);
    let draft = report.phases.draft.unwrap();
    assert!(draft.target_replay_macs > 0 && draft.head_forward_macs > 0 && draft.head_scores > 0);
    let m = metadata(&case);
    let pre_reserve_storage = 3_726_914;
    assert_eq!(draft.frozen_target, bytes(76_800, 5_288_159 + m, pre_reserve_storage));
    assert_eq!(draft.replay, bytes(131_072, 5_289_839 + m, pre_reserve_storage));
    assert_eq!(draft.head_backward, bytes(125_440, 5_289_183 + m, pre_reserve_storage));
    assert_eq!(report.phases.capture_or_publish, bytes(93_696, 5_595_408 + m, pre_reserve_storage));
    assert_eq!(report.phases.restore, Some(bytes(95_232, 5_595_408 + m, pre_reserve_storage)));
    let exact = CudaCapacityScenario {
        available: Some(report.required),
        cumulative_write_limit: Some(12_873_617),
        ..scenario()
    };
    assert_eq!(forecast_selected_cuda(&checked, &exact, None).unwrap().headroom, bytes(0, 0, 0));
    for (axis, available, limit) in [
        (
            CudaCapacityAxis::Device,
            bytes(report.required.device - 1, report.required.host, report.required.storage),
            12_873_617,
        ),
        (
            CudaCapacityAxis::Host,
            bytes(report.required.device, report.required.host - 1, report.required.storage),
            12_873_617,
        ),
        (
            CudaCapacityAxis::Storage,
            bytes(report.required.device, report.required.host, report.required.storage - 1),
            12_873_617,
        ),
        (CudaCapacityAxis::CumulativeWrites, report.required, 12_873_616),
    ] {
        let thin = CudaCapacityScenario {
            available: Some(available),
            cumulative_write_limit: Some(limit),
            ..scenario()
        };
        assert!(
            matches!(forecast_selected_cuda(&checked, &thin, None),
            Err(SelectedCudaForecastError::Limit { axis: denied, required, limit, .. })
                if denied == axis && required - limit == 1),
            "one-byte deficit on {axis:?}"
        );
    }
    let mut lowered = scenario();
    lowered.backend.as_mut().unwrap().floor = bytes(3_000_000, 0, 0);
    let pressure = lowered.pressure.as_mut().unwrap();
    pressure.simultaneous_workers = 1;
    pressure.workers.push(bytes(16, 32, 64));
    assert_eq!(
        forecast_selected_cuda(&checked, &lowered, None).unwrap().required,
        bytes(4_120_272, report.required.host + 32, report.required.storage + 64)
    );
    unknowns(&checked);
}

fn unknowns(checked: &CheckedSelectedCase) {
    let mut workers = scenario().pressure.unwrap();
    workers.simultaneous_workers = 1;
    for (thin, expected) in [
        (CudaCapacityScenario { pressure: None, ..scenario() }, "simultaneous pressure is unknown"),
        (
            CudaCapacityScenario { pressure: Some(workers), ..scenario() },
            "simultaneous worker peak is unknown",
        ),
        (CudaCapacityScenario { backend: None, ..scenario() }, "CUDA backend bound is absent"),
        (
            CudaCapacityScenario { reserve: bytes(0, 1, 1), ..scenario() },
            "independent resource reserve is absent",
        ),
        (CudaCapacityScenario { available: None, ..scenario() }, "available capacity is unknown"),
        (
            CudaCapacityScenario { cumulative_write_limit: None, ..scenario() },
            "cumulative write capacity is unknown",
        ),
        (
            CudaCapacityScenario {
                backend: Some(CudaBackendBounds {
                    residual: bytes(u64::MAX, 1, 0),
                    ..scenario().backend.unwrap()
                }),
                ..scenario()
            },
            "simultaneous resource bound overflow",
        ),
    ] {
        assert!(
            matches!(forecast_selected_cuda(checked, &thin, None),
            Err(SelectedCudaForecastError::Invalid(Error::Admission(message))) if message == expected),
            "forecast bound should refuse {expected}"
        );
    }
}

#[test]
fn selected_cuda_journal_edges_use_signed_padding_and_prepared_reservation() {
    let schedule = ScheduleLimits { failed_steps: 2, stages: 2, ..MINIMAL };
    let run = |tokens| {
        let mut data = crate::tests::fixtures::fixture();
        data.run["schedule"]["steps"] = json!(1);
        data.run["max_eval_positions"] = json!(tokens);
        data.run["ceilings"]["fixed_shared_middle"]["device_bytes"] = json!(4_000_000_000u64);
        data.run["ceilings"]["fixed_shared_middle"]["host_bytes"] = json!(4_000_000_000u64);
        let case = Case::small_from(data, Mechanism::AdaptiveHalting, None, 17, true, None);
        let fit = connect(&case.issuer_for(u64::MAX, schedule, true)).unwrap();
        let ample = bytes(4_000_000_000, 4_000_000_000, 12_000_000);
        let scenario =
            CudaCapacityScenario { ceiling: ample, available: Some(ample), ..scenario() };
        forecast_selected_cuda(&prepare(&case, &fit).unwrap(), &scenario, None)
    };
    let low = run(499).unwrap();
    assert_eq!(
        (low.schedule.planned_journal_bytes, low.schedule.max_additional_steps),
        (1_046_569, 1)
    );
    assert!(
        matches!(
            run(500),
            Err(SelectedCudaForecastError::Limit {
                axis: CudaCapacityAxis::Journal,
                required: 1_048_617,
                limit: 1_048_576,
                max_additional_steps: Some(0),
            })
        ),
        "prepared journal crossing at 500 positions"
    );
}

#[test]
fn selected_cuda_settled_small_cpu_frame_reopens_under_fresh_authority() {
    let case = draft_case(1, Some(SMALL));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer_for(u64::MAX, MINIMAL, true)).unwrap();
    let checked = prepare(&case, &fit).unwrap();
    let forecast = forecast_selected_cuda(&checked, &scenario(), None).unwrap();
    assert!(!path.exists());
    assert!(fs::read_dir(dir.path()).unwrap().next().is_none(), "forecast checkpoint effect");
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();
    let frame = DraftCheckpoint::read(&path).unwrap();
    assert_eq!(
        (frame.header.state.step, frame.header.state.cursor, frame.header.state.rng.draws),
        (1, 2, 1)
    );
    assert_eq!(frame.header.selected.as_ref().unwrap().active_steps, 1);
    drop(staged);
    drop(trainer);
    let issuer = case.issuer_for(u64::MAX, MINIMAL, true);
    let fresh = connect(&issuer).unwrap();
    let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fresh, &path).unwrap();
    let loaded = forecast_selected_cuda(&checked, &scenario(), Some(&log)).unwrap();
    assert_eq!(loaded.settled_history_sha256.as_deref(), Some(log.fingerprint()));
    let frame_pin = loaded.settled_frame_sha256.as_deref().unwrap();
    assert_eq!(Some(frame_pin), log.frame_sha256());
    let other = draft_case(1, None);
    let other_fit = connect(&other.issuer_for(u64::MAX, MINIMAL, true)).unwrap();
    assert!(
        matches!(
            forecast_selected_cuda(&prepare(&other, &other_fit).unwrap(), &scenario(), Some(&log)),
            Err(SelectedCudaForecastError::Invalid(Error::Journal(
                "settled history differs from the selected case"
            )))
        ),
        "settled history of another recipe"
    );
    assert_eq!((loaded.schedule.settled_rows, loaded.schedule.max_additional_steps), (3, 0));
    assert_eq!(loaded.schedule.cumulative_writes, forecast.schedule.cumulative_writes);
    let resumed = case.launch(&auth, &fresh, &path, true).unwrap();
    assert_eq!(resumed.state(), &frame.header.state);
    let restores = issuer.restores();
    assert_eq!(restores.len(), 1);
    assert_eq!(restores[0]["frame_sha256"], json!(frame_pin));
    drop(resumed);
    let exhausted =
        SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fresh, &path).unwrap();
    assert!(matches!(
        forecast_selected_cuda(&checked, &scenario(), Some(&exhausted)),
        Err(SelectedCudaForecastError::Invalid(Error::Journal(
            "no committed frame or remaining Resume and Stage slots"
        )))
    ));
    substituted_and_unresolved(&case, &path);
}

fn substituted_and_unresolved(case: &Case, path: &std::path::Path) {
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let selected = case.selected_plan();
    let lock =
        LockedJournal::open(path, &selected, case.arm, case.shape, ExpectedFrame::Any).unwrap();
    let baseline = lock.journal.clone();
    drop(lock);
    let issuer = case.issuer_for(u64::MAX, MINIMAL, true);
    let fit = connect(&issuer).unwrap();
    baseline.save_for_test(path, Some("0".repeat(64))).unwrap();
    assert!(matches!(
        SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, path),
        Err(Error::Journal("checkpoint is substituted or its journal is missing"))
    ));
    baseline.save_for_test(path, None).unwrap();
    let mut lock =
        LockedJournal::open(path, &selected, case.arm, case.shape, ExpectedFrame::Any).unwrap();
    lock.begin(path, Operation::Capture, 3_145_760, 0).unwrap();
    drop(lock);
    assert!(matches!(
        SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, path),
        Err(Error::Journal("an interrupted operation requires an external terminal cost receipt"))
    ));
    assert!(issuer.surveys().is_empty());
}

#[test]
fn selected_cuda_retry_reserves_accumulated_debit_and_restage() {
    let mut source = crate::tests::fixtures::fixture();
    source.run["schedule"]["steps"] = json!(2);
    source.run["arms"][2]["mask"]["selection"] = json!({"only": ["norm.gamma"]});
    let case = Case::small_from(
        source,
        Mechanism::DelayedFeedback,
        None,
        17,
        true,
        Some((&"\0".repeat(128), 2)),
    )
    .with_draft(Some(SMALL));
    let slots = ScheduleLimits { stages: 2, failed_steps: 2, ..MINIMAL };
    let fit = connect(&case.issuer_for(u64::MAX, slots, true)).unwrap();
    let checked = prepare(&case, &fit).unwrap();
    let scene = scenario();
    let fresh = forecast_selected_cuda(&checked, &scene, None).unwrap();
    assert_eq!(
        (
            fresh.scope.accumulation,
            fresh.schedule.step_receipt_units,
            fresh.schedule.planned_journal_bytes,
            fresh.schedule.max_additional_steps
        ),
        (2, 16, 29_737, 2)
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("retry");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let mut trainer = start_with_debit(&case, &auth, &fit, &path);
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();
    let step = trainer.attempts().last().unwrap();
    assert_eq!(step.work.optimizer_states, 1);
    assert_eq!(step.selected_work.as_ref().unwrap().stratum, "\0".repeat(128));
    trainer.fault = Some(TestFault::StageIo);
    assert!(matches!(
        trainer.step(&auth, &staged, &mut no_cost),
        Err(Error::Stop(StopReason::Checkpoint))
    ));
    let failed = trainer.attempts().last().unwrap().clone();
    assert!(!failed.commits_step() && failed.cost.write_debit_bytes > 3_145_760);
    drop(staged);
    drop(trainer);

    let fit = connect(&case.issuer_for(u64::MAX, slots, true)).unwrap();
    let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
    let report = forecast_selected_cuda(&checked, &scene, Some(&log)).unwrap();
    assert_eq!(
        (report.schedule.settled_failed_steps, report.schedule.max_additional_steps),
        (1, 1)
    );
    assert_eq!(report.schedule.cumulative_writes, fresh.schedule.cumulative_writes + 1);
    assert_eq!(
        report.schedule.settled_write_debit,
        2 * 3_145_760 + 1 + 2 * (3_145_760 + fresh.schedule.frame_bytes)
    );
    let thin = CudaCapacityScenario {
        cumulative_write_limit: Some(fresh.schedule.cumulative_writes),
        ..scene
    };
    assert!(matches!(forecast_selected_cuda(&checked, &thin, Some(&log)),
        Err(SelectedCudaForecastError::Limit { axis: CudaCapacityAxis::CumulativeWrites,
            required, limit, max_additional_steps: Some(0) }) if required == limit + 1));
    let mut resumed = case.launch(&auth, &fit, &path, true).unwrap();
    let staged = case.stage(&mut resumed, &auth, Purpose::Train).unwrap();
    resumed.step(&auth, &staged, &mut no_cost).unwrap();
    let retried = resumed.attempts().last().unwrap();
    assert_eq!(retried.samples, failed.samples);
    assert_eq!(resumed.state().step, 2);

    let one_failure =
        connect(&case.issuer_for(u64::MAX, ScheduleLimits { failed_steps: 1, ..slots }, true))
            .unwrap();
    let fit_one = prepare(&case, &one_failure).unwrap();
    assert_eq!(
        forecast_selected_cuda(&fit_one, &scenario(), Some(&log))
            .unwrap()
            .schedule
            .max_additional_steps,
        0
    );
}

fn start_with_debit(
    case: &Case,
    authority: &crate::admission::Authority<'_>,
    fit: &VerifiedFit,
    checkpoint: &std::path::Path,
) -> Trainer {
    let mut observe = |phase| {
        let ssd_write_bytes = if phase == ObservationPhase::Terminal { 2_097_185 } else { 0 };
        Ok(Observation {
            cost: crate::ledger::Cost { ssd_write_bytes, ..Default::default() },
            ..Default::default()
        })
    };
    Trainer::start_selected_cpu(
        &case.plan,
        case.inputs(),
        authority,
        fit,
        RunIo { checkpoint, observe: &mut observe },
        |_| Ok(()),
    )
    .unwrap()
}

#[test]
fn selected_cuda_invalid_trainable_masks_and_unbounded_schedule() {
    for names in [json!([]), json!(["foreign.weight"]), json!(["norm.gamma", "norm.gamma"])] {
        let mut source = crate::tests::fixtures::fixture();
        source.run["arms"][2]["mask"]["selection"] = json!({"only": names});
        assert!(matches!(source.plan(), Err(Error::Invalid("trainable parameter selection"))));
    }
    let case = draft_case(1, None);
    let schedule = ScheduleLimits { stages: u64::MAX, ..MINIMAL };
    let fit = connect(&case.issuer_for(u64::MAX, schedule, true)).unwrap();
    assert!(
        matches!(
            forecast_selected_cuda(&prepare(&case, &fit).unwrap(), &scenario(), None),
            Err(SelectedCudaForecastError::Invalid(Error::Admission("unbounded journal schedule")))
        ),
        "signed slot arithmetic must refuse overflow before iteration"
    );
    evaluation_stage_schedule();
}

fn signed_caps(required: CudaCapacityBytes, writes: u64) {
    let rows = [
        ("device_bytes", CudaCapacityAxis::Device, required.device),
        ("host_bytes", CudaCapacityAxis::Host, required.host),
        ("ssd_bytes", CudaCapacityAxis::Storage, required.storage),
        ("ssd_write_bytes", CudaCapacityAxis::CumulativeWrites, writes),
    ];
    for (field, axis, boundary) in rows {
        for short in 0..=1 {
            let mut source = crate::tests::fixtures::fixture();
            source.run["schedule"]["steps"] = json!(1);
            source.run["ceilings"]["fixed_shared_middle"][field] = json!(boundary - short);
            let case = Case::small_from(
                source,
                Mechanism::DelayedFeedback,
                None,
                17,
                true,
                Some(("literal-copy", 1)),
            )
            .with_draft(Some(SMALL));
            let fit = connect(&case.issuer_for(u64::MAX, MINIMAL, true)).unwrap();
            let checked = prepare(&case, &fit).unwrap();
            let projection = forecast_selected_cuda(&checked, &scenario(), None);
            if short == 0 {
                assert!(projection.is_ok(), "signed equality for {axis:?}: {projection:?}");
            } else {
                assert!(
                    matches!(projection, Err(SelectedCudaForecastError::Limit {
                    axis: denied, required, limit, ..
                }) if axis == denied && required == boundary && limit == boundary - 1),
                    "signed one-byte refusal for {axis:?}"
                );
            }
        }
    }
}

fn evaluation_stage_schedule() {
    let case = draft_case(1, None);
    let schedule = ScheduleLimits { evaluations: 1, ..MINIMAL };
    let fit = connect(&case.issuer_for(u64::MAX, schedule, true)).unwrap();
    assert!(matches!(
        prepare(&case, &fit),
        Err(Error::Admission("selected schedule omits a required staging slot"))
    ));
    let fit = connect(&case.issuer_for(u64::MAX, ScheduleLimits { stages: 2, ..schedule }, true))
        .unwrap();
    let case = prepare(&case, &fit).unwrap();
    assert!(forecast_selected_cuda(&case, &scenario(), None).unwrap().phases.evaluate.is_some());
}

#[test]
fn selected_cuda_shared_loss_retains_each_mixing_document() {
    let modes = [
        None,
        Some(Control::Identity),
        Some(Control::EarlierInputWeights),
        Some(Control::ComputeAndDiscard),
    ];
    for control in modes {
        for split in [false, true] {
            let mut source = crate::tests::fixtures::fixture();
            source.run["schedule"]["steps"] = json!(1);
            let case = Case::small_with_positions(
                source,
                (Mechanism::DepthMixing, control),
                17,
                true,
                None,
                |_, position| {
                    if split {
                        position["segment_starts"] = json!([2]);
                        position["observed"][1] = json!(false);
                    }
                },
            );
            let fit = connect(&case.issuer_for(u64::MAX, MINIMAL, true)).unwrap();
            let report =
                forecast_selected_cuda(&prepare(&case, &fit).unwrap(), &scenario(), None).unwrap();
            assert_eq!(report.scope.shape, [2, 8]);
            let ordinary = if control.is_some() { 282_624 } else { 284_672 };
            assert_eq!(
                report.phases.backward.device,
                ordinary + if split { 196_608 } else { 0 },
                "independent graph and pitch per signed document ({control:?}, split={split})"
            );
        }
    }
}

#[test]
fn selected_cuda_every_deterministic_draw_needs_supervision() {
    // Width two over three lanes: seed 2 starts at ordinal 1; seed 19 starts at
    // ordinal 0 and advances to 1 on its second draw after the first two samples.
    for (seed, steps, accumulation, observed, fits) in [
        (2, 1, 1, [true, false, false], false),
        (19, 1, 1, [true, false, false], true),
        (19, 2, 1, [true, false, false], false),
        (19, 1, 2, [true, false, false], false),
        (17, 1, 1, [false, false, false], false),
        (2, 2, 2, [false, true, true], true),
    ] {
        for draft in [false, true] {
            let mut source = crate::tests::fixtures::fixture();
            source.run["schedule"]["steps"] = json!(steps);
            source.run["accumulation"] = json!(accumulation);
            let case = Case::small_with_positions(
                source,
                (Mechanism::DelayedFeedback, None),
                seed,
                true,
                None,
                |index, position| {
                    for target in position["observed"].as_array_mut().unwrap() {
                        *target = json!(observed[index]);
                    }
                },
            );
            let case = if draft { case.with_draft(Some(SMALL)) } else { case };
            let fit = connect(&case.issuer_for(u64::MAX, MINIMAL, true)).unwrap();
            let forecast =
                forecast_selected_cuda(&prepare(&case, &fit).unwrap(), &scenario(), None);
            if fits {
                assert!(forecast.is_ok(), "mixed supervised seeded batch: {forecast:?}");
            } else {
                assert!(
                    matches!(
                        forecast,
                        Err(SelectedCudaForecastError::Invalid(Error::Admission(
                            "scheduled training batch has no supervised targets"
                        )))
                    ),
                    "empty scheduled batch for seed {seed}, steps {steps}, accumulation {accumulation}"
                );
            }
        }
    }
}

#[test]
fn selected_cuda_export_header_is_independent_of_storage() {
    let mut source = crate::tests::fixtures::fixture();
    source.run["schedule"]["steps"] = json!(1);
    for arm in source.run["arms"].as_array_mut().unwrap() {
        arm["model"]["width"] = json!(3_072);
        arm["model"]["heads"] = json!(48);
        arm["model"]["kv_heads"] = json!(8);
        arm["model"]["head_dim"] = json!(64);
    }
    let ample = 32 * 1024 * 1024 * 1024u64;
    enlarge_budgets(&mut source, ample);
    let mut case = Case::small_from(source, Mechanism::DelayedFeedback, None, 17, true, None);
    let mut spec: Value = serde_json::from_slice(&case.arm_spec).unwrap();
    spec["options"]["bottleneck"] = json!(2_048);
    case.arm_spec = serde_json::to_vec(&spec).unwrap();
    let scene = wide_scenario(ample);
    let no_export = connect(&case.issuer_for(u64::MAX, MINIMAL, true)).unwrap();
    let valid = forecast_selected_cuda(&prepare(&case, &no_export).unwrap(), &scene, None).unwrap();
    assert_eq!(valid.schedule.exports, 0);
    let export =
        connect(&case.issuer_for(u64::MAX, ScheduleLimits { exports: 1, ..MINIMAL }, true))
            .unwrap();
    assert!(matches!(
        forecast_selected_cuda(&prepare(&case, &export).unwrap(), &scene, None),
        Err(SelectedCudaForecastError::Invalid(Error::Invalid("arm export header size")))
    ));
}

#[test]
fn selected_cuda_configured_250m_obeys_the_capacity_decision() {
    let cap = 16 * 1024 * 1024 * 1024u64;
    let scene = wide_scenario(cap);
    for only_norm in [false, true] {
        let mut source = crate::tests::fixtures::fixture();
        configure_one_lane_250m(&mut source);
        enlarge_budgets(&mut source, cap);
        if only_norm {
            source.run["arms"][2]["mask"]["selection"] = json!({"only":["norm.gamma"]});
        }
        let case = Case::small_from(source, Mechanism::DelayedFeedback, None, 17, true, None)
            .with_draft(None);
        let fit = connect(&case.issuer_for(u64::MAX, MINIMAL, true)).unwrap();
        let result = forecast_selected_cuda(&prepare(&case, &fit).unwrap(), &scene, None);
        if only_norm {
            let forecast = result.unwrap();
            assert_eq!(forecast.scope.shape, [1, 512]);
            assert_eq!(forecast.phases.update.device, 3_976_458_240);
            assert!(forecast.headroom.device > 0 && forecast.headroom.host > 0);
        } else {
            assert!(
                matches!(result, Err(SelectedCudaForecastError::Limit {
                axis: CudaCapacityAxis::Device, required: 17_894_795_264, limit, ..
            }) if limit == cap),
                "full F32 CUDA cap decision"
            );
        }
    }
}

fn enlarge_budgets(source: &mut crate::tests::fixtures::Fixture, device: u64) {
    let budgets = source.run["ceilings"].as_object_mut().unwrap();
    for budget in budgets.values_mut() {
        budget["device_bytes"] = json!(device);
        budget["host_bytes"] = json!(64 * 1024 * 1024 * 1024u64);
        budget["ssd_bytes"] = json!(64 * 1024 * 1024 * 1024u64);
        budget["ssd_write_bytes"] = json!(96 * 1024 * 1024 * 1024u64);
    }
}

fn wide_scenario(device: u64) -> CudaCapacityScenario {
    let cap = bytes(device, 64 * 1024 * 1024 * 1024, 64 * 1024 * 1024 * 1024);
    CudaCapacityScenario {
        ceiling: cap,
        available: Some(cap),
        cumulative_write_limit: Some(96 * 1024 * 1024 * 1024),
        ..scenario()
    }
}

fn configure_one_lane_250m(source: &mut crate::tests::fixtures::Fixture) {
    use crate::admission::test_evidence_digest as digest;
    source.run["schedule"]["steps"] = json!(1);
    source.run["max_eval_positions"] = json!(512);
    let synthetic_tokenizer = "e".repeat(64);
    source.input["tokenizer"]["vocab"] = json!(32_000);
    source.input["tokenizer"]["sha256"] = json!(synthetic_tokenizer);
    source.run["tokenizer"] = source.input["tokenizer"].clone();
    for (index, token) in
        source.input["token_shards"].as_array_mut().unwrap().iter_mut().enumerate()
    {
        token["tokenizer_sha256"] = json!(synthetic_tokenizer);
        if index != 0 {
            token["partition"] = json!("development");
        }
    }
    let mut ids = [Vec::new(), Vec::new()];
    for (index, record) in
        source.input["record_shards"].as_array_mut().unwrap().iter_mut().enumerate()
    {
        if index != 0 {
            record["partition"] = json!("development");
        }
        ids[usize::from(index != 0)]
            .extend(record["record_ids"].as_array().unwrap().iter().cloned());
    }
    let train = digest(&ids[0]).unwrap();
    let dev = digest(&ids[1]).unwrap();
    source.input["partitions"] = json!([{"partition":"train","sha256":train},
        {"partition":"development","sha256":dev}]);
    source.receipt["splits"] = json!({"training":train,"development":dev});
    let mut receipt_body = source.receipt.clone();
    receipt_body.as_object_mut().unwrap().remove("receipt");
    let evidence = digest(&receipt_body).unwrap();
    source.receipt["receipt"] = json!(evidence);
    let input =
        crate::manifest::InputManifest::parse(&serde_json::to_vec(&source.input).unwrap()).unwrap();
    source.checked_input_sha256 =
        digest(&json!({"evidence_sha256":evidence,"input":input})).unwrap();
    for (index, arm) in source.run["arms"].as_array_mut().unwrap().iter_mut().enumerate() {
        let model = &mut arm["model"];
        for (key, value) in [
            ("vocab", 32_000),
            ("width", 1_536),
            ("heads", 24),
            ("kv_heads", 8),
            ("head_dim", 64),
            ("ff", 13_056),
            ("middle_passes", if index == 0 { 1 } else { 4 }),
        ] {
            model[key] = json!(value);
        }
        model["window"] = Value::Null;
    }
}
