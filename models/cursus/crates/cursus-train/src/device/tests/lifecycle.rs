use std::{cell::Cell, path::Path};

use serde_json::{Value, json};

use crate::{
    Error, Result,
    admission::Purpose,
    ledger::evidence::AttemptLog,
    manifest::sha256,
    state::StopReason,
    trainer::{RunIo, Trainer},
};

use super::{
    super::{
        Backend, FitRoute, ProbePhase, ProbeShape, TrialPlan,
        resources::{Bytes, Workload},
    },
    support::{
        ARM, D5, TRAIN, data, exported, install, monitor, no_cost, open, pin, policy, reference,
        seal, steps, with_plan,
    },
};

const SMALL: ProbeShape = ProbeShape { batch: 1, tokens: 8 };
const NEXT: ProbeShape = ProbeShape { batch: 1, tokens: 16 };

#[test]
fn warmup_failure_stays_poisoned() {
    let model = cursus_model::looped::LoopConfig {
        vocab: 32_000,
        width: 1536,
        heads: 24,
        kv_heads: 8,
        head_dim: 64,
        ff: 13_056,
        middle_passes: 4,
        middle_weights: cursus_model::looped::MiddleWeights::Shared,
        window: None,
        rope_base: 10_000_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-5,
    };
    let arm = crate::manifest::Arm {
        id: ARM,
        model,
        mask: crate::manifest::WeightMask {
            version: 1,
            selection: crate::manifest::Selection::All,
        },
    };
    let short = crate::ledger::MemoryLedger::calculate(&arm, 1, 512).unwrap();
    assert_eq!(short.device_peak, 22_864_664_672);
    let warmup = crate::ledger::MemoryLedger::calculate(&arm, 1, 4_096).unwrap();
    assert_eq!(warmup.device_peak, 56_820_967_424);
    assert!(warmup.device_peak > 16 * 1024 * 1024 * 1024);

    let mut fixture = data();
    let route = FitRoute::DenseProbe;
    let refs = steps(&fixture, route, &[SMALL], &Workload::Dense);
    let bytes = install(&mut fixture, &refs);
    let sim = monitor();
    let fit = seal(policy(&sim, bytes.clone(), Workload::Dense));
    sim.edit(|events| events.faults = Some(StopReason::DeviceLost));
    with_plan(&fixture, |plan, auth| {
        let run = |fit: &_, shape| {
            let mut series = TrialPlan::new(route, vec![shape]).unwrap();
            let result = series.probe(plan, auth, ARM, Backend::Cuda, fit, shape);
            (result, series)
        };
        let (failed, recorded) = run(&fit, SMALL);
        assert!(matches!(failed, Err(Error::Stop(StopReason::DeviceLost))));
        assert!(recorded.verdicts()[0].warmup.is_some());
        assert!(recorded.verdicts()[0].measured.is_none());
        assert!(matches!(run(&fit, SMALL).0, Err(Error::Stop(StopReason::DeviceLost))));
        assert_eq!(sim.edit(|events| events.phases.clone()), vec![ProbePhase::Warmup]);

        sim.recover();
        let fresh = seal(policy(&sim, bytes.clone(), Workload::Dense));
        assert!(matches!(
            run(&fresh, SMALL).0,
            Err(Error::Admission("failed shape or consumed invocation"))
        ));
        assert_eq!(sim.edit(|events| events.phases.len()), 1);
    });
    let refs = steps(&fixture, route, &[NEXT], &Workload::Dense);
    let bytes = install(&mut fixture, &refs);
    let fit = seal(policy(&sim, bytes, Workload::Dense));
    with_plan(&fixture, |plan, auth| {
        let mut distinct = TrialPlan::new(route, vec![NEXT]).unwrap();
        distinct.probe(plan, auth, ARM, Backend::Cuda, &fit, NEXT).unwrap();
        assert_eq!(
            sim.edit(|events| events.phases.clone()),
            vec![ProbePhase::Warmup, ProbePhase::Warmup, ProbePhase::Measured]
        );
    });
}

#[test]
fn ordered_fit_trials() {
    let mut fixture = data();
    let route = FitRoute::DenseProbe;
    let shapes = [SMALL, NEXT];
    let refs = steps(&fixture, route, &shapes, &Workload::Dense);
    let bytes = install(&mut fixture, &refs);
    let sim = monitor();
    let fit = seal(policy(&sim, bytes, Workload::Dense));
    with_plan(&fixture, |plan, auth| {
        let mut skipped = TrialPlan::new(route, shapes.to_vec()).unwrap();
        assert!(skipped.probe(plan, auth, ARM, Backend::Cuda, &fit, NEXT).is_err());
        assert!(skipped.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL).is_err());
        let mut repurposed = TrialPlan::new(FitRoute::SparseProbe, shapes.to_vec()).unwrap();
        assert!(repurposed.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL).is_err());
        let mut changed = TrialPlan::new(route, vec![NEXT]).unwrap();
        assert!(changed.probe(plan, auth, ARM, Backend::Cuda, &fit, NEXT).is_err());
        assert!(sim.edit(|events| events.phases.is_empty()));

        let mut ordered = TrialPlan::new(route, shapes.to_vec()).unwrap();
        for shape in shapes {
            ordered.probe(plan, auth, ARM, Backend::Cuda, &fit, shape).unwrap();
        }
        assert_eq!(
            sim.edit(|events| events.phases.clone()),
            vec![
                ProbePhase::Warmup,
                ProbePhase::Measured,
                ProbePhase::Warmup,
                ProbePhase::Measured
            ]
        );
        assert!(ordered.verdicts().iter().all(|verdict| verdict.allowed));
        assert!(ordered.probe(plan, auth, ARM, Backend::Cuda, &fit, NEXT).is_err());
        let mut repeated = TrialPlan::new(route, shapes.to_vec()).unwrap();
        assert!(repeated.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL).is_err());
        assert_eq!(sim.edit(|events| events.phases.len()), 4);
    });
}

#[test]
fn one_use_fit_binding() {
    let mut fixture = data();
    let expected =
        reference(&fixture, FitRoute::Train, Backend::Cpu, TRAIN, false, &Workload::Dense);
    let bytes = install(&mut fixture, std::slice::from_ref(&expected));
    let sim = monitor();
    let fit = seal(policy(&sim, bytes, Workload::Dense));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("binding");
    with_plan(&fixture, |plan, auth| {
        assert!(open(plan, auth, &fit, &path, false).is_ok());
        let historical = sim.edit(|events| events.last.clone().unwrap());
        assert_eq!(historical.reference, expected.verify(&expected).unwrap());
        sim.edit(|events| events.replay = true);
        let refused = open(plan, auth, &fit, &path, false);
        assert!(matches!(
            refused,
            Err(Error::Admission("fit permit is stale or refers to another invocation"))
        ));
        sim.edit(|events| {
            assert_eq!(events.allocations, 1);
            assert_eq!(events.last.as_ref(), Some(&historical));
            assert_ne!(events.audit.last().unwrap().invocation, historical.invocation);
        });
        assert_eq!(historical.reference, expected.verify(&expected).unwrap());
        assert!(expected.verify(&expected).is_ok());
    });
}

#[test]
fn trainer_fit_boundaries() {
    let mut fixture = data();
    let launch = reference(&fixture, FitRoute::Train, Backend::Cpu, TRAIN, false, &Workload::Dense);
    let resume = resume_reference(&launch);
    let bytes = install(&mut fixture, &[launch, resume]);
    let sim = monitor();
    let fit = seal(policy(&sim, bytes, Workload::Dense));
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("trainer");
    with_plan(&fixture, |plan, auth| {
        let faults: [fn(&mut super::super::policy::Live); 9] = [
            |live| live.clocks = None,
            |live| live.clocks = Some([0, 1]),
            |live| live.available = None,
            |live| live.monitored = false,
            |live| live.observed_unix = 6,
            |live| live.exclusive = false,
            |live| live.observed = None,
            |live| live.observed = Some(Bytes { device: u64::MAX, host: 0, storage: 0 }),
            |live| live.required_spill = true,
        ];
        let healthy = sim.edit(|events| events.live.clone());
        for inject in faults {
            sim.edit(|events| inject(&mut events.live));
            assert!(open(plan, auth, &fit, &file, false).is_err());
            sim.edit(|events| events.live = healthy.clone());
        }
        assert_eq!(sim.edit(|events| events.allocations), 0);
        let mut trainer = open(plan, auth, &fit, &file, false).unwrap();
        // The fixture's raw payloads define the expected opens independently of plan staging.
        let [first, second, third, _development] = fixture.objects.as_slice() else {
            panic!("expected three training objects followed by one development object");
        };
        let expected_opens = [first, second, third].map(|bytes| (sha256(bytes), bytes.len()));
        let mut opens = Vec::new();
        let read = |digest: &str, length| {
            opens.push((digest.to_owned(), length));
            fixture.read(digest, length)
        };
        let shards = trainer.stage(auth, Purpose::Train, read, &mut no_cost).unwrap();
        assert_eq!(opens, expected_opens, "training shard opens in fixture order");
        let log = AttemptLog::read(plan, auth, ARM, [TRAIN.batch, TRAIN.tokens], &file).unwrap();
        let stage = log.records().last().unwrap();
        assert_eq!(stage.operation, crate::state::Operation::Stage);
        assert_eq!(stage.cost.input_read_bytes, 48);
        assert_eq!(stage.cost.staged_bytes, 48);
        trainer.step(auth, &shards, &mut no_cost).unwrap();
        assert_eq!(trainer.state().step, 1);
        sim.edit(|events| events.live.observed_unix = 4);
        auth.now.set(8);
        assert!(open(plan, auth, &fit, &file, true).is_err());
        auth.now.set(5);
        sim.edit(|events| events.live.observed_unix = 5);
        let mut resumed = open(plan, auth, &fit, &file, true).unwrap();
        assert_eq!(resumed.state().step, 1);
        auth.withdrew.set(true);
        assert!(resumed.step(auth, &shards, &mut |_| panic!("ran after withdrawal")).is_err());
        assert_eq!(resumed.state().step, 1);
        assert!(resumed.model().is_err());
        assert_eq!(sim.edit(|events| events.allocations), 2);
    });
}

#[test]
fn pressure_interrupts_increase() {
    let mut fixture = data();
    let route = FitRoute::DenseProbe;
    let shapes = [SMALL, NEXT];
    let refs = steps(&fixture, route, &shapes, &Workload::Dense);
    let bytes = install(&mut fixture, &refs);
    let sim = monitor();
    let fit = seal(policy(&sim, bytes, Workload::Dense));
    with_plan(&fixture, |plan, auth| {
        let mut ordered = TrialPlan::new(route, shapes.to_vec()).unwrap();
        ordered.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL).unwrap();
        sim.edit(|events| events.after_warmup = Some(Bytes::default()));
        assert!(ordered.probe(plan, auth, ARM, Backend::Cuda, &fit, NEXT).is_err());
        assert!(ordered.verdicts()[1].measured.is_none());
        assert_eq!(sim.edit(|events| events.phases.len()), 3);
    });
}

#[test]
fn clock_crosses_live_boundary() {
    use super::super::FitBoundary;
    let mut fixture = data();
    let launch = reference(&fixture, FitRoute::Train, Backend::Cpu, TRAIN, false, &Workload::Dense);
    let bytes = install(&mut fixture, &[launch]);
    let dir = tempfile::tempdir().unwrap();
    with_plan(&fixture, |plan, auth| {
        let sim = monitor();
        let fit = seal(policy(&sim, bytes.clone(), Workload::Dense));
        sim.edit(|events| {
            events.crossing = Some((FitBoundary::Allocation, auth.now.clone(), 24, true))
        });
        let denied = open(plan, auth, &fit, &dir.path().join("alloc"), false);
        assert!(matches!(denied, Err(Error::Admission("fit window, clock or grants changed"))));
        assert_eq!(sim.edit(|events| events.allocations), 0);
        for (index, boundary) in
            [FitBoundary::Sample, FitBoundary::Update { step: 1 }, FitBoundary::Publication]
                .into_iter()
                .enumerate()
        {
            auth.now.set(5);
            let sim = monitor();
            let fit = seal(policy(&sim, bytes.clone(), Workload::Dense));
            // A fresh observation produced during a survey is valid at the post-survey time.
            sim.edit(|events| {
                events.crossing = Some((FitBoundary::Allocation, auth.now.clone(), 6, true))
            });
            let path = dir.path().join(format!("cross-{index}"));
            let mut trainer = open(plan, auth, &fit, &path, false).unwrap();
            let staged = trainer
                .stage(auth, Purpose::Train, |digest, len| fixture.read(digest, len), &mut no_cost)
                .unwrap();
            sim.edit(|events| events.crossing = Some((boundary, auth.now.clone(), 24, true)));
            if boundary == FitBoundary::Sample {
                let calls = Cell::new(0);
                let result = trainer
                    .read_sample(auth, Purpose::Train, &staged, 0, |_| calls.set(calls.get() + 1));
                assert!(result.is_err());
                assert_eq!(calls.get(), 0);
            } else {
                assert!(trainer.step(auth, &staged, &mut no_cost).is_err());
                if matches!(boundary, FitBoundary::Update { .. }) {
                    assert!(trainer.attempts().last().unwrap().samples.is_empty());
                }
            }
            assert_eq!(trainer.state().step, 0);
            assert!(!path.exists(), "{boundary:?}");
        }
    });
}

#[test]
fn loss_before_allocation() {
    use super::super::FitBoundary;
    let mut fixture = data();
    let launch = reference(&fixture, FitRoute::Train, Backend::Cpu, TRAIN, false, &Workload::Dense);
    let bytes = install(&mut fixture, &[launch]);
    let sim = monitor();
    let fit = seal(policy(&sim, bytes.clone(), Workload::Dense));
    sim.edit(|events| events.loss_at = Some(FitBoundary::Allocation));
    let dir = tempfile::tempdir().unwrap();
    with_plan(&fixture, |plan, auth| {
        let refused = open(plan, auth, &fit, &dir.path().join("lost"), false);
        assert!(matches!(refused, Err(Error::Stop(StopReason::DeviceLost))));
        let fresh = seal(policy(&sim, bytes, Workload::Dense));
        let retried = open(plan, auth, &fresh, &dir.path().join("fresh"), false);
        assert!(matches!(retried, Err(Error::Stop(StopReason::DeviceLost))));
        assert_eq!(sim.edit(|events| events.allocations), 0);
    });
}

#[test]
fn series_scope_and_deadline() {
    let mut fixture = data();
    let route = FitRoute::DenseProbe;
    let shapes = [SMALL, NEXT];
    let refs = steps(&fixture, route, &shapes, &Workload::Dense);
    let bytes = install(&mut fixture, &refs);
    with_plan(&fixture, |plan, auth| {
        let sim = monitor();
        let fit = seal(policy(&sim, bytes.clone(), Workload::Dense));
        let mut series = TrialPlan::new(route, shapes.to_vec()).unwrap();
        series.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL).unwrap();
        let crossed = series.probe(
            plan,
            auth,
            crate::manifest::ArmId::UntiedEqualWeights,
            Backend::Cuda,
            &fit,
            NEXT,
        );
        assert!(matches!(
            crossed,
            Err(Error::Admission("probe series cannot change its run, arm or backend"))
        ));
        assert_eq!(sim.edit(|events| events.phases.len()), 2);

        let sim = monitor();
        sim.edit(|events| events.warmup_ms = plan.run().budget(ARM).wall_ms);
        let fit = seal(policy(&sim, bytes.clone(), Workload::Dense));
        let mut series = TrialPlan::new(route, shapes.to_vec()).unwrap();
        let stopped = series.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL);
        assert!(matches!(stopped, Err(Error::Stop(StopReason::Wall))));
        assert!(series.verdicts()[0].measured.is_none());
        assert_eq!(sim.edit(|events| events.phases.clone()), vec![ProbePhase::Warmup]);
    });
    let incomplete =
        json!({"device_peak":1,"host_peak":1,"storage_peak":1,"elapsed_ms":1,"spilled":false});
    assert!(serde_json::from_value::<super::super::ProbeObservation>(incomplete).is_err());
}

#[test]
fn lease_caps_both_probe_phases() {
    let mut fixture = data();
    let route = FitRoute::DenseProbe;
    let refs = steps(&fixture, route, &[SMALL], &Workload::Dense);
    let bytes = install(&mut fixture, &refs);
    with_plan(&fixture, |plan, auth| {
        auth.now.set(23);
        for (warmup_ms, wire_cap_ms, allowed) in
            [(1_001, None, false), (1_000, None, false), (1, None, true), (101, Some(100), false)]
        {
            let sim = monitor();
            sim.edit(|events| {
                events.live.observed_unix = 23;
                events.warmup_ms = warmup_ms;
                events.wire_cap_ms = wire_cap_ms;
            });
            let fit = seal(policy(&sim, bytes.clone(), Workload::Dense));
            let mut series = TrialPlan::new(route, vec![SMALL]).unwrap();
            let result = series.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL);
            assert_eq!(result.is_ok(), allowed, "{warmup_ms} ms");
            let verdict = &series.verdicts()[0];
            assert_eq!(verdict.warmup.unwrap().elapsed_ms, warmup_ms);
            assert_eq!(verdict.warmup_limit_ms, Some(wire_cap_ms.unwrap_or(1_000)));
            assert_eq!(verdict.measured.is_some(), allowed);
            assert_eq!(sim.edit(|events| events.phases.len()), if allowed { 2 } else { 1 });
            if !allowed {
                assert!(matches!(result, Err(Error::Stop(StopReason::Wall))));
            }
        }
    });
}

#[test]
fn measured_phase_failure_preserves_probe_receipt_and_refuses_completion() {
    assert_measured_phase_refusal(super::support::MeasuredFault::AboveLimit, 101);
}

#[test]
fn measured_phase_timeout_preserves_in_limit_receipt_and_refuses_completion() {
    assert_measured_phase_refusal(super::support::MeasuredFault::TimedOut, 1);
}

fn assert_measured_phase_refusal(fault: super::support::MeasuredFault, elapsed_ms: u64) {
    let mut fixture = data();
    let route = FitRoute::DenseProbe;
    let refs = steps(&fixture, route, &[SMALL], &Workload::Dense);
    let bytes = install(&mut fixture, &refs);
    with_plan(&fixture, |plan, auth| {
        let sim = monitor();
        sim.edit(|events| {
            events.measured_fault = Some(fault);
            events.wire_cap_ms = Some(1_000);
        });
        let fit = seal(policy(&sim, bytes, Workload::Dense));
        let mut series = TrialPlan::new(route, vec![SMALL]).unwrap();
        let refused = series.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL);
        assert!(matches!(refused, Err(Error::Stop(StopReason::Wall))), "{fault:?}");
        let verdict = &series.verdicts()[0];
        assert_eq!(verdict.warmup_limit_ms, Some(1_000));
        assert_eq!(verdict.warmup.unwrap().elapsed_ms, 1);
        assert_eq!(verdict.measured_limit_ms, Some(100));
        assert_eq!(verdict.measured.unwrap().elapsed_ms, elapsed_ms);
        assert_eq!(sim.completed_probes(), 0);
        assert_eq!(
            sim.edit(|events| events.phases.clone()),
            vec![ProbePhase::Warmup, ProbePhase::Measured]
        );
        assert!(!verdict.allowed);
    });
}

#[test]
fn late_device_loss_upgrades_a_stopped_session() {
    use crate::{
        accounting::Cost,
        trainer::{Observation, ObservationPhase},
    };
    let mut fixture = data();
    let launch = reference(&fixture, FitRoute::Train, Backend::Cpu, TRAIN, false, &Workload::Dense);
    let bytes = install(&mut fixture, &[launch]);
    with_plan(&fixture, |plan, auth| {
        let directory = tempfile::tempdir().unwrap();
        for simultaneous in [false, true] {
            let sim = monitor();
            let fit = seal(policy(&sim, bytes.clone(), Workload::Dense));
            let path = directory.path().join(format!("lost-{simultaneous}"));
            let mut trainer = open(plan, auth, &fit, &path, false).unwrap();
            let shards = trainer
                .stage(auth, Purpose::Train, |digest, len| fixture.read(digest, len), &mut no_cost)
                .unwrap();
            let result = trainer.step(auth, &shards, &mut |phase| {
                let terminal = phase == ObservationPhase::Terminal;
                Ok(Observation {
                    stop: Some(if terminal || simultaneous {
                        StopReason::DeviceLost
                    } else {
                        StopReason::Cancelled
                    }),
                    host_bytes: if simultaneous { u64::MAX } else { 0 },
                    cost: Cost {
                        spend_microusd: if terminal { 14 } else { 0 },
                        wall_ms: if simultaneous { 10_001 } else { 0 },
                        ..Cost::default()
                    },
                    ..Observation::default()
                })
            });
            assert!(matches!(result, Err(Error::Stop(StopReason::DeviceLost))));
            assert_eq!(StopReason::DeviceLost.exit_code(), 88);
            assert_eq!(trainer.attempts().last().unwrap().reason, Some(StopReason::DeviceLost));
            assert_eq!(trainer.attempts().last().unwrap().cost.spend_microusd, 14);
            assert!(!path.exists());
            assert_eq!(trainer.state().step, 0);
            assert_eq!(
                sim.edit(|events| events.failure_signals.clone()),
                if simultaneous { vec![true] } else { vec![false, true] }
            );
            let fresh = seal(policy(&sim, bytes.clone(), Workload::Dense));
            assert!(matches!(
                open(plan, auth, &fresh, &path, false),
                Err(Error::Stop(StopReason::DeviceLost))
            ));
            assert_eq!(sim.edit(|events| events.allocations), 1);
        }
    });
}

type Reference = super::super::reference::Reference;

fn resume_reference(launch: &Reference) -> Reference {
    Reference { resume: true, ..launch.clone() }
}

#[test]
fn dense_reference_substitution() {
    let mut fixture = data();
    let start = reference(&fixture, FitRoute::Train, Backend::Cpu, TRAIN, false, &Workload::Dense);
    let resume = resume_reference(&start);
    let directory = tempfile::tempdir().unwrap();
    let approved_path = directory.path().join("reference");
    let denied_path = directory.path().join("denied");
    positive_train_cases(&mut fixture, &start, &resume, &approved_path);
    deny_mutations(&mut fixture, &start, &denied_path);
    deny_mutations(&mut fixture, &resume, &denied_path);
    replay_probe_cases();
    println!("{}", json!({"version":1,"record":"princeps_fit_replay_complete"}));
}

fn material(fixture: &crate::tests::fixtures::Fixture) {
    println!(
        "{}",
        json!({"version":1,"record":"princeps_fit_material",
            "input_manifest":fixture.input, "evidence_receipt":fixture.receipt,
            "trainer_grant":serde_json::from_slice::<Value>(&fixture.grant_bytes()).unwrap()
        })
    );
}

fn presented(fixture: &crate::tests::fixtures::Fixture, reference_set: &Value) -> Value {
    json!({
        "run_manifest": serde_json::from_slice::<Value>(&fixture.run_bytes()).unwrap(),
        "approved_reference_wire": serde_json::to_string(reference_set).unwrap(),
    })
}

fn positive_train_cases(
    fixture: &mut crate::tests::fixtures::Fixture,
    start: &Reference,
    resume: &Reference,
    file: &Path,
) {
    let refs = json!({"version":1,"cases":[start,resume]});
    let approved = serde_json::to_vec(&refs).unwrap();
    pin(fixture, &approved);
    material(fixture);
    let sim = monitor();
    let fit = seal(policy(&sim, approved, Workload::Dense));
    with_plan(fixture, |plan, auth| {
        let launch = open(plan, auth, &fit, file, false);
        sim.edit(|events| {
            assert_eq!(events.allocations, 1);
            exported(
                "matched_reference",
                "launch",
                presented(fixture, &refs),
                &launch,
                &events.audit,
                json!({"allocations":events.allocations,"probes":events.phases.len(),
                    "input_opens":0,"updates":0}),
            );
        });
        let mut trainer = launch.unwrap();
        let opens = Cell::new(0);
        let staged = trainer
            .stage(
                auth,
                Purpose::Train,
                |digest, size| {
                    opens.set(opens.get() + 1);
                    fixture.read(digest, size)
                },
                &mut no_cost,
            )
            .unwrap();
        trainer.step(auth, &staged, &mut no_cost).unwrap();
        assert_eq!(trainer.state().step, 1);
        let resumed = open(plan, auth, &fit, file, true);
        assert_eq!(resumed.as_ref().unwrap().state().step, 1);
        sim.edit(|events| {
            assert_eq!(events.allocations, 2);
            exported("matched_reference", "resume", presented(fixture, &refs), &resumed,
                &events.audit[1..], json!({"allocations":events.allocations,"probes":events.phases.len(),
                    "input_opens":opens.get(),"updates":trainer.state().step, "counts":"cumulative"}));
        });
    });
}

fn deny_mutations(
    fixture: &mut crate::tests::fixtures::Fixture,
    candidate: &Reference,
    file: &Path,
) {
    let boundary = if candidate.resume { "resume" } else { "launch" };
    for (field, changed) in mutations(candidate) {
        let refs = json!({"version":1,"cases":[changed]});
        let bytes = serde_json::to_vec(&refs).unwrap();
        pin(fixture, &bytes);
        let sim = monitor();
        let fit = seal(policy(&sim, bytes, Workload::Dense));
        with_plan(fixture, |plan, auth| {
            let input_opens = Cell::new(0);
            let updates = Cell::new(0);
            let starting_polls = Cell::new(0);
            let ledger_writes = Cell::new(0);
            let mut observer = |phase| {
                starting_polls.set(starting_polls.get() + 1);
                no_cost(phase)
            };
            let io = RunIo { checkpoint: file, observe: &mut observer };
            let ledger = |_: &crate::ledger::MemoryLedger| {
                ledger_writes.set(ledger_writes.get() + 1);
                Ok(())
            };
            let opened = if candidate.resume {
                Trainer::resume_cpu(plan, auth, ARM, &fit, io, ledger)
            } else {
                Trainer::start_cpu(plan, auth, ARM, &fit, io, ledger)
            };
            let result = opened.and_then(|mut trainer| {
                let staged = trainer.stage(
                    auth,
                    Purpose::Train,
                    |digest, size| {
                        input_opens.set(input_opens.get() + 1);
                        fixture.read(digest, size)
                    },
                    &mut no_cost,
                )?;
                trainer.step(auth, &staged, &mut no_cost)?;
                updates.set(trainer.state().step);
                Ok(())
            });
            assert_rejected(&result, &field);
            assert_eq!(
                (input_opens.get(), updates.get(), starting_polls.get(), ledger_writes.get()),
                (0, 0, 0, 0),
                "{field}"
            );
            sim.edit(|events| {
                assert_eq!(events.allocations, 0, "{field}");
                assert!(events.phases.is_empty(), "{field}");
                assert_eq!(events.audit.len(), 1, "{field}");
                assert!(!events.audit[0].allowed, "{field}");
                exported(
                    &field,
                    boundary,
                    presented(fixture, &refs),
                    &result,
                    &events.audit,
                    json!({"allocations":events.allocations,"probes":events.phases.len(),
                        "input_opens":input_opens.get(),"updates":updates.get(),
                        "startup_polls":starting_polls.get(),"ledger_writes":ledger_writes.get()}),
                );
            });
        });
    }
}

#[derive(Clone, Copy)]
enum ProbeOutcome {
    Allowed,
    Malformed,
    Mismatch,
}

fn replay_probe_cases() {
    let mut fixture = data();
    material(&fixture);
    let shapes = [SMALL, NEXT];
    let refs = steps(&fixture, FitRoute::DenseProbe, &shapes, &Workload::Dense);
    replay_probe(
        &mut fixture,
        json!([refs[0], refs[1]]),
        "matched_increase",
        ProbeOutcome::Allowed,
    );
    replay_probe(&mut fixture, json!([refs[0]]), "absent_next_reference", ProbeOutcome::Mismatch);
    for (field, changed) in mutations(&refs[1]) {
        let expected = if serde_json::from_value::<Reference>(changed.clone()).is_ok() {
            ProbeOutcome::Mismatch
        } else {
            ProbeOutcome::Malformed
        };
        replay_probe(&mut fixture, json!([refs[0], changed]), &field, expected);
    }
}

fn replay_probe(
    fixture: &mut crate::tests::fixtures::Fixture,
    cases: Value,
    name: &str,
    expected: ProbeOutcome,
) {
    let refs = json!({"version":1,"cases":cases});
    let bytes = serde_json::to_vec(&refs).unwrap();
    pin(fixture, &bytes);
    let sim = monitor();
    let fit = seal(policy(&sim, bytes, Workload::Dense));
    with_plan(fixture, |plan, auth| {
        let mut series = TrialPlan::new(FitRoute::DenseProbe, vec![SMALL, NEXT]).unwrap();
        let first = series.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL);
        let (result, phases, receipt) = match expected {
            ProbeOutcome::Malformed => {
                assert!(
                    matches!(
                        &first,
                        Err(Error::Admission("independent pilot reference is missing a field"))
                    ),
                    "{name}"
                );
                (first, 0, 0)
            }
            ProbeOutcome::Allowed | ProbeOutcome::Mismatch => {
                first.unwrap();
                let next = series.probe(plan, auth, ARM, Backend::Cuda, &fit, NEXT);
                if matches!(expected, ProbeOutcome::Allowed) {
                    assert!(next.is_ok(), "{name}");
                    (next, 4, 1)
                } else {
                    assert!(
                        matches!(
                            &next,
                            Err(Error::Admission("independent pilot reference differs"))
                        ),
                        "{name}"
                    );
                    (next, 2, 1)
                }
            }
        };
        sim.edit(|events| {
            assert_eq!(events.phases.len(), phases, "{name}");
            assert_eq!(events.allocations, 0, "{name}");
            assert_eq!(events.audit.len(), receipt + 1, "{name}");
            assert_eq!(events.audit[receipt].allowed, result.is_ok(), "{name}");
            exported(name, if receipt == 0 { "inventory" } else { "increase" },
                presented(fixture, &refs), &result, &events.audit,
                json!({"allocations":events.allocations,"phases":events.phases,"input_opens":0,"updates":0,
                    "probe_verdicts":series.verdicts()}));
        });
    });
}

fn assert_rejected<T>(result: &Result<T>, field: &str) {
    assert!(
        matches!(
            result,
            Err(Error::Admission(
                "independent pilot reference differs"
                    | "independent pilot reference is missing a field"
            ))
        ),
        "{field}"
    );
}

fn mutations(candidate: &Reference) -> Vec<(String, Value)> {
    let original = serde_json::to_value(candidate).unwrap();
    let mut cases = Vec::new();
    for (field, value) in original.as_object().unwrap() {
        let mut omitted = original.clone();
        omitted.as_object_mut().unwrap().remove(field);
        cases.push((format!("missing_{field}"), omitted));
        let substitute = match value {
            Value::Bool(value) => json!(!value),
            Value::Number(value) => json!(value.as_u64().unwrap() + 1),
            Value::String(value) => json!(format!("{value}-substitute")),
            Value::Object(_) | Value::Null => json!({"series_sha256":D5,"index":17}),
            Value::Array(_) => unreachable!(),
        };
        let mut changed = original.clone();
        changed[field] = substitute;
        cases.push((format!("changed_{field}"), changed));
    }
    for field in ["executable_sha256", "driver_sha256", "tolerances_sha256"] {
        let mut changed = original.clone();
        changed["driver"][field] = json!(D5.repeat(2));
        cases.push((format!("changed_{field}"), changed));
        let mut omitted = original.clone();
        omitted["driver"].as_object_mut().unwrap().remove(field);
        cases.push((format!("missing_{field}"), omitted));
    }
    cases
}
