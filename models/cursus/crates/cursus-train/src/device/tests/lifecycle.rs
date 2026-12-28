use std::{cell::Cell, path::Path};

use serde_json::{Value, json};

use crate::{
    Error, Result,
    admission::Purpose,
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
        let opens = Cell::new(0);
        let read = |digest: &str, length| {
            opens.set(opens.get() + 1);
            fixture.read(digest, length)
        };
        let shards = trainer.stage(auth, Purpose::Train, read, &mut no_cost).unwrap();
        assert_eq!(opens.get(), 2);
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
    pressure_interrupts_increase();
}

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
    let file = directory.path().join("reference");
    let file2 = directory.path().join("denied");
    let approved = install(&mut fixture, &[start.clone(), resume.clone()]);
    let sim = monitor();
    let fit = seal(policy(&sim, approved, Workload::Dense));
    with_plan(&fixture, |plan, auth| {
        let mut trainer = open(plan, auth, &fit, &file, false).unwrap();
        let shards = trainer
            .stage(auth, Purpose::Train, |digest, size| fixture.read(digest, size), &mut no_cost)
            .unwrap();
        trainer.step(auth, &shards, &mut no_cost).unwrap();
        assert!(open(plan, auth, &fit, &file, true).is_ok());
    });
    println!("{}", exported("matched_reference", true, "launch_resume"));
    deny_mutations(&mut fixture, &start, &file2);
    deny_mutations(&mut fixture, &resume, &file2);
    deny_changed_increase();
}

fn deny_mutations(
    fixture: &mut crate::tests::fixtures::Fixture,
    candidate: &Reference,
    file: &Path,
) {
    for (field, changed) in mutations(candidate) {
        let bytes = serde_json::to_vec(&json!({"version":1,"cases":[changed]})).unwrap();
        pin(fixture, &bytes);
        let sim = monitor();
        let fit = seal(policy(&sim, bytes, Workload::Dense));
        with_plan(fixture, |plan, auth| {
            let unreachable_io =
                RunIo { checkpoint: file, observe: &mut |_| panic!("startup performed work") };
            let ledger = |_: &crate::ledger::MemoryLedger| {
                panic!("wrote ledger before validating reference")
            };
            let rejected = if candidate.resume {
                Trainer::resume_cpu(plan, auth, ARM, &fit, unreachable_io, ledger)
            } else {
                Trainer::start_cpu(plan, auth, ARM, &fit, unreachable_io, ledger)
            };
            assert_rejected(&rejected, &field);
            sim.edit(|events| {
                assert_eq!(events.allocations, 0, "{field}");
                assert!(events.phases.is_empty(), "{field}");
                assert_eq!(events.audit.len(), 1, "{field}");
                assert!(!events.audit[0].allowed, "{field}");
            });
        });
        println!("{}", exported(&field, false, if candidate.resume { "resume" } else { "launch" }));
    }
}

fn deny_changed_increase() {
    let mut fixture = data();
    let route = FitRoute::DenseProbe;
    let shapes = [SMALL, NEXT];
    let refs = steps(&fixture, route, &shapes, &Workload::Dense);
    for (field, changed) in mutations(&refs[1]) {
        let bytes = serde_json::to_vec(&json!({"version":1,"cases":[refs[0], changed]})).unwrap();
        pin(&mut fixture, &bytes);
        let sim = monitor();
        let fit = seal(policy(&sim, bytes, Workload::Dense));
        with_plan(&fixture, |plan, auth| {
            let mut series = TrialPlan::new(route, shapes.to_vec()).unwrap();
            series.probe(plan, auth, ARM, Backend::Cuda, &fit, SMALL).unwrap();
            assert_rejected(&series.probe(plan, auth, ARM, Backend::Cuda, &fit, NEXT), &field);
            sim.edit(|events| {
                assert_eq!(events.phases.len(), 2, "{field}");
                assert_eq!(events.allocations, 0, "{field}");
                assert!(!events.audit[1].allowed, "{field}");
            });
        });
        println!("{}", exported(&field, false, "increase"));
    }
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
