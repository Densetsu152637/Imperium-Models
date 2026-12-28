use crate::{checkpoint::LockedJournal, ledger::MemoryLedger};

use super::{
    super::{
        resources::{Bytes, DEPLOYMENT_DEVICE_BYTES, Deployment, Experts, Workload},
        savings::{Measurement, Method, Quality, Saving, check_savings},
        schedule::ScheduleLimits,
    },
    support::{ARM, D4, RESERVE, data, install, monitor, policy, pressure, seal, steps, with_plan},
};

#[test]
fn complete_resource_admission() {
    with_plan(&data(), |plan, _| {
        let memory = MemoryLedger::calculate(plan.run().arm(ARM), 2, 8).unwrap();
        assert_eq!(memory.trainable_values, 1_624);
        assert_eq!(memory.weights, 6_496);
        assert_eq!(memory.gradients, 6_496);
        assert_eq!(memory.accumulation, 6_496);
        assert_eq!(memory.optimizer, 12_992);
        assert_eq!(memory.optimizer_scratch, 64_960);
        assert_eq!(memory.device_peak, 673_792);
        assert_eq!(memory.save, 281_680);
        assert_eq!(memory.reload, 563_360);
        assert!(memory.activations > memory.projection && memory.evaluation > memory.cache);
        let peak = Bytes::memory(&memory);
        let cap = peak.checked_add(RESERVE).unwrap();
        let workload = Workload::Dense;
        assert!(workload.check(peak, RESERVE, cap, cap, &pressure()).is_ok());
        for insufficient in [
            Bytes { device: cap.device - 1, ..cap },
            Bytes { host: cap.host - 1, ..cap },
            Bytes { storage: cap.storage - 1, ..cap },
        ] {
            assert!(workload.check(peak, RESERVE, cap, insufficient, &pressure()).is_err());
            assert!(workload.check(peak, RESERVE, insufficient, cap, &pressure()).is_err());
        }
        assert!(workload.check(peak, Bytes::default(), cap, cap, &pressure()).is_err());
    });
}

#[test]
fn expert_union_pressure() {
    let experts = Experts {
        bytes: vec![13, 19, 23],
        routes: vec![vec![0, 1], vec![1, 2]],
        active_on_host: false,
    };
    assert_eq!(experts.active_bytes(2).unwrap(), 55);
    assert!(experts.active_bytes(3).is_err());
    let mut p = pressure();
    p.transfers = Bytes { device: 8, host: 12, storage: 0 };
    p.pinned_buffers.host = 7;
    p.cache_churn.device = 4;
    p.fragmentation.device = 3;
    p.interrupted_writes.storage = 11;
    p.harness = Bytes { device: 2, host: 3, storage: 4 };
    p.workers = vec![Bytes { device: 5, host: 6, storage: 7 }; 2];
    p.simultaneous_workers = 2;
    let cap = Bytes { device: 92, host: 54, storage: 59 };
    let workload = Workload::Sparse(experts);
    let peak = Bytes { device: 55, host: 0, storage: 0 };
    assert!(workload.check(peak, RESERVE, cap, cap, &p).is_ok());
    for smaller in [
        Bytes { device: 79, ..cap }, // Accepting only the largest lane would incorrectly fit.
        Bytes { host: 53, ..cap },
        Bytes { storage: 58, ..cap },
    ] {
        assert!(workload.check(peak, RESERVE, cap, smaller, &p).is_err());
    }
    p.workers.pop();
    assert!(workload.check(peak, RESERVE, cap, cap, &p).is_err());

    use super::super::{Backend, FitRoute, ProbeShape, TrialPlan};
    let mut fixture = data();
    let shape = ProbeShape { batch: 2, tokens: 8 };
    let route = FitRoute::SparseProbe;
    let refs = steps(&fixture, route, &[shape], &workload);
    let bytes = install(&mut fixture, &refs);
    let monitor = monitor();
    let fit = seal(policy(&monitor, bytes, workload));
    with_plan(&fixture, |plan, auth| {
        let mut refused = TrialPlan::new(route, vec![shape]).unwrap();
        assert!(matches!(
            refused.probe(plan, auth, ARM, Backend::Cpu, &fit, shape),
            Err(crate::Error::Admission("CPU sparse probe residency is unsupported"))
        ));
        let mut trials = TrialPlan::new(route, vec![shape]).unwrap();
        trials.probe(plan, auth, ARM, Backend::Cuda, &fit, shape).unwrap();
        assert!(trials.verdicts()[0].allowed);
    });
}

#[test]
fn deployment_residency_limit() {
    let geometry = Deployment {
        prompt_tokens: 1_000_000,
        answer_tokens: 32_768,
        logical_depth: 6,
        kv_heads: 8,
        head_width: 64,
        element_bytes: 2,
        internal_state: 1,
        shared_weights: 1,
        workspace: 1,
        required_state_on_host: false,
    };
    let experts = Experts { bytes: vec![1, 2], routes: vec![vec![0]], active_on_host: false };
    assert_eq!(geometry.cache_bytes(1).unwrap(), 12_690_653_184);
    let older = Deployment { logical_depth: 12, kv_heads: 2, ..geometry.clone() };
    assert_eq!(older.cache_bytes(1).unwrap(), 6_345_326_592);
    let equal_bytes = Deployment { logical_depth: 12, kv_heads: 4, ..geometry.clone() };
    assert_eq!(equal_bytes.cache_bytes(1).unwrap(), 12_690_653_184);
    assert_ne!(
        super::super::reference::canonical(&equal_bytes).unwrap(),
        super::super::reference::canonical(&geometry).unwrap()
    );
    let offload = Deployment { required_state_on_host: true, ..geometry.clone() };
    assert!(offload.cache_bytes(1).is_err());
    assert!(Experts { active_on_host: true, ..experts.clone() }.active_bytes(1).is_err());
    let workload = Workload::Deployment { geometry, experts };
    let cap = Bytes { device: u64::MAX, host: u64::MAX, storage: u64::MAX };
    let mut peak = Bytes { device: DEPLOYMENT_DEVICE_BYTES - RESERVE.device, host: 1, storage: 1 };
    assert!(workload.check(peak, RESERVE, cap, cap, &pressure()).is_ok());
    peak.device += 1;
    assert!(workload.check(peak, RESERVE, cap, cap, &pressure()).is_err());
    deployment_probe(0, true);
    deployment_probe(1, false);
}

fn deployment_probe(overflow: u64, expected: bool) {
    use super::super::{Backend, FitRoute, ProbeShape, TrialPlan};
    let mut fixture = data();
    let geometry = Deployment {
        prompt_tokens: 6,
        answer_tokens: 2,
        logical_depth: 4,
        kv_heads: 1,
        head_width: 4,
        element_bytes: 2,
        internal_state: 1,
        workspace: 2,
        shared_weights: DEPLOYMENT_DEVICE_BYTES + overflow - 1_024 - 1 - 2 - 23 - RESERVE.device,
        required_state_on_host: false,
    };
    let experts = Experts { bytes: vec![23], routes: vec![vec![0]], active_on_host: false };
    let workload = Workload::Deployment { geometry, experts };
    let shape = ProbeShape { batch: 1, tokens: 8 };
    let route = FitRoute::DeploymentProbe;
    let refs = steps(&fixture, route, &[shape], &workload);
    let bytes = install(&mut fixture, &refs);
    let sim = monitor();
    let fit = seal(policy(&sim, bytes, workload));
    with_plan(&fixture, |plan, auth| {
        let mut trials = TrialPlan::new(route, vec![shape]).unwrap();
        assert_eq!(trials.probe(plan, auth, ARM, Backend::Cuda, &fit, shape).is_ok(), expected);
        assert_eq!(sim.edit(|events| events.phases.len()), if expected { 2 } else { 0 });
    });
}

#[test]
fn savings_need_evidence() {
    for method in [
        Method::Precision,
        Method::Rematerialization,
        Method::AttentionWorkspace,
        Method::LossWorkspace,
        Method::OptimizerCompression,
        Method::OptimizerOffload,
        Method::TieredStorage,
    ] {
        let control = Measurement {
            control_sha256: D4.into(),
            same_work_sha256: D4.into(),
            observed_peak: Bytes { device: 100, host: 30, storage: 40 },
            elapsed_ms: 11,
        };
        let modified = Measurement {
            observed_peak: Bytes { device: 80, host: 45, storage: 40 },
            elapsed_ms: 13,
            ..control.clone()
        };
        let mut extra = pressure();
        extra.transfers.host = 4;
        extra.pinned_buffers.device = 3;
        let saving = Saving {
            method,
            control,
            modified,
            extra,
            recovery_demonstrated: true,
            quality: Quality::Parity { max_error: 0.0, tolerance: 1e-6 },
        };
        assert!(check_savings(std::slice::from_ref(&saving), &[method], D4, D4).is_ok());
        assert!(check_savings(&[], &[method], D4, D4).is_err());
        for changed in [
            Saving { quality: Quality::Declared { deviation: 0.2, bound: 0.1 }, ..saving.clone() },
            Saving { recovery_demonstrated: false, ..saving.clone() },
            Saving {
                control: Measurement {
                    same_work_sha256: super::support::D5.into(),
                    ..saving.control.clone()
                },
                modified: Measurement {
                    same_work_sha256: super::support::D5.into(),
                    ..saving.modified.clone()
                },
                ..saving.clone()
            },
            Saving { modified: Measurement { elapsed_ms: 0, ..saving.modified.clone() }, ..saving },
        ] {
            assert!(check_savings(&[changed], &[method], D4, D4).is_err());
        }
    }
}

#[test]
fn journal_capacity_bound() {
    assert_eq!(LockedJournal::planned_bytes(510, 0, 0).unwrap(), 1_047_593);
    assert!(LockedJournal::planned_bytes(511, 0, 0).is_err());
    assert_eq!(LockedJournal::check_planned_size(1_048_576).unwrap(), 1_048_576);
    assert!(LockedJournal::check_planned_size(1_048_577).is_err());
    let mut fixture = data();
    let limits = ScheduleLimits {
        resumes: 1,
        stages: 3,
        evaluations: 2,
        captures: 0,
        exports: 1,
        failed_steps: 2,
    };
    let check = |plan: &crate::admission::Plan| {
        let ledger = MemoryLedger::calculate(plan.run().arm(ARM), 2, 8).unwrap();
        limits.check(plan, ARM, [2, 8], &ledger, plan.run().budget(ARM))
    };
    with_plan(&fixture, |plan, _| assert!(check(plan).is_ok()));
    let mut too_many = data();
    too_many.run["arms"][0]["model"]["middle_passes"] = serde_json::json!(2_048);
    with_plan(&too_many, |plan, _| {
        use crate::{checkpoint::Checkpoint, manifest::ArmId};
        assert!(matches!(
            Checkpoint::check_header_bound(plan, ArmId::UntiedEqualWeights, [2, 8]),
            Err(crate::Error::Invalid("checkpoint header exceeds its encoding bound"))
        ));
    });
    remaining_reservation_after_reopen();
    fixture.run["schedule"]["steps"] = serde_json::json!(1_243);
    with_plan(&fixture, |plan, _| {
        assert!(matches!(
            check(plan),
            Err(crate::Error::Admission("schedule cannot fit in the bounded journal"))
        ));
    });
}

fn remaining_reservation_after_reopen() {
    use crate::{
        checkpoint::{ExpectedFrame, Settlement},
        operation::write_reservation,
        state::Operation,
    };
    with_plan(&data(), |plan, _| {
        let limits = ScheduleLimits {
            resumes: 1,
            stages: 0,
            evaluations: 0,
            captures: 0,
            exports: 0,
            failed_steps: 0,
        };
        let budget = plan.run().budget(ARM);
        let ledger = MemoryLedger::calculate(plan.run().arm(ARM), 2, 8).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("debit");
        let open =
            || LockedJournal::open(&path, plan, ARM, [2, 8], ExpectedFrame::Exact(None)).unwrap();
        let mut locked = open();
        let reserved = write_reservation(0).unwrap();
        let mut row = locked.begin(&path, Operation::Start, reserved, 0).unwrap();
        let prior = budget.ssd_write_bytes - reserved - 1;
        row.cost.ssd_write_bytes = prior;
        row.cost.write_debit_bytes = prior;
        locked.journal.finish_settled(&path, row, None, Settlement::default).unwrap();
        drop(locked);
        let reopened = open();
        assert_eq!(reopened.journal.cost().write_debit_bytes, prior);
        assert!(matches!(
            limits.permit(&reopened, plan, Operation::Resume, ledger.save, budget),
            Err(crate::Error::Admission(
                "settled and remaining schedule exceed cumulative storage writes"
            ))
        ));
    });
}

#[test]
fn measured_saving_overheads_apply_at_admission() {
    use super::super::{Backend, FitRoute};
    use super::support::{TRAIN, open, reference};
    let mut fixture = data();
    let control =
        reference(&fixture, FitRoute::Train, Backend::Cpu, TRAIN, false, &Workload::Dense);
    let identity = control.digest().unwrap();
    let approved = install(&mut fixture, std::slice::from_ref(&control));
    with_plan(&fixture, |plan, auth| {
        let room = 7_000_000;
        let dir = tempfile::tempdir().unwrap();
        for over in [0, 1] {
            let sim = monitor();
            let mut policy = policy(&sim, approved.clone(), Workload::Dense);
            policy.ceiling.host = room;
            let control_measurement = Measurement {
                control_sha256: control.control_sha256.clone(),
                same_work_sha256: identity.clone(),
                observed_peak: Bytes { device: 1, host: room - RESERVE.host - 2, storage: 1 },
                elapsed_ms: 1,
            };
            let mut extra = pressure();
            extra.pinned_buffers.host = 2 + over;
            policy.enabled = vec![Method::Precision];
            policy.savings = vec![Saving {
                method: Method::Precision,
                control: control_measurement.clone(),
                modified: control_measurement,
                extra,
                recovery_demonstrated: true,
                quality: Quality::Parity { max_error: 0.0, tolerance: 0.0 },
            }];
            let fit = seal(policy);
            let result = open(plan, auth, &fit, &dir.path().join(format!("over-{over}")), false);
            assert_eq!(result.is_ok(), over == 0);
            assert_eq!(sim.edit(|events| events.allocations), if over == 0 { 1 } else { 0 });
        }
    });
}
