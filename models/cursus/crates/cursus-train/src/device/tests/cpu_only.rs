use std::{cell::Cell, fs};

use serde_json::{Value, json};

use crate::{
    Error,
    admission::Purpose,
    checkpoint::{Checkpoint, ExpectedFrame, LockedJournal},
    device::{
        Backend, DeviceAdmission, FitRequest, FitRoute, authorize_device, session::CPU_ALLOCATIONS,
    },
    manifest::{ArmId, sha256},
    state::{ObservationPhase, StopReason},
    trainer::{
        RunIo, Trainer,
        accelerator::{Call, Tripwire, discovery_control, loader_control, worker_unwind_control},
    },
};

use super::support::{ARM, D5, data, no_cost, with_plan};

mod issuer;
mod r2;

use issuer::{Case, Fault, LiveSource, now};

#[test]
fn cpu_fit_starts_updates_and_resumes_only_the_latest_settled_run() {
    let case = Case::new();
    let trace = Tripwire::arm();
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        let original = trainer.checkpoint(authority, &mut no_cost).unwrap();
        case.train_once(&mut trainer, authority).unwrap();
        let committed = Checkpoint::read(&case.path).unwrap();
        let name = "emb.weight";
        let old = original.tensors.iter().find(|tensor| tensor.name == name).unwrap();
        let new = committed.tensors.iter().find(|tensor| tensor.name == name).unwrap();
        assert_ne!(old.weight, new.weight);
        assert_eq!(new.moment_step, 1);
        assert!(new.first.iter().any(|&bits| f32::from_bits(bits) != 0.0));
        assert!(new.second.iter().any(|&bits| f32::from_bits(bits) > 0.0));
        assert_eq!(trainer.state(), &committed.header.state);
        let prior = case.issuer.edit(|state| state.latest.clone().unwrap());
        drop(trainer);

        case.issuer.rotate();
        let fresh = case.issuer.connect().unwrap();
        let mut resumed = case.open(plan, authority, &fresh, true).unwrap();
        assert_eq!(resumed.state(), &committed.header.state);
        assert_eq!(case.issuer.edit(|state| state.restores.clone()), std::slice::from_ref(&prior));
        case.train_once(&mut resumed, authority).unwrap();
        assert_eq!(resumed.state().step, 2);
        assert!(resumed.state().cost.work_macs > committed.header.state.cost.work_macs);
        let settled = case.issuer.edit(|state| state.latest.clone().unwrap());
        assert!(
            settled["settled"]["write_debit_bytes"].as_u64()
                > prior["settled"]["write_debit_bytes"].as_u64()
        );
    });
    assert_eq!(trace.calls(), 0);
}

#[test]
fn cpu_fit_refuses_wrong_profile_scope_and_replayed_authority() {
    let case = Case::new();
    for fault in [Fault::BadSignature, Fault::StaleEnvelope, Fault::OldVersion] {
        case.issuer.fault(fault);
        assert!(case.issuer.connect().is_err());
    }
    case.issuer.fault(Fault::None);
    for (field, altered) in [
        ("executable_sha256", json!(D5)),
        ("backend", json!("cuda")),
        ("route", json!("dense_probe")),
        ("purpose", json!("evaluate")),
        ("arm", json!("untied_equal_weights")),
    ] {
        let original = case
            .issuer
            .edit(|state| std::mem::replace(&mut state.configuration["scope"][field], altered));
        assert!(case.issuer.connect().is_err(), "{field}");
        case.issuer.edit(|state| state.configuration["scope"][field] = original);
    }

    case.run(|plan, authority| {
        let trace = Tripwire::arm();
        let writes = Cell::new(0);
        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        for (field, wrong) in [
            ("manifest_sha256", json!(D5)),
            ("storage_sha256", json!(D5)),
            ("grants_sha256", json!(D5)),
            ("checked_input_sha256", json!(D5)),
            ("shape", json!([1, 8])),
        ] {
            let original = case
                .issuer
                .edit(|state| std::mem::replace(&mut state.configuration["scope"][field], wrong));
            let fit = case.issuer.connect().unwrap();
            assert!(
                Trainer::start_cpu(
                    plan,
                    authority,
                    ARM,
                    &fit,
                    RunIo { checkpoint: &case.path, observe: &mut no_cost },
                    |_| {
                        writes.set(writes.get() + 1);
                        Ok(())
                    },
                )
                .is_err(),
                "{field}"
            );
            case.issuer.edit(|state| state.configuration["scope"][field] = original);
        }
        let fit = case.issuer.connect().unwrap();
        authority.0.withdrew.set(true);
        assert!(case.open(plan, authority, &fit, false).is_err());
        authority.0.withdrew.set(false);
        assert!(
            Trainer::start_cpu(
                plan,
                authority,
                ArmId::UntiedEqualWork,
                &fit,
                RunIo { checkpoint: &case.path, observe: &mut no_cost },
                |_| {
                    writes.set(writes.get() + 1);
                    Ok(())
                },
            )
            .is_err()
        );
        assert_eq!(writes.get(), 0);
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
        assert_eq!(case.issuer.edit(|state| state.surveys), 0);
        assert_eq!(trace.calls(), 0);

        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        case.train_once(&mut trainer, authority).unwrap();
        drop(trainer);
        case.issuer.rotate();
        case.issuer.fault(Fault::Replay);
        let fit = case.issuer.connect().unwrap();
        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        assert!(case.open(plan, authority, &fit, true).is_err());
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
        assert_eq!(case.issuer.edit(|state| state.restores.len()), 0);
        assert_eq!(trace.calls(), 0);
    });
}

#[test]
fn cpu_fit_refuses_expired_or_mistargeted_one_use_permits() {
    for fault in [Fault::ExpiredPermit, Fault::MismatchedPermit] {
        let case = Case::new();
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            case.issuer.fault(fault);
            let before = CPU_ALLOCATIONS.with(Cell::get);
            assert!(case.open(plan, authority, &fit, false).is_err());
            assert_eq!(CPU_ALLOCATIONS.with(Cell::get), before);
            assert_eq!(case.issuer.edit(|state| state.consumes), 1);
            assert_eq!(case.issuer.edit(|state| state.failures), 1);
            assert!(!case.journal_path().exists());
        });
    }
}

#[test]
fn cpu_fit_requires_host_exclusivity_reserves_and_fresh_monitoring() {
    let case = Case::new();
    case.issuer.edit(|state| state.configuration["limits"]["reserve"]["storage"] = json!(0));
    assert!(case.issuer.connect().is_err());
    case.issuer.edit(|state| state.configuration["limits"]["reserve"]["storage"] = json!(40000));
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        for fault in [
            Fault::BadSignature,
            Fault::StaleSample,
            Fault::BadThreads,
            Fault::Nonexclusive,
            Fault::Unmonitored,
            Fault::UnknownPressure,
            Fault::OverflowPressure,
            Fault::AbsentStorage,
            Fault::ThinRam,
            Fault::WrongLease,
        ] {
            case.issuer.fault(fault);
            assert!(case.open(plan, authority, &fit, false).is_err());
        }
        assert_eq!(case.issuer.edit(|state| state.consumes), 0);
        assert!(!case.path.exists());
        case.issuer.fault(Fault::None);
        let trainer = case.open(plan, authority, &fit, false).unwrap();
        case.issuer.fault(Fault::WrongLease);
        assert!(trainer.live(authority, Purpose::Train).is_err());
    });
}

#[test]
fn cpu_fit_withdrawal_stops_the_next_protected_effect() {
    let trace = Tripwire::arm();
    let startup = Case::new();
    startup.run(|plan, authority| {
        let fit = startup.issuer.connect().unwrap();
        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        deny(&startup, json!("allocation"), 0);
        assert!(startup.open(plan, authority, &fit, false).is_err());
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
        assert!(!startup.path.exists());
        assert!(startup.issuer.edit(|state| state.latest.is_some()));
    });

    let staging = Case::new();
    staging.run(|plan, authority| {
        let fit = staging.issuer.connect().unwrap();
        let mut trainer = staging.open(plan, authority, &fit, false).unwrap();
        let opened = Cell::new(0);
        deny(&staging, json!("sample"), 0);
        assert!(
            trainer
                .stage(
                    authority,
                    Purpose::Train,
                    |digest, bytes| {
                        opened.set(opened.get() + 1);
                        staging.data.read(digest, bytes)
                    },
                    &mut no_cost,
                )
                .is_err()
        );
        assert_eq!(opened.get(), 0);
        assert_eq!(staging.issuer.edit(|state| state.denied), 1);
    });

    let after_read = Case::new();
    after_read.run(|plan, authority| {
        let fit = after_read.issuer.connect().unwrap();
        let mut trainer = after_read.open(plan, authority, &fit, false).unwrap();
        deny(&after_read, json!("sample"), 3);
        assert!(
            trainer
                .stage(
                    authority,
                    Purpose::Train,
                    |digest, bytes| after_read.data.read(digest, bytes),
                    &mut no_cost,
                )
                .is_err()
        );
        assert!(
            after_read.issuer.edit(|state| {
                state.latest.as_ref().unwrap()["settled"]["input_read_bytes"].as_u64().unwrap()
            }) > 0
        );
    });

    for (boundary, allowed) in
        [(json!("sample"), 0), (json!({"update":{"step": 2}}), 1), (json!("publication"), 0)]
    {
        let case = Case::new();
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            let mut trainer = case.open(plan, authority, &fit, false).unwrap();
            let staged = trainer
                .stage(
                    authority,
                    Purpose::Train,
                    |digest, bytes| case.data.read(digest, bytes),
                    &mut no_cost,
                )
                .unwrap();
            trainer.step(authority, &staged, &mut no_cost).unwrap();
            let before = trainer.state().clone();
            let file = fs::read(&case.path).unwrap();
            let prior = case.issuer.edit(|state| state.latest.clone().unwrap());
            deny(&case, boundary, allowed);
            assert!(trainer.step(authority, &staged, &mut no_cost).is_err());
            assert_eq!(case.issuer.edit(|state| state.denied), 1);
            assert_eq!(trainer.state(), &before);
            assert_eq!(fs::read(&case.path).unwrap(), file);
            let attempt = trainer.attempts().last().unwrap();
            assert!(!attempt.commits_step());
            assert_eq!(attempt.work.changed_values, 0);
            assert!(
                case.issuer
                    .edit(|state| state.latest.as_ref().unwrap()["settled"]["write_debit_bytes"]
                        .as_u64())
                    > prior["settled"]["write_debit_bytes"].as_u64()
            );
            assert!(trainer.step(authority, &staged, &mut no_cost).is_err());
            assert_eq!(case.issuer.edit(|state| state.denied), 1);
        });
    }
    assert_eq!(trace.calls(), 0);
}

#[test]
fn cpu_fit_refuses_a_locally_valid_old_or_altered_history_before_restore() {
    let case = Case::new();
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        let staged = trainer
            .stage(
                authority,
                Purpose::Train,
                |digest, bytes| case.data.read(digest, bytes),
                &mut no_cost,
            )
            .unwrap();
        trainer.step(authority, &staged, &mut no_cost).unwrap();
        let old_frame = fs::read(&case.path).unwrap();
        let old_journal = fs::read(case.journal_path()).unwrap();
        trainer.step(authority, &staged, &mut no_cost).unwrap();
        trainer.checkpoint(authority, &mut no_cost).unwrap();
        let new_frame = fs::read(&case.path).unwrap();
        let new_journal = fs::read(case.journal_path()).unwrap();
        let lineage = case.issuer.edit(|state| state.lineage().to_owned());
        let latest = case.issuer.edit(|state| state.latest.clone().unwrap());
        drop(trainer);

        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        fs::write(&case.path, old_frame).unwrap();
        fs::write(case.journal_path(), old_journal).unwrap();
        case.issuer.rotate();
        let stale = case.issuer.connect().unwrap();
        assert!(case.open(plan, authority, &stale, true).is_err());
        assert_eq!(case.issuer.edit(|state| state.reconciliations.len()), 1);

        fs::write(&case.path, new_frame).unwrap();
        fs::write(case.journal_path(), &new_journal).unwrap();
        {
            let mut locked = LockedJournal::open_profile(
                &case.path,
                plan,
                ARM,
                [2, 8],
                ExpectedFrame::Any,
                Some(&lineage),
            )
            .unwrap();
            let sequence = locked.journal.history().last().unwrap().sequence;
            locked
                .journal
                .edit_attempt_for_test(sequence, |row| row.reason = Some(StopReason::Admission));
            locked.rewrite_for_test(&case.path).unwrap();
        }
        case.issuer.rotate();
        let altered = case.issuer.connect().unwrap();
        assert!(case.open(plan, authority, &altered, true).is_err());
        let restores = case.issuer.edit(|state| state.reconciliations.clone());
        assert_eq!(restores.len(), 2);
        assert_eq!(restores[1]["settled"], latest["settled"]);
        assert_eq!(restores[1]["frame_sha256"], latest["frame_sha256"]);
        assert_ne!(restores[1]["history_sha256"], latest["history_sha256"]);
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);

        fs::write(case.journal_path(), new_journal).unwrap();
        case.issuer.rotate();
        let restored = case.issuer.connect().unwrap();
        assert_eq!(case.open(plan, authority, &restored, true).unwrap().state().step, 2);
    });
}

#[test]
fn cpu_fit_holds_unconfirmed_settlement_across_reconnect() {
    let case = Case::new();
    let trace = Tripwire::arm();
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        case.issuer.fault(Fault::MissingStepSettlement);
        assert!(case.train_once(&mut trainer, authority).is_err());
        let frame = Checkpoint::read(&case.path).unwrap();
        assert_eq!(frame.header.state.step, 1);
        assert!(frame.header.state.cost.write_debit_bytes > 0);
        assert!(trainer.checkpoint(authority, &mut no_cost).is_err());
        drop(trainer);
        case.issuer.rotate();
        let fresh = case.issuer.connect().unwrap();
        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        assert!(case.open(plan, authority, &fresh, true).is_err());
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
        assert_eq!(case.issuer.edit(|state| state.steps), 0);
    });
    assert_eq!(trace.calls(), 0);
}

#[test]
fn cpu_fit_does_not_release_staging_across_sessions() {
    let case = Case::new();
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        let staged = trainer
            .stage(
                authority,
                Purpose::Train,
                |digest, bytes| case.data.read(digest, bytes),
                &mut no_cost,
            )
            .unwrap();
        trainer.step(authority, &staged, &mut no_cost).unwrap();
        drop(trainer);
        let consumes = case.issuer.edit(|state| state.consumes);
        assert!(case.open(plan, authority, &fit, true).is_err());
        assert_eq!(case.issuer.edit(|state| state.consumes), consumes);

        case.issuer.rotate();
        let fresh = case.issuer.connect().unwrap();
        let mut resumed = case.open(plan, authority, &fresh, true).unwrap();
        let samples = case.issuer.edit(|state| state.samples);
        let before = resumed.state().clone();
        assert!(resumed.step(authority, &staged, &mut no_cost).is_err());
        assert_eq!(case.issuer.edit(|state| state.samples), samples);
        assert_eq!(resumed.state(), &before);
    });
}

#[test]
fn cpu_fit_preserves_unresolved_intent_when_terminal_metering_fails() {
    let case = Case::new();
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        let staged = trainer
            .stage(
                authority,
                Purpose::Train,
                |digest, bytes| case.data.read(digest, bytes),
                &mut no_cost,
            )
            .unwrap();
        trainer.step(authority, &staged, &mut no_cost).unwrap();
        let prior = fs::read(&case.path).unwrap();
        let lineage = case.issuer.edit(|state| state.lineage().to_owned());
        let failure = trainer.step(authority, &staged, &mut |phase| {
            if phase == ObservationPhase::Terminal {
                Err(Error::Journal("synthetic terminal observation unavailable"))
            } else {
                no_cost(phase)
            }
        });
        assert!(failure.is_err());
        assert_eq!(trainer.state().step, 1);
        assert_eq!(fs::read(&case.path).unwrap(), prior);
        assert_eq!(case.issuer.edit(|state| state.steps), 1);
        drop(trainer);
        assert!(matches!(
            LockedJournal::open_profile(
                &case.path,
                plan,
                ARM,
                [2, 8],
                ExpectedFrame::Any,
                Some(&lineage),
            ),
            Err(Error::Journal(
                "an interrupted operation requires an external terminal cost receipt"
            ))
        ));
    });
}

#[test]
fn cpu_fit_refuses_a_new_input_grant_for_an_existing_history() {
    let case = Case::new();
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        case.train_once(&mut trainer, authority).unwrap();
    });
    case.issuer.rotate();
    let mut changed = data();
    changed.run = case.data.run.clone();
    changed.grant["expires_unix"] = json!(now() + 1200);
    assert_eq!(changed.run_bytes(), case.data.run_bytes());
    let digest = sha256(&serde_json::to_vec(&[sha256(&changed.grant_bytes())]).unwrap());
    case.issuer.edit(|state| state.configuration["scope"]["grants_sha256"] = json!(digest));
    with_plan(&changed, |plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        assert!(case.open(plan, &LiveSource(authority), &fit, true).is_err());
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
        assert_eq!(case.issuer.edit(|state| state.restores.len()), 0);
    });
}

#[test]
fn cpu_fit_has_no_accelerator_effects() {
    {
        let trace = Tripwire::arm();
        assert!(matches!(
            discovery_control(),
            Err(Error::Admission("synthetic accelerator tripwire"))
        ));
        assert_eq!(trace.calls(), 1);
        assert_eq!(trace.at(Call::Discovery), 1);
        loader_control().unwrap();
        assert_eq!(trace.at(Call::Loader), 1);
        assert!(worker_unwind_control().is_err());
        assert_eq!(trace.at(Call::Worker), 1);
        assert_eq!(trace.at(Call::Teardown), 1);
    }

    let trace = Tripwire::arm();
    let case = Case::new();
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let request = FitRequest {
            invocation: "cpu-baseline",
            device_index: 0,
            batch: 2,
            tokens: 8,
            resume: false,
            purpose: Purpose::Train,
            extra_host_bytes: 0,
        };
        let writes = Cell::new(0);
        let denied = authorize_device(
            DeviceAdmission {
                plan,
                authority,
                arm: ARM,
                backend: Backend::Cuda,
                request: &request,
                fit: Some(&fit),
                route: FitRoute::Train,
                trial_step: None,
                checkpoint: Some(&case.path),
            },
            |_| {
                writes.set(writes.get() + 1);
                Ok(())
            },
        );
        assert!(denied.is_err());
        #[cfg(feature = "cuda")]
        assert!(
            Trainer::start_cuda(
                plan,
                authority,
                ARM,
                &request,
                &fit,
                RunIo { checkpoint: &case.path, observe: &mut no_cost },
                |_| {
                    writes.set(writes.get() + 1);
                    Ok(())
                },
            )
            .is_err()
        );
        assert_eq!(writes.get(), 0);
        assert_eq!(case.issuer.edit(|state| state.surveys), 0);

        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        case.train_once(&mut trainer, authority).unwrap();
        assert!(
            trainer
                .stage::<std::io::Cursor<&[u8]>>(
                    authority,
                    Purpose::Train,
                    |_, _| panic!("synthetic stage callback panic"),
                    &mut no_cost,
                )
                .is_err()
        );
    });
    assert_eq!(trace.calls(), 0);
}

fn deny(case: &Case, boundary: Value, accept: usize) {
    case.issuer.fault(Fault::Withdraw { boundary, accept });
}
