use std::{cell::Cell, fs};

use serde_json::{Value, json};

use crate::{
    Error,
    admission::{AuthorityProvider, Plan, Purpose},
    checkpoint::{Checkpoint, ExpectedFrame, LockedJournal},
    device::{
        Backend, DeviceAdmission, FitRequest, FitRoute, authorize_device, session::CPU_ALLOCATIONS,
    },
    manifest::{ArmId, Partition, sha256},
    state::{AttemptRecord, ObservationPhase, StopReason},
    trainer::{
        RunIo, Trainer,
        accelerator::{Call, Tripwire, discovery_control, loader_control, worker_unwind_control},
        effects::effects,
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
        let expected_reads: Vec<_> = plan
            .training_shards()
            .map(|index| {
                let shard = &plan.input().token_shards[index];
                (shard.sha256.clone(), shard.bytes)
            })
            .collect();
        let mut reads = Vec::new();
        let staged = trainer
            .stage(
                authority,
                Purpose::Train,
                |digest, bytes| {
                    reads.push((digest.to_owned(), bytes));
                    case.data.read(digest, bytes)
                },
                &mut no_cost,
            )
            .unwrap();
        assert_eq!(reads, expected_reads);
        trainer.step(authority, &staged, &mut no_cost).unwrap();
        assert_dense_layout_work(plan, trainer.attempts().last().unwrap());
        drop(staged);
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

fn assert_dense_layout_work(plan: &Plan, attempt: &AttemptRecord) {
    let [first, second] = attempt.samples.as_slice() else {
        panic!("expected two sampled lanes");
    };
    assert_ne!(first.index, second.index);
    assert_ne!(first.tokens, second.tokens);
    for sample in [first, second] {
        let shard = &plan.input().token_shards[sample.index];
        assert_eq!(shard.partition, Partition::Train);
        assert_eq!(sample.tokens, shard.bytes / 4);
    }
    let config = &plan.run().arm(ARM).model;
    let window = config.window.unwrap_or(usize::MAX);
    let pairs: usize = [first, second]
        .into_iter()
        .flat_map(|sample| 1..=sample.tokens)
        .map(|query| query.min(window))
        .sum();
    assert_eq!(attempt.work.target_tokens, (first.tokens + second.tokens - 2) as u128);
    assert_eq!(attempt.work.padded_positions, (2 * first.tokens.max(second.tokens)) as u128);
    assert_eq!(
        attempt.work.legal_attention_pairs,
        (pairs * config.heads * (config.middle_passes + 2)) as u128
    );
}

#[test]
fn cpu_fit_requires_checked_positions_for_start_and_resume() {
    let case = Case::new();
    with_plan(&case.data, |plan, authority| {
        assert_layout_refused(
            &case,
            plan,
            &LiveSource(authority),
            false,
            "CPU FIT requires checked producer positions",
        );
    });
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        case.train_once(&mut trainer, authority).unwrap();
    });
    case.issuer.rotate();
    with_plan(&case.data, |plan, authority| {
        assert_layout_refused(
            &case,
            plan,
            &LiveSource(authority),
            true,
            "CPU FIT requires checked producer positions",
        );
    });
}

#[test]
fn cpu_fit_refuses_packed_and_masked_positions_before_start_and_resume() {
    type LayoutCase = (fn(&mut Value), &'static str);
    let layouts: [LayoutCase; 2] = [
        (
            |positions| {
                positions["train"][0]["segment_starts"] = json!([2]);
                positions["train"][0]["observed"][1] = json!(false);
            },
            "CPU FIT does not support packed documents",
        ),
        (
            |positions| positions["train"][0]["observed"][1] = json!(false),
            "CPU FIT does not support excluded targets",
        ),
    ];
    for (layout, reason) in layouts {
        let mut case = Case::new();
        let original = case.data.run_bytes();
        let objects = case.data.objects.clone();

        case.set_positions(layout);
        case.run(|plan, authority| assert_layout_refused(&case, plan, authority, false, reason));

        case.set_positions(|_| {});
        assert_eq!(case.data.run_bytes(), original);
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            let mut trainer = case.open(plan, authority, &fit, false).unwrap();
            case.train_once(&mut trainer, authority).unwrap();
        });

        case.set_positions(layout);
        assert_ne!(case.data.run_bytes(), original);
        assert_eq!(case.data.objects, objects);
        case.run(|plan, authority| assert_layout_refused(&case, plan, authority, true, reason));
    }
}

#[test]
fn cpu_fit_refuses_a_pinned_partial_token_object() {
    let mut case = Case::new();
    case.data.input["token_shards"][0]["range"]["start"] = json!(4);
    case.data.checked_input_sha256 = crate::admission::test_evidence_digest(&json!({
        "evidence_sha256": case.data.receipt["receipt"],
        "input": case.data.input,
    }))
    .unwrap();
    case.set_positions(|_| {});
    case.issuer.edit(|state| {
        state.configuration["scope"]["checked_input_sha256"] =
            json!(case.data.checked_input_sha256);
        state.configuration["scope"]["grants_sha256"] =
            json!(sha256(&serde_json::to_vec(&[sha256(&case.data.grant_bytes())]).unwrap()));
    });
    case.run(|plan, authority| {
        assert_layout_refused(
            &case,
            plan,
            authority,
            false,
            "CPU FIT requires a whole token object per lane",
        );
    });
}

#[test]
fn cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory() {
    let mut case = Case::new();
    with_plan(&case.data, |plan, _| {
        assert!(case.checked_layout(plan).is_ok());
        let mut altered_preregistration = case.preregistration.clone();
        altered_preregistration.push(b' ');
        assert!(
            matches!(
                plan.with_cpu_layout(&altered_preregistration, &case.positions),
                Err(Error::Admission("selected identity or input preregistration differs"))
            ),
            "changed preregistration bytes must fail the original run pin"
        );
        let mut altered: Value = serde_json::from_slice(&case.positions).unwrap();
        altered["train"][0]["observed"][1] = json!(false);
        let altered = serde_json::to_vec(&altered).unwrap();
        assert!(matches!(
            plan.with_cpu_layout(&case.preregistration, &altered),
            Err(Error::Admission("selected input preregistration fields differ"))
        ));
        let oversized = vec![0; 8 * 1024 * 1024];
        assert!(matches!(
            plan.with_cpu_layout(&case.preregistration, &oversized),
            Err(Error::Admission("selected metadata exceeds its byte bound"))
        ));
    });
    for field in [
        "order",
        "shard index",
        "digest",
        "range",
        "tokens and shifted length",
        "tokens",
        "shifted length",
    ] {
        case.set_positions(|positions| match field {
            "order" => positions["train"].as_array_mut().unwrap().swap(0, 1),
            "shard index" => positions["train"][0]["shard_index"] = json!(1),
            "digest" => positions["train"][0]["object_sha256"] = json!(D5),
            "range" => positions["train"][0]["range"]["start"] = json!(4),
            "tokens and shifted length" => positions["train"][0]["tokens"] = json!(1),
            "tokens" => {
                positions["train"][0]["tokens"] = json!(3);
                positions["train"][0]["observed"] = json!([true, true]);
            }
            "shifted length" => positions["train"][0]["observed"] = json!([]),
            _ => unreachable!(),
        });
        with_plan(&case.data, |plan, _| {
            assert!(
                matches!(
                    case.checked_layout(plan),
                    Err(Error::Admission("selected source positions, segments or mask differ"))
                ),
                "changed layout field must be refused: {field}"
            );
        });
    }
    case.set_positions(|positions| {
        positions["train"].as_array_mut().unwrap().pop().unwrap();
    });
    with_plan(&case.data, |plan, _| {
        assert!(matches!(
            case.checked_layout(plan),
            Err(Error::Admission("selected positions inventory differs"))
        ));
    });
    case.data.run["ceilings"]["fixed_shared_middle"]["host_bytes"] = json!(4096);
    case.set_positions(|_| {});
    with_plan(&case.data, |plan, _| {
        assert!(matches!(
            case.checked_layout(plan),
            Err(Error::Admission("CPU FIT layout metadata exceeds the host budget"))
        ));
    });
}

fn assert_layout_refused(
    case: &Case,
    plan: &Plan,
    authority: &dyn AuthorityProvider,
    resume: bool,
    reason: &str,
) {
    let trace = Tripwire::arm();
    let fit = case.issuer.connect().unwrap();
    let allocations = CPU_ALLOCATIONS.with(Cell::get);
    let prior_effects = effects();
    let calls = || {
        case.issuer.edit(|state| {
            (state.surveys, state.consumes, state.reconciliations.len(), state.restores.len())
        })
    };
    let prior_calls = calls();
    let frame = resume.then(|| fs::read(&case.path).unwrap());
    let journal = resume.then(|| fs::read(case.journal_path()).unwrap());
    let writes = Cell::new(0);
    let observations = Cell::new(0);
    let mut observe = |phase| {
        observations.set(observations.get() + 1);
        no_cost(phase)
    };
    let io = RunIo { checkpoint: &case.path, observe: &mut observe };
    let write = |_: &crate::ledger::MemoryLedger| {
        writes.set(writes.get() + 1);
        Ok(())
    };
    let result = if resume {
        Trainer::resume_cpu(plan, authority, ARM, &fit, io, write)
    } else {
        Trainer::start_cpu(plan, authority, ARM, &fit, io, write)
    };
    assert!(matches!(result, Err(Error::Admission(actual)) if actual == reason));
    assert_eq!(writes.get(), 0);
    assert_eq!(observations.get(), 0);
    assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
    assert_eq!(effects(), prior_effects);
    assert_eq!(calls(), prior_calls);
    assert_eq!(trace.calls(), 0);
    if let (Some(frame), Some(journal)) = (frame, journal) {
        assert_eq!(fs::read(&case.path).unwrap(), frame);
        assert_eq!(fs::read(case.journal_path()).unwrap(), journal);
    } else {
        assert!(!case.path.exists());
        assert!(!case.journal_path().exists());
    }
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
    issuer::assert_permit_window_timing();
    for fault in [Fault::ExpiredPermit, Fault::MismatchedPermit, Fault::OverWindowPermit] {
        let trace = Tripwire::arm();
        let case = Case::new();
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            case.issuer.fault(fault);
            let before = CPU_ALLOCATIONS.with(Cell::get);
            let prior_effects = effects();
            let writes = Cell::new(0);
            let observations = Cell::new(0);
            let result = Trainer::start_cpu(
                plan,
                authority,
                ARM,
                &fit,
                RunIo {
                    checkpoint: &case.path,
                    observe: &mut |phase| {
                        observations.set(observations.get() + 1);
                        no_cost(phase)
                    },
                },
                |_| {
                    writes.set(writes.get() + 1);
                    Ok(())
                },
            );
            assert!(matches!(
                result,
                Err(Error::Admission("dense CPU FIT permit is stale or mismatched"))
            ));
            assert_eq!(writes.get(), 0);
            assert_eq!(observations.get(), 0);
            assert_eq!(CPU_ALLOCATIONS.with(Cell::get), before);
            assert_eq!(effects(), prior_effects);
            assert_eq!(case.issuer.edit(|state| state.consumes), 1);
            assert_eq!(case.issuer.edit(|state| state.failures), 1);
            assert!(case.issuer.edit(|state| state.latest.is_none()));
            assert!(!case.path.exists());
            assert!(!case.journal_path().exists());
            assert_eq!(trace.calls(), 0);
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
        let plan = case.checked_layout(plan).unwrap();
        let fit = case.issuer.connect().unwrap();
        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        assert!(case.open(&plan, &LiveSource(authority), &fit, true).is_err());
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
        assert_eq!(case.issuer.edit(|state| state.restores.len()), 0);
    });
}

#[test]
fn cpu_fit_has_no_accelerator_effects() {
    let case = {
        let trace = Tripwire::arm();
        let case = Case::new();
        assert_eq!(trace.calls(), 0);
        case
    };
    assert_accelerator_tripwire_controls();

    let trace = Tripwire::arm();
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
        let (entered, result) = stage_with_panicking_reader(&mut trainer, authority);
        assert!(is_contained_stage_panic(entered, &result), "stage reader panic was not contained");
    });
    #[cfg(feature = "cuda")]
    {
        let normal = Case::new();
        normal.run(|plan, authority| {
            let fit = normal.issuer.connect().unwrap();
            let trainer = normal.open(plan, authority, &fit, false).unwrap();
            drop(trainer);
        });
        assert_eq!(trace.at(Call::Seed), 0, "linked tripwire: Flex seed");
        assert_eq!(trace.at(Call::Sync), 0, "linked tripwire: Flex sync");
        assert_eq!(trace.at(Call::NormalDrop), 0, "linked tripwire: normal Flex drop");
        assert_eq!(trace.at(Call::FailedDrop), 0, "linked tripwire: failed Flex drop");
    }
    assert_eq!(trace.calls(), 0);
    drop(trace);
    assert_early_stage_refusal();
}

fn assert_accelerator_tripwire_controls() {
    let trace = Tripwire::arm();
    assert!(matches!(discovery_control(), Err(Error::Admission("synthetic accelerator tripwire"))));
    assert_eq!(trace.calls(), 1, "linked tripwire: discovery");
    assert_eq!(trace.at(Call::Discovery), 1);
    loader_control().unwrap();
    assert_eq!(trace.at(Call::Loader), 1, "linked tripwire: loader");
    assert!(worker_unwind_control().is_err());
    assert_eq!(trace.at(Call::Worker), 1, "linked tripwire: worker");
    assert_eq!(trace.at(Call::Teardown), 1, "linked tripwire: unwind drop");
    #[cfg(feature = "cuda")]
    {
        use crate::trainer::accelerator::{guard_control, runtime_control};

        assert!(matches!(
            runtime_control(),
            Err(Error::Admission("synthetic accelerator tripwire"))
        ));
        assert_eq!(trace.at(Call::Runtime), 1, "linked tripwire: runtime");
        assert!(matches!(guard_control(), Err(Error::Admission("synthetic accelerator tripwire"))));
        assert_eq!(trace.at(Call::Guard), 1, "linked tripwire: guard");
    }
}

fn stage_with_panicking_reader(
    trainer: &mut Trainer,
    authority: &dyn AuthorityProvider,
) -> (bool, crate::Result<crate::admission::StagedShards>) {
    let mut entered = false;
    let result = trainer.stage::<std::io::Cursor<&[u8]>>(
        authority,
        Purpose::Train,
        |_, _| {
            entered = true;
            panic!("synthetic stage callback panic");
        },
        &mut no_cost,
    );
    (entered, result)
}

fn is_contained_stage_panic<T>(entered: bool, result: &crate::Result<T>) -> bool {
    entered && matches!(result, Err(Error::Journal("operation callback or model panicked")))
}

fn assert_early_stage_refusal() {
    let trace = Tripwire::arm();
    let case = Case::new();
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        deny(&case, json!("sample"), 0);
        let (entered, result) = stage_with_panicking_reader(&mut trainer, authority);
        assert!(result.is_err());
        assert!(!entered);
        assert!(!is_contained_stage_panic(entered, &result));
        assert_eq!(case.issuer.edit(|state| state.denied), 1);
    });
    assert_eq!(trace.calls(), 0);
    println!("linked tripwire: early refusal excluded");
}

fn deny(case: &Case, boundary: Value, accept: usize) {
    case.issuer.fault(Fault::Withdraw { boundary, accept });
}
