use std::cell::Cell as Clock;
use std::collections::BTreeMap;
use std::rc::Rc;

use serde_json::json;

use crate::{
    Error,
    checkpoint::{Checkpoint, ExpectedFrame, LockedJournal},
    ledger::{
        Cell, Cost, Outcome,
        evidence::{Assignment, AttemptLog, Completion, CreditMap, SubmittedCell, reconcile_logs},
    },
    manifest::{ArmId, sha256},
    state::{Observation, StopReason},
    trainer::TestFault,
};

use super::{
    fixtures::fixture,
    life::{no_cost, resume, signal, start, with_plan},
};

#[test]
fn durable_rows_charge_failure_without_crediting_it() {
    let mut data = fixture();
    data.run["schedule"]["steps"] = json!(1);
    let arm = ArmId::FixedSharedMiddle;
    with_plan(&data, |plan, authority, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trained");
        let mut failed = start(&plan, &authority, arm, &path).unwrap();
        assert!(
            failed
                .step(
                    &authority,
                    &staged,
                    &mut signal(|| Observation {
                        stop: Some(StopReason::Cancelled),
                        cost: Cost { spend_microusd: 3, ..Cost::default() },
                        ..Observation::default()
                    })
                )
                .is_err()
        );
        let mut fresh = start(&plan, &authority, arm, &path).unwrap();
        fresh
            .step(
                &authority,
                &staged,
                &mut signal(|| Observation {
                    cost: Cost { spend_microusd: 7, ..Cost::default() },
                    ..Observation::default()
                }),
            )
            .unwrap();
        let log = AttemptLog::read(&plan, &authority, arm, [2, 8], &path).unwrap();
        assert_eq!(log.records().len(), 4);
        let spans: Vec<_> = plan.input().record_shards.iter().zip(&plan.input().token_shards).flat_map(|(record,shard)| [
            json!({"shard_sha256":shard.sha256,"target_position":1,"source_id":record.source_ids[0],
                "source_extent":8,"start":0,"end":2,"literal":true}),
            json!({"shard_sha256":shard.sha256,"target_position":2,"source_id":record.source_ids[0],
                "source_extent":8,"start":2,"end":2,"literal":false}),
        ]).collect();
        let claims = serde_json::to_vec(&json!({
            "version":1,"plan_sha256":plan.digest(),"tokenizer_sha256":plan.input().tokenizer.sha256,
            "spans":spans
        })).unwrap();
        let credit = CreditMap::parse(&plan, &claims, &sha256(&claims)).unwrap();
        let cell = Cell {
            arm,
            task: "literal-copy".into(),
            length: 5,
            source: "synthetic-pack".into(),
            seed: 17,
            repeat: 0,
        };
        let assigned = [Assignment {
            cell: cell.clone(),
            run_sha256: plan.digest().into(),
            attempt_sha256: Some(log.fingerprint().into()),
            completion: Completion::OptimizerTarget,
        }];
        let submitted = BTreeMap::from([(
            cell.clone(),
            SubmittedCell::Attempted { plan: &plan, log: &log, credit: &credit, telemetry: None },
        )]);
        let report = reconcile_logs(&assigned, &submitted).unwrap();
        assert_eq!(report.denominators.attempts, 4);
        assert_eq!(report.denominators.cost_per_success_microusd, Some(10.0));
        assert_eq!(report.work[&cell].skipped_steps, 1);
        assert_eq!(report.work[&cell].auxiliary_loss_bits, 0);
        assert_eq!(report.resources[&cell].useful_source_bytes, 4);
        assert!(report.resources[&cell].throughput().is_none());
        assert!(
            report.outcomes[&cell].iter().any(|row| row.outcome == crate::ledger::Outcome::Retried)
        );
        assert_eq!(report.resources[&cell].batches.len(), 1);

        let wrong_key = Cell { seed: cell.seed + 1, ..cell.clone() };
        let wrong = [Assignment {
            cell: wrong_key.clone(),
            run_sha256: plan.digest().into(),
            attempt_sha256: Some(log.fingerprint().into()),
            completion: Completion::OptimizerTarget,
        }];
        let wrong_row = BTreeMap::from([(
            wrong_key,
            SubmittedCell::Attempted { plan: &plan, log: &log, credit: &credit, telemetry: None },
        )]);
        assert!(reconcile_logs(&wrong, &wrong_row).is_err());

        let second = Cell { repeat: cell.repeat + 1, ..cell.clone() };
        let duplicate = [
            Assignment {
                cell: cell.clone(),
                run_sha256: plan.digest().into(),
                attempt_sha256: Some(log.fingerprint().into()),
                completion: Completion::OptimizerTarget,
            },
            Assignment {
                cell: second.clone(),
                run_sha256: plan.digest().into(),
                attempt_sha256: Some(log.fingerprint().into()),
                completion: Completion::OptimizerTarget,
            },
        ];
        let reused = BTreeMap::from([
            (
                cell.clone(),
                SubmittedCell::Attempted {
                    plan: &plan,
                    log: &log,
                    credit: &credit,
                    telemetry: None,
                },
            ),
            (
                second,
                SubmittedCell::Attempted {
                    plan: &plan,
                    log: &log,
                    credit: &credit,
                    telemetry: None,
                },
            ),
        ]);
        assert!(reconcile_logs(&duplicate, &reused).is_err());
        let omitted = BTreeMap::from([(cell, SubmittedCell::Unrun { reason: "omitted".into() })]);
        assert!(reconcile_logs(&assigned, &omitted).is_err());
    });
}

#[test]
fn assignment_completion_requires_its_exact_event_even_after_reopen() {
    use super::life::{no_cost, resume};
    use crate::admission::Purpose;

    let mut data = fixture();
    data.run["schedule"]["steps"] = json!(1);
    let arm = ArmId::FixedSharedMiddle;
    with_plan(&data, |plan, auth, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state");
        let mut trainer = start(&plan, &auth, arm, &path).unwrap();
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
        let development = trainer
            .stage(&auth, Purpose::Evaluate, |id, len| data.read(id, len), &mut no_cost)
            .unwrap();
        assert!(
            trainer
                .evaluate(
                    &auth,
                    &development,
                    3,
                    2,
                    None,
                    &mut signal(|| Observation {
                        stop: Some(StopReason::Cancelled),
                        cost: Cost { spend_microusd: 9, ..Cost::default() },
                        ..Observation::default()
                    })
                )
                .is_err()
        );

        let claims = serde_json::to_vec(&json!({
            "version":1,"plan_sha256":plan.digest(),"tokenizer_sha256":plan.input().tokenizer.sha256,
            "spans":[]
        })).unwrap();
        let credit = CreditMap::parse(&plan, &claims, &sha256(&claims)).unwrap();
        let trial = &plan.run().trial;
        let cell = Cell {
            arm,
            task: trial.task.clone(),
            length: trial.length,
            source: trial.source.clone(),
            seed: plan.run().seeds.data,
            repeat: trial.repeat,
        };
        let report = |completion| {
            let log = AttemptLog::read(&plan, &auth, arm, [2, 8], &path).unwrap();
            let assigned = [Assignment {
                cell: cell.clone(),
                run_sha256: plan.digest().into(),
                attempt_sha256: Some(log.fingerprint().into()),
                completion,
            }];
            let rows = BTreeMap::from([(
                cell.clone(),
                SubmittedCell::Attempted {
                    plan: &plan,
                    log: &log,
                    credit: &credit,
                    telemetry: None,
                },
            )]);
            reconcile_logs(&assigned, &rows).unwrap()
        };

        let evaluation = Completion::Development { shard: 3, answer_tokens: 2 };
        assert_eq!(report(evaluation).denominators.completed, 0);
        assert_eq!(report(Completion::OptimizerTarget).denominators.completed, 1);
        let mut reopened = resume(&plan, &auth, arm, &path).unwrap();
        reopened.checkpoint(&auth, &mut no_cost).unwrap();
        assert_eq!(report(evaluation).denominators.completed, 0);
        reopened.evaluate(&auth, &development, 3, 1, None, &mut no_cost).unwrap();
        assert_eq!(report(evaluation).denominators.completed, 0);
        reopened.evaluate(&auth, &development, 3, 2, None, &mut no_cost).unwrap();
        reopened.checkpoint(&auth, &mut no_cost).unwrap();
        let accepted = report(evaluation);
        assert_eq!(accepted.denominators.completed, 1);
        assert_eq!(accepted.denominators.cost_per_success_microusd, Some(9.0));
    });
}

#[test]
fn optimizer_settlement_within_deadline_earns_completion() {
    optimizer_settlement(1, 99, Outcome::Completed);
}

#[test]
fn optimizer_settlement_timeout_keeps_the_target_step_without_completion() {
    optimizer_settlement(1, 101, Outcome::TimedOut);
}

#[test]
fn optimizer_settlement_timeout_keeps_the_intermediate_step_without_progress_credit() {
    optimizer_settlement(2, 101, Outcome::TimedOut);
}

fn optimizer_settlement(target_steps: u64, settled_ms: u64, expected: Outcome) {
    let mut data = fixture();
    data.run["schedule"]["steps"] = json!(target_steps);
    data.run["ceilings"]["fixed_shared_middle"]["wall_ms"] = json!(100);
    let arm = ArmId::FixedSharedMiddle;
    with_plan(&data, |plan, auth, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state");
        let mut trainer = start(&plan, &auth, arm, &path).unwrap();
        trainer.test_clock = Some(Rc::new(Clock::new(99)));
        trainer.fault = Some(TestFault::SettlementWall(settled_ms));
        let result = trainer.step(
            &auth,
            &staged,
            &mut signal(|| Observation {
                cost: Cost { spend_microusd: 7, ..Cost::default() },
                ..Observation::default()
            }),
        );
        let stop = (expected == Outcome::TimedOut).then_some(StopReason::Wall);
        match stop {
            Some(reason) => {
                assert!(matches!(result, Err(Error::Stop(actual)) if actual == reason));
                assert!(matches!(
                    trainer.checkpoint(&auth, &mut |_| panic!("stopped trainer performed work")),
                    Err(Error::Stop(StopReason::Cancelled))
                ));
                assert!(matches!(
                    resume(&plan, &auth, arm, &path),
                    Err(Error::Stop(StopReason::Wall))
                ));
            }
            None => result.unwrap(),
        }

        let frame = Checkpoint::read(&path).unwrap();
        assert_eq!(frame.header.state.step, 1);
        assert_eq!(&frame.header.state, trainer.state());
        assert_eq!(frame.header.state.cost.wall_ms, 99);
        assert!(frame.tensors.iter().any(|tensor| tensor.moment_step == 1));
        assert!(frame.tensors.iter().filter(|tensor| tensor.moment_step != 0).all(|tensor| {
            tensor.moment_step == 1
                && tensor.first.len() == tensor.weight.len()
                && tensor.second.len() == tensor.weight.len()
        }));

        let [live] = trainer.attempts() else { panic!("expected a single optimizer attempt") };
        assert_eq!(live.reason, stop, "live optimizer outcome lost the settlement stop");
        assert_eq!(live.cost.wall_ms, settled_ms);
        assert_eq!(live.frame_cost.unwrap().wall_ms, 99);
        assert_eq!(live.work, frame.header.state.work);
        assert_eq!(live.work.optimizer_steps, 1);
        assert_eq!(live.work.skipped_steps, 0);

        let log = AttemptLog::read(&plan, &auth, arm, [2, 8], &path).unwrap();
        assert_eq!(log.records().len(), 2);
        assert_eq!(log.records().last(), Some(live));
        {
            let locked =
                LockedJournal::open(&path, &plan, arm, [2, 8], ExpectedFrame::Any).unwrap();
            locked.rewrite_for_test(&path).unwrap();
        }
        if stop.is_none() {
            let mut reopened = resume(&plan, &auth, arm, &path).unwrap();
            assert_eq!(reopened.checkpoint(&auth, &mut no_cost).unwrap(), frame);
        }
        let rewritten = AttemptLog::read(&plan, &auth, arm, [2, 8], &path).unwrap();
        if stop.is_some() {
            assert_eq!(rewritten.fingerprint(), log.fingerprint());
        }
        assert_eq!(rewritten.records().get(1), Some(live));
        assert_settlement_report(&plan, arm, &rewritten, expected, settled_ms);
    });
}

fn assert_settlement_report(
    plan: &crate::admission::Plan,
    arm: ArmId,
    log: &AttemptLog,
    expected: Outcome,
    settled_ms: u64,
) {
    let spans: Vec<_> = plan
        .input()
        .record_shards
        .iter()
        .zip(&plan.input().token_shards)
        .map(|(record, shard)| {
            json!({"shard_sha256":shard.sha256,"target_position":1,
            "source_id":record.source_ids[0],"source_extent":8,"start":0,"end":2,"literal":true})
        })
        .collect();
    let claims = serde_json::to_vec(&json!({
        "version":1,"plan_sha256":plan.digest(),"tokenizer_sha256":plan.input().tokenizer.sha256,
        "spans":spans
    }))
    .unwrap();
    let credit = CreditMap::parse(plan, &claims, &sha256(&claims)).unwrap();
    let trial = &plan.run().trial;
    let cell = Cell {
        arm,
        task: trial.task.clone(),
        length: trial.length,
        source: trial.source.clone(),
        seed: plan.run().seeds.data,
        repeat: trial.repeat,
    };
    let assigned = [Assignment {
        cell: cell.clone(),
        run_sha256: plan.digest().into(),
        attempt_sha256: Some(log.fingerprint().into()),
        completion: Completion::OptimizerTarget,
    }];
    let submitted = BTreeMap::from([(
        cell.clone(),
        SubmittedCell::Attempted { plan, log, credit: &credit, telemetry: None },
    )]);
    let report = reconcile_logs(&assigned, &submitted).unwrap();
    let completed = expected == Outcome::Completed;
    assert_eq!(report.denominators.attempted, 1);
    assert_eq!(report.denominators.completed, usize::from(completed));
    assert_eq!(report.denominators.attempts, if completed { 4 } else { 2 });
    assert_eq!(report.denominators.cost.wall_ms, settled_ms);
    assert_eq!(report.denominators.cost.spend_microusd, 7);
    assert_eq!(report.denominators.cost_per_success_microusd, completed.then_some(7.0));
    assert_eq!(report.outcomes[&cell][1].outcome, expected);
    assert!(report.outcomes[&cell].iter().all(|event| event.outcome != Outcome::Retried));
    assert_eq!(report.work[&cell].optimizer_steps, 1);
    assert_eq!(report.work[&cell].skipped_steps, 0);
    assert_eq!(report.resources[&cell].useful_targets > 0, completed);
    assert_eq!(report.resources[&cell].useful_source_bytes > 0, completed);
}

#[test]
fn cumulative_wall_timeout_preserves_earlier_step_credit() {
    let mut data = fixture();
    data.run["schedule"]["steps"] = json!(2);
    data.run["ceilings"]["fixed_shared_middle"]["wall_ms"] = json!(100);
    // The second step visits a source range that the first step did not sample.
    data.run["seeds"]["data"] = json!(18);
    let arm = ArmId::FixedSharedMiddle;
    with_plan(&data, |plan, auth, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state");
        let mut trainer = start(&plan, &auth, arm, &path).unwrap();

        let clock = Rc::new(Clock::new(40));
        trainer.test_clock = Some(Rc::clone(&clock));
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
        assert_eq!(trainer.state().cost.wall_ms, 40);

        clock.set(59);
        trainer.fault = Some(TestFault::SettlementWall(61));
        assert!(matches!(
            trainer.step(&auth, &staged, &mut no_cost),
            Err(Error::Stop(StopReason::Wall))
        ));
        let frame = Checkpoint::read(&path).unwrap();
        assert_eq!(&frame.header.state, trainer.state());
        assert_eq!(frame.header.state.step, 2);
        assert_eq!(frame.header.state.cost.wall_ms, 99);
        assert_eq!(frame.header.state.work.optimizer_steps, 2);
        assert!(frame.tensors.iter().any(|tensor| tensor.moment_step == 2));

        assert!(matches!(resume(&plan, &auth, arm, &path), Err(Error::Stop(StopReason::Wall))));
        let log = AttemptLog::read(&plan, &auth, arm, [2, 8], &path).unwrap();
        let [_, first, second] = log.records() else {
            panic!("expected start and two optimizer attempts")
        };
        assert_eq!(trainer.attempts(), &log.records()[1..]);
        assert_eq!(first.reason, None);
        assert_eq!(first.cost.wall_ms, 40);
        assert_eq!(second.reason, Some(StopReason::Wall));
        assert_eq!(second.frame_cost.unwrap().wall_ms, 59);
        assert_eq!(second.cost.wall_ms, 61);
        assert!(
            second
                .samples
                .iter()
                .any(|late| first.samples.iter().all(|on_time| on_time.index != late.index))
        );

        let credited_targets = u64::try_from(first.work.target_tokens).unwrap();
        assert_cumulative_timeout_report(&plan, arm, &log, credited_targets);
    });
}

fn assert_cumulative_timeout_report(
    plan: &crate::admission::Plan,
    arm: ArmId,
    log: &AttemptLog,
    credited_targets: u64,
) {
    let spans: Vec<_> = plan
        .input()
        .record_shards
        .iter()
        .zip(&plan.input().token_shards)
        .map(|(record, shard)| {
            json!({"shard_sha256":shard.sha256,"target_position":1,
            "source_id":record.source_ids[0],"source_extent":8,"start":0,"end":2,"literal":true})
        })
        .collect();
    let claims = serde_json::to_vec(&json!({
        "version":1,"plan_sha256":plan.digest(),"tokenizer_sha256":plan.input().tokenizer.sha256,
        "spans":spans
    }))
    .unwrap();
    let credit = CreditMap::parse(plan, &claims, &sha256(&claims)).unwrap();
    let trial = &plan.run().trial;
    let cell = Cell {
        arm,
        task: trial.task.clone(),
        length: trial.length,
        source: trial.source.clone(),
        seed: plan.run().seeds.data,
        repeat: trial.repeat,
    };
    let assigned = [Assignment {
        cell: cell.clone(),
        run_sha256: plan.digest().into(),
        attempt_sha256: Some(log.fingerprint().into()),
        completion: Completion::OptimizerTarget,
    }];
    let submitted = BTreeMap::from([(
        cell.clone(),
        SubmittedCell::Attempted { plan, log, credit: &credit, telemetry: None },
    )]);

    let report = reconcile_logs(&assigned, &submitted).unwrap();
    assert_eq!(report.denominators.attempted, 1);
    assert_eq!(report.denominators.attempts, 3);
    assert_eq!(report.denominators.completed, 0);
    assert_eq!(report.denominators.cost.wall_ms, 101);
    assert_eq!(report.denominators.cost_per_success_microusd, None);
    assert_eq!(report.outcomes[&cell][1].outcome, Outcome::Progress);
    assert_eq!(report.outcomes[&cell][2].outcome, Outcome::TimedOut);
    assert_eq!(report.work[&cell].optimizer_steps, 2);
    assert_eq!(report.work[&cell].skipped_steps, 0);
    assert!(credited_targets > 0);
    assert_eq!(report.resources[&cell].useful_targets, credited_targets);
    assert_eq!(report.resources[&cell].useful_source_bytes, 4);
}
