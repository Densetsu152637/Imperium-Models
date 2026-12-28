use std::collections::BTreeMap;

use serde_json::json;

use crate::{
    ledger::{
        Cell, Cost,
        evidence::{Assignment, AttemptLog, CreditMap, SubmittedCell, reconcile_logs},
    },
    manifest::{ArmId, sha256},
    state::{Observation, StopReason},
};

use super::{
    fixtures::fixture,
    life::{signal, start, with_plan},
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
            },
            Assignment {
                cell: second.clone(),
                run_sha256: plan.digest().into(),
                attempt_sha256: Some(log.fingerprint().into()),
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
