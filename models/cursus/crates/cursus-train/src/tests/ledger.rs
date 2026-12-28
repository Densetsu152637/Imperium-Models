use std::collections::BTreeMap;

use crate::ledger::{
    Attempt, Cell, Cost, Outcome, ResourceRecord, TimingPair, dense_250m, reconcile,
    validate_timing,
};
use crate::manifest::ArmId;

#[test]
fn ledger_250m_controls() {
    let controls = dense_250m().unwrap();
    assert!((245_000_000..=255_000_000).contains(&controls.baseline.weights));
    assert!(!controls.attribution_withheld());
    let mut bad = controls;
    bad.equal_weights.weights = 220_000_000;
    assert!(bad.attribution_withheld());
    let mut bad = controls;
    bad.equal_work.work *= 2;
    assert!(bad.attribution_withheld());
}

#[test]
fn ledger_rejects_omitted_cells() {
    let a = Cell {
        arm: ArmId::FixedSharedMiddle,
        task: "copy".into(),
        length: 8,
        source: "a".into(),
        seed: 7,
        repeat: 0,
    };
    let b = Cell { source: "b".into(), ..a.clone() };
    let attempt = Attempt {
        outcome: Outcome::TimedOut,
        reason: "deadline".into(),
        cost: Cost { spend_microusd: 3, ..Cost::default() },
    };
    let completed = Attempt {
        outcome: Outcome::Completed,
        reason: String::new(),
        cost: Cost { spend_microusd: 5, ..Cost::default() },
    };
    let entries = BTreeMap::from([(a.clone(), vec![attempt.clone(), completed])]);
    assert!(reconcile(&[a.clone(), b.clone()], &entries).is_err());
    let mut entries = entries;
    entries.insert(
        b.clone(),
        vec![Attempt { outcome: Outcome::Unrun, reason: "stopped".into(), cost: Cost::default() }],
    );
    let report = reconcile(&[a, b], &entries).unwrap();
    assert_eq!((report.assigned, report.attempted, report.completed), (2, 1, 1));
    assert_eq!((report.attempts, report.cost_per_success_microusd), (2, Some(8.0)));
}

#[test]
fn resource_record_complete() {
    let record = ResourceRecord::synthetic(ArmId::FixedSharedMiddle, &[8, 5], 3, 14).unwrap();
    assert!(record.validate().is_ok());
    assert!(record.throughput().is_none());
    assert_eq!(record.useful_source_bytes, 14);
    let mut missing = record;
    missing.lengths.clear();
    assert!(missing.validate().is_err());
}

#[test]
fn timing_schedule_balanced() {
    let base = TimingPair {
        source: "fixture".into(),
        seed: 7,
        pair: 0,
        candidate_first: false,
        reset_sha256: "a".repeat(64),
    };
    let schedule: Vec<_> = (0..6)
        .map(|pair| TimingPair { pair, candidate_first: pair % 2 == 1, ..base.clone() })
        .collect();
    assert!(validate_timing(9, &schedule).is_ok());
    assert!(validate_timing(7, &schedule).is_err());
    assert!(validate_timing(9, &schedule[..5]).is_err());
    let mut bad = schedule;
    bad[0].candidate_first = true;
    assert!(validate_timing(9, &bad).is_err());
}

#[test]
fn million_token_state_projection() {
    let shape = dense_250m().unwrap().baseline;
    let contexts = 1_000_000_u128;
    let answer = 8192_u128;
    let six_blocks = 6;
    let eight_kv_heads = 8;
    let width_per_head = 64;
    let key_and_value = 2;
    let f32_bytes = 4;
    assert_eq!(shape.retained_positions as u128, contexts + answer);
    assert_eq!(
        shape.retained_state_bytes,
        (contexts + answer)
            * six_blocks
            * eight_kv_heads
            * width_per_head
            * key_and_value
            * f32_bytes
    );
}
