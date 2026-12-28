use std::collections::BTreeMap;

use crate::ledger::{
    Attempt, Cell, Cost, Outcome, ResourceRecord, dense_250m, reconcile, validate_timing,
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
    use crate::ledger::timing::{ResetEvidence, Side, TimedResult, execute, schedule};
    use std::cell::RefCell;
    let reset = ResetEvidence {
        allocation_sha256: "a".repeat(64),
        rng_sha256: "b".repeat(64),
        cache_sha256: "c".repeat(64),
        state_sha256: "d".repeat(64),
    };
    let pairs = schedule(18, "fixture", 7, 8, &reset).unwrap();
    assert_eq!(pairs, schedule(18, "fixture", 7, 8, &reset).unwrap());
    assert!((19..90).any(|seed| pairs != schedule(seed, "fixture", 7, 8, &reset).unwrap()));
    assert!(schedule(18, "fixture", 7, 5, &reset).is_err());
    assert!(validate_timing(7, &pairs).is_err());
    assert!(validate_timing(18, &pairs[..5]).is_err());
    let mut bad = pairs.clone();
    for pair in &mut bad {
        pair.candidate_first = true;
    }
    assert!(validate_timing(18, &bad).is_err());
    let mutable = RefCell::new(([3u8; 4], Vec::new()));
    let report = execute(
        18,
        &pairs,
        |pair, side| {
            mutable.borrow_mut().0 = [0; 4];
            if pair.pair == 1 && side == Side::Candidate {
                return Ok(ResetEvidence { cache_sha256: "e".repeat(64), ..reset.clone() });
            }
            Ok(reset.clone())
        },
        |pair, side| {
            let mut state = mutable.borrow_mut();
            assert_eq!(state.0, [0; 4]);
            state.0 = [9; 4];
            state.1.push((pair.pair, side));
            Ok(None)
        },
    )
    .unwrap();
    assert!(
        report[0]
            .results
            .iter()
            .all(|(_, trial)| matches!(trial, TimedResult::Completed { elapsed_ms: None }))
    );
    assert!(report[1].results.iter().any(|(_, trial)| matches!(trial, TimedResult::Failed(_))));
    assert!(!mutable.borrow().1.contains(&(1, Side::Candidate)));
    for observation in report {
        assert_eq!(
            observation.assignment.candidate_first,
            observation.results[0].0 == Side::Candidate
        );
    }
}

#[test]
fn million_token_state_projection() {
    let controls = dense_250m().unwrap();
    let shape = controls.baseline;
    let context: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../../../../experiments/princeps-context/pins.json"
    ))
    .unwrap();
    let tokenizer: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../../../../experiments/princeps-text/pin.json"
    ))
    .unwrap();
    let contexts = u128::from(context["native_minimum_input_tokens"].as_u64().unwrap());
    let answer = u128::from(context["answer_allowance_tokens"].as_u64().unwrap());
    assert_eq!((contexts, answer), (1_000_000, 32_768));
    let vocab = tokenizer["identity"]["vocab_size"].as_u64().unwrap() as usize;
    assert_eq!(vocab, 32_000);
    for control in [controls.baseline, controls.equal_weights, controls.equal_work] {
        assert_eq!(control.vocabulary, vocab);
    }
    assert_eq!(shape.weights, 248_523_264);
    assert_eq!(controls.equal_weights.weights, 248_523_264);
    assert_eq!(controls.equal_work.weights, 447_892_992);
    assert_eq!(shape.retained_state_bytes, 25_381_306_368);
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
