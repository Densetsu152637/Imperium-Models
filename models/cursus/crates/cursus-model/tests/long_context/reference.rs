//! Chunked, evicting and rolled-back sessions against the uncached full-sequence decoder.

use burn::tensor::{Device, Tensor};
use cursus_model::layers::Rope;
use cursus_model::long_context::{ContextError, NativeSession};
use cursus_model::looped::{LoopConfig, LoopLm, MiddleWeights, TokenTrace};

use super::accounting::RULE;

const IDS: [usize; 11] = [2, 11, 5, 13, 3, 6, 1, 9, 16, 4, 7];
const WINDOWS: [Option<usize>; 2] = [None, Some(3)];

pub fn config(window: Option<usize>, middle_weights: MiddleWeights) -> LoopConfig {
    LoopConfig {
        vocab: 17,
        width: 8,
        heads: 2,
        kv_heads: 1,
        head_dim: 4,
        ff: 12,
        middle_passes: 3,
        middle_weights,
        window,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-6,
    }
}

fn model(window: Option<usize>) -> LoopLm {
    LoopLm::new(config(window, MiddleWeights::Shared), &Device::flex()).unwrap()
}

fn values(tensor: Tensor<3>) -> Vec<f32> {
    tensor.into_data().try_into_vec::<f32>().unwrap()
}

/// Logits of every position from the uncached reference.
fn reference(model: &LoopLm, ids: &[usize]) -> Vec<f32> {
    values(model.forward(ids).unwrap().logits)
}

fn logits(traces: Vec<TokenTrace>) -> Vec<f32> {
    traces.into_iter().flat_map(|trace| values(trace.logits)).collect()
}

fn close(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len()
        && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 2e-4 + 1e-3 * b.abs())
}

fn run(session: &mut NativeSession, ids: &[usize]) -> Vec<f32> {
    logits(session.feed(session.position(), ids).unwrap())
}

#[test]
fn every_chunk_boundary_and_eviction_matches_the_reference() {
    for window in WINDOWS {
        let model = model(window);
        let want = reference(&model, &IDS);
        for first in 1..IDS.len() {
            for step in [1, 4] {
                let mut session = NativeSession::new(&model, 1, 64).unwrap();
                let mut got = run(&mut session, &IDS[..first]);
                for chunk in IDS[first..].chunks(step) {
                    got.extend(run(&mut session, chunk));
                }
                assert!(close(&got, &want), "window {window:?}, split {first}, step {step}");
                let kept = window.unwrap_or(IDS.len());
                let positions: Vec<_> =
                    session.state().tokens().iter().map(|token| token.lead.tag.position).collect();
                assert_eq!(positions, (IDS.len() - kept..IDS.len()).collect::<Vec<_>>());
            }
        }
    }
}

#[test]
fn rotations_stay_distinct_around_one_million_positions() {
    // The slowest pair of the decoder's f32 tables. Faster pairs separate neighbours at any
    // base, so only this one shows whether the window wraps.
    let device = Device::flex();
    let increasing = |base| {
        let phases = [0, 1, 47_117, 999_999, 1_000_000, 1_000_001, 1_032_767].map(|position| {
            let (cos, sin) =
                Rope::new(position, 1, RULE.head_dim, base, RULE.scale, &device).to_vecs();
            let slow = RULE.head_dim / 2 - 1;
            f64::from(sin[slow]).atan2(f64::from(cos[slow]))
        });
        phases.windows(2).all(|pair| pair[0] < pair[1])
    };
    assert!(increasing(RULE.base));
    assert!(!increasing(10_000.0));
}

#[test]
fn skipped_aliased_and_over_limit_chunks_change_nothing() {
    let model = model(None);
    let mut session = NativeSession::new(&model, 1, 6).unwrap();
    run(&mut session, &IDS[..4]);
    assert!(matches!(session.feed(5, &IDS[5..6]), Err(ContextError::Skipped { .. })));
    assert!(matches!(session.feed(3, &IDS[3..5]), Err(ContextError::Aliased { .. })));
    assert!(matches!(session.feed(4, &IDS[4..7]), Err(ContextError::OverLimit { .. })));
    assert_eq!(session.position(), 4);
    assert!(close(&run(&mut session, &IDS[4..6]), &reference(&model, &IDS[..6])[68..]));
}

#[test]
fn branches_and_requests_keep_their_prefixes_apart() {
    for window in WINDOWS {
        let model = model(window);
        let mut left = NativeSession::new(&model, 1, 64).unwrap();
        run(&mut left, &IDS[..5]);
        let mut right = left.clone();
        let mut other = NativeSession::new(&model, 2, 64).unwrap();
        for (a, b) in IDS[5..].iter().zip(IDS[5..].iter().rev()) {
            run(&mut left, &[*a]);
            run(&mut right, &[*b]);
            run(&mut other, &[*b]);
        }
        let mut branch: Vec<_> = IDS[..5].to_vec();
        branch.extend(IDS[5..].iter().rev());
        branch.push(8);
        assert!(close(&run(&mut right, &[8]), &reference(&model, &branch)[11 * 17..]));
        let mut main = IDS.to_vec();
        main.push(8);
        assert!(close(&run(&mut left, &[8]), &reference(&model, &main)[11 * 17..]));
        assert!(matches!(other.restore(&left.snapshot()), Err(ContextError::Loop(_))));
    }
}

#[test]
fn speculative_rollback_matches_never_having_speculated() {
    for window in WINDOWS {
        let model = model(window);
        let mut session = NativeSession::new(&model, 1, 64).unwrap();
        run(&mut session, &IDS[..5]);
        let snapshot = session.snapshot();
        run(&mut session, &[0, 0, 0, 0]);
        session.restore(&snapshot).unwrap();
        assert_eq!(session.position(), 5);
        assert!(close(&run(&mut session, &IDS[5..]), &reference(&model, &IDS)[5 * 17..]));
    }
}

#[test]
fn reset_forgets_the_request_and_its_snapshots() {
    let model = model(None);
    let mut session = NativeSession::new(&model, 1, 64).unwrap();
    run(&mut session, &IDS[..5]);
    let stale = session.snapshot();
    session.reset(1);
    assert_eq!(session.position(), 0);
    assert!(session.restore(&stale).is_err());
    assert!(close(&run(&mut session, &IDS[5..]), &reference(&model, &IDS[5..])));
}

#[test]
fn restart_from_saved_weights_replays_the_native_input() {
    let config = config(Some(3), MiddleWeights::Shared);
    let device = Device::flex();
    let before = LoopLm::new(config.clone(), &device).unwrap();
    let mut session = NativeSession::new(&before, 1, 64).unwrap();
    let first = run(&mut session, &IDS);
    let stale = session.snapshot();

    let weights = before.save_weights().unwrap();
    let after = LoopLm::restore_weights(config, weights, &device).unwrap();
    let mut restarted = NativeSession::new(&after, 1, 64).unwrap();
    // Device state does not survive a restart: it is rebuilt from the whole input.
    assert!(restarted.restore(&stale).is_err());
    assert!(matches!(restarted.feed(8, &IDS[8..]), Err(ContextError::Skipped { .. })));
    assert!(close(&run(&mut restarted, &IDS), &first));
}
