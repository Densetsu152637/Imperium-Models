//! Self-drafting (arm 8f) on the model side: the mask embedding and adapter leave the
//! autoregressive and check passes bit-identical, a self-drafted reply at temperature 0 equals
//! the path's greedy reply, and a round's record is what the passes did.
//!
//! Runs on CUDA with `--features cuda,train`, and on the CPU backend without features. The tests
//! share the device's random stream (weight init), so they run one at a time.

use burn::tensor::Device;
use ncm_model::hybrid::{DecodeOptions, Hooks, HybridLm, HybridSession};
use ncm_model::{tiny_hybrid, tiny_v2};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(all(feature = "cuda", feature = "train"))]
fn test_device() -> Device {
    Device::cuda(0)
}

#[cfg(not(all(feature = "cuda", feature = "train")))]
fn test_device() -> Device {
    Device::flex()
}

struct Setup {
    model: HybridLm,
    device: Device,
    stream: Vec<i32>,
    l: usize,
}

fn setup() -> Setup {
    let mut cfg = tiny_hybrid(tiny_v2(2, 2, 4));
    cfg.hybrid.as_mut().expect("hybrid").draft_rank = 4;
    let device = test_device();
    device.seed(24);
    let model = HybridLm::new(&cfg, &device);
    let l = cfg.hybrid.as_ref().expect("hybrid").block;
    let stream: Vec<i32> =
        (0..8 * l).map(|i| ((i * 7919 + i / 3) % cfg.vocab_size) as i32).collect();
    Setup { model, device, stream, l }
}

fn greedy_ar() -> DecodeOptions {
    DecodeOptions { ar_only: true, ..DecodeOptions::default() }
}

fn self_draft() -> DecodeOptions {
    DecodeOptions { self_draft: true, ..DecodeOptions::default() }
}

/// The adapter changes nothing on a pass without mask positions: the autoregressive rows of a
/// model with it and of the same weights without it are bit-identical.
#[test]
fn the_adapter_leaves_the_autoregressive_rows_bit_identical() {
    let _s = serial();
    let s = setup();
    assert!(s.model.has_draft() && s.model.draft_params() > 0);
    let bare = s.model.clone().without_draft();
    assert!(!bare.has_draft() && bare.draft_params() == 0);
    for offset in [0, 3, s.l - 1] {
        let prompt = &s.stream[..2 * s.l + offset];
        let rows = |m: &HybridLm| {
            let mut session = HybridSession::new(m, 8 * s.l, &s.device);
            session.prefill(m, prompt);
            let inputs: Vec<i32> = s.stream[2 * s.l..2 * s.l + offset].to_vec();
            session.ar_logprobs(m, &inputs)
        };
        assert!(rows(&s.model) == rows(&bare), "offset {offset}: rows differ");
    }
}

/// A self-drafted reply at temperature 0 equals the autoregressive greedy reply token for token,
/// from every offset in a block; each round's record is consistent with the stream.
#[test]
fn a_self_drafted_reply_equals_the_greedy_reply() {
    let _s = serial();
    let s = setup();
    let reply = 3 * s.l;
    for offset in 0..s.l {
        let prompt = &s.stream[..2 * s.l + offset];
        let mut ar = HybridSession::new(&s.model, 8 * s.l, &s.device);
        ar.prefill(&s.model, prompt);
        let (want, _) = ar.generate_reply(&s.model, reply, &greedy_ar(), &mut Hooks::default());

        let mut session = HybridSession::new(&s.model, 8 * s.l, &s.device);
        session.prefill(&s.model, prompt);
        let (got, stats) =
            session.generate_reply(&s.model, reply, &self_draft(), &mut Hooks::default());
        assert_eq!(got, want, "offset {offset}");
        let mut produced = 0;
        for block in &stats {
            assert_eq!(block.generator_runs, 0, "no generator in self-drafting");
            // A round at the block's last position has only its own token: no check pass.
            let lone = block.draft_rounds.iter().filter(|r| r.0 + 1 == s.l).count();
            assert_eq!(block.check_passes + lone, block.draft_rounds.len());
            let mut at = block.known;
            for &(start, rejection) in &block.draft_rounds {
                assert_eq!(start, at, "a round starts where the previous one ended");
                assert!(rejection >= start && rejection <= s.l);
                // The pass's own token follows an accepted run unless the block ended.
                at = (rejection + 1).min(s.l);
            }
            produced += at - block.known;
        }
        // The last block may stop short of its rounds' end (the reply limit truncates).
        assert!(produced >= reply);
    }
}

/// With acceptance forced by a hook the round records are exactly the hand values, and an
/// accepted position's token is the draft pass's.
#[test]
fn forced_acceptance_gives_the_hand_rounds() {
    let _s = serial();
    let s = setup();
    let prompt = &s.stream[..2 * s.l];
    let mut session = HybridSession::new(&s.model, 8 * s.l, &s.device);
    session.prefill(&s.model, prompt);
    // Round 0 accepts positions 0, 1, 2 and rejects at 3; round 1 (starting at 4) accepts
    // positions 4 and 5 and rejects at 6; round 2 (starting at 7) accepts the last position.
    let mut accept = |round: usize, position: usize| match round {
        0 => position < 3,
        1 => position < 6,
        _ => true,
    };
    let mut hooks = Hooks { accept: Some(&mut accept), ..Hooks::default() };
    let out = session.decode_block(&s.model, s.l, &self_draft(), &mut hooks);
    assert_eq!(out.stats.draft_rounds, vec![(0, 3), (4, 6), (7, 8)]);
    assert_eq!(out.tokens.len(), s.l);
}

/// A round's first token is the autoregressive path's own, sampled from its row and never put to
/// the acceptance test; only the drafts after it are, at every temperature.
#[test]
fn a_rounds_first_token_is_not_a_draft() {
    let _s = serial();
    let s = setup();
    let prompt = &s.stream[..2 * s.l];
    for temperature in [0.0, 0.8] {
        let mut session = HybridSession::new(&s.model, 8 * s.l, &s.device);
        session.prefill(&s.model, prompt);
        let mut tested: Vec<(usize, usize)> = Vec::new();
        // Reject at the second draft of each round, so a block takes several rounds.
        let mut starts: Vec<usize> = Vec::new();
        let mut reject_second = |round: usize, position: usize| {
            tested.push((round, position));
            if starts.len() <= round {
                starts.push(position - 1);
            }
            position != starts[round] + 2
        };
        let mut hooks = Hooks { accept: Some(&mut reject_second), ..Hooks::default() };
        let opts = DecodeOptions { temperature, seed: 9, ..self_draft() };
        let out = session.decode_block(&s.model, s.l, &opts, &mut hooks);
        assert!(!tested.is_empty());
        for &(round, position) in &tested {
            let (start, _) = out.stats.draft_rounds[round];
            assert!(
                position > start,
                "T = {temperature}: position {position} of round {round} (start {start}) was tested"
            );
        }
        // Each round accepted its first token plus one draft, then rejected the second.
        for &(start, rejection) in &out.stats.draft_rounds {
            assert!(rejection == start + 2 || rejection == s.l, "{start} -> {rejection}");
        }
    }
}
