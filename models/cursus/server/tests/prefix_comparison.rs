//! Measure prefix reuse on the same ordered chat turns with two packing strategies.

mod common;

use common::{engine, request, tiny_ncm_config};
use cursus_server::chat::{Message, Role, ToolDef, encode_aligned_prefix, render};
use cursus_server::engine::{Backend, Engine};
use cursus_server::sampling::SamplingParams;

fn cached_tokens(engine: &Engine, prompt: Vec<u32>, boundary: usize) -> usize {
    let mut job = request(prompt, 1, SamplingParams::GREEDY);
    job.stable_prefix = boundary;
    engine.generate(job, &mut |_| true).unwrap().cached_tokens
}

#[test]
fn compare_prefix_hits_over_fifty_suffixes() {
    let left = engine(tiny_ncm_config(), 512);
    let aligned = engine(tiny_ncm_config(), 512);
    let vocab = aligned.vocab();
    let unit = aligned.info().unit;
    let system = Message::new(Role::System, "Answer using the configured tools.");
    let tools = [ToolDef {
        name: "lookup".into(),
        description: "Search".into(),
        parameters: serde_json::json!({"type": "object"}),
    }];
    let prefix = render(std::slice::from_ref(&system), &tools, false);
    let system_tokens = vocab.encode(&prefix).unwrap();
    let mut left_hits = 0;
    let mut aligned_hits = 0;
    for length in 1..=50 {
        let turns = [system.clone(), Message::new(Role::User, "x".repeat(length))];
        let plain = vocab.encode(&render(&turns, &tools, true)).unwrap();
        assert!(plain.starts_with(&system_tokens));
        let pad = plain.len().next_multiple_of(unit) - plain.len();
        let mut padded = vec![vocab.ids.pad; pad];
        padded.extend(plain);
        // Give the baseline every complete concept within its padded system turn.
        let boundary = (pad + system_tokens.len()) / unit * unit;
        assert!(boundary > 0);
        let baseline = cached_tokens(&left, padded, boundary);
        let (prompt, end) = encode_aligned_prefix(vocab, &turns, &tools, unit).unwrap();
        let reused = cached_tokens(&aligned, prompt, end);
        left_hits += usize::from(baseline > 0);
        aligned_hits += usize::from(reused > 0);
        if length == 1 {
            assert_eq!((baseline, reused), (0, 0));
        } else {
            assert!(reused >= end, "suffix {length} reused {reused} of {end} prefix tokens");
        }
    }

    println!("packing | cache hits | requests");
    println!("left-padded | {left_hits} | 50");
    println!("aligned | {aligned_hits} | 50");
    assert_eq!(aligned_hits, 49);
    assert!(aligned_hits > left_hits);
}
