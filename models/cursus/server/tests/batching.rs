//! Continuous batching (`--parallel N`): concurrent requests on tiny CPU models give the
//! tokens the sequential engine gives, identical prompts are prefilled once and forked, and the
//! slots report their state.

mod common;

use std::sync::Arc;
use std::thread;

use common::{
    engine as sequential, engine_with_slots, request, tiny_ncm_config, tiny_ncm_v2_config,
    tiny_tok_config, tiny_tok_v2_config, vocab,
};
use cursus_server::engine::{Backend, DecodePath, Engine, GenStats};
use cursus_server::sampling::SamplingParams;

fn prompt(text: &str) -> Vec<u32> {
    vocab().encode(text).unwrap()
}

fn run(engine: &Engine, text: &str, max: usize, sampling: SamplingParams) -> (Vec<u32>, GenStats) {
    let mut tokens = Vec::new();
    let stats = engine
        .generate(request(prompt(text), max, sampling), &mut |t| {
            tokens.push(t);
            true
        })
        .unwrap();
    (tokens, stats)
}

/// Every request of `jobs` at once from its own thread.
fn concurrently(
    engine: &Arc<Engine>,
    jobs: &[(&'static str, usize, SamplingParams)],
) -> Vec<(Vec<u32>, GenStats)> {
    let handles: Vec<_> = jobs
        .iter()
        .map(|&(text, max, sampling)| {
            let engine = engine.clone();
            thread::spawn(move || run(&engine, text, max, sampling))
        })
        .collect();
    handles.into_iter().map(|h| h.join().expect("a request thread")).collect()
}

const PROMPTS: [&str; 4] = [
    "the quick brown fox",
    "jumps over the lazy dog, twice over",
    "a",
    "lorem ipsum dolor sit amet, consectetur adipiscing elit",
];

#[test]
fn batched_requests_decode_what_sequential_ones_do() {
    for config in [tiny_tok_config(), tiny_ncm_config(), tiny_tok_v2_config(), tiny_ncm_v2_config()]
    {
        let one = sequential(config.clone(), 256);
        let want: Vec<Vec<u32>> =
            PROMPTS.iter().map(|p| run(&one, p, 20, SamplingParams::GREEDY).0).collect();
        let batched = Arc::new(engine_with_slots(config, 256, 3));
        let jobs: Vec<_> = PROMPTS.iter().map(|&p| (p, 20, SamplingParams::GREEDY)).collect();
        let got = concurrently(&batched, &jobs);
        for ((tokens, stats), want) in got.iter().zip(&want) {
            assert_eq!(tokens, want);
            assert_eq!(stats.path, DecodePath::Batched);
            assert_eq!(tokens.len(), stats.completion_tokens);
        }
        // Four requests on three slots: one waited, and some steps batched several rows.
        assert!(got.iter().any(|(_, s)| s.mean_batch > 1.0));
        let report = batched.slots().expect("a batching engine reports its slots");
        assert_eq!(report.slots.len(), 3);
        assert_eq!(report.served, 4);
        assert!(report.slots.iter().all(|s| s.state == "idle"));
        assert_eq!(report.queued, 0);
    }
}

#[test]
fn identical_prompts_are_prefilled_once_and_forked() {
    let sampled =
        |seed| SamplingParams { temperature: 0.7, top_k: 0, top_p: 0.95, seed: Some(seed) };
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let one = sequential(config.clone(), 256);
        let text = "the same prompt for every sample";
        let want: Vec<Vec<u32>> = (0..3).map(|s| run(&one, text, 16, sampled(s)).0).collect();
        let batched = Arc::new(engine_with_slots(config, 256, 3));
        let jobs: Vec<_> = (0..3).map(|s| (text, 16, sampled(s))).collect();
        let got = concurrently(&batched, &jobs);
        // Each sample is its seed's sequential output.
        for ((tokens, _), want) in got.iter().zip(&want) {
            assert_eq!(tokens, want);
        }
        let forks = got.iter().filter(|(_, s)| s.forked).count();
        let report = batched.slots().expect("slots");
        assert_eq!(report.forks as usize, forks);
        // (Whether a request is forked depends on its arrival: one that arrives while an equal
        // prompt is prefilling is; one that arrives later reuses a kept prefix or prefills.)
        for (_, stats) in got.iter().filter(|(_, s)| s.forked) {
            assert_eq!(stats.cached_tokens, stats.prompt_tokens);
        }
    }
}

#[test]
fn a_slot_reuses_its_kept_prefix() {
    let batched = engine_with_slots(tiny_tok_config(), 256, 2);
    let (first, _) = run(&batched, "a prompt and then", 8, SamplingParams::GREEDY);
    let longer = format!("a prompt and then{}", vocab().decode(&first));
    let (_, stats) = run(&batched, &longer, 4, SamplingParams::GREEDY);
    assert!(stats.cached_tokens > 0, "the second turn starts from the first one's cache");
}

#[test]
fn aligned_chat_prefix_is_stable_and_reused_across_fifty_suffixes() {
    use cursus_server::chat::{Message, Role, ToolDef, encode_aligned_prefix};

    let aligned = engine_with_slots(tiny_ncm_config(), 512, 2);
    let standard = engine_with_slots(tiny_ncm_config(), 512, 2);
    let vocab = aligned.vocab();
    let unit = aligned.info().unit;
    let system = Message::new(Role::System, "Answer using the configured tools.");
    let tools = [ToolDef {
        name: "lookup".into(),
        description: "Search".into(),
        parameters: serde_json::json!({"type": "object"}),
    }];
    let prefix = cursus_server::chat::render(std::slice::from_ref(&system), &tools, false);
    let eoc_at = vocab.encode(&prefix).unwrap().len();
    let prefix_end = (eoc_at + 1).div_ceil(unit) * unit;
    let mut expected = None;
    let mut aligned_hits = 0;
    let mut standard_hits = 0;
    for length in 1..=50 {
        let messages = [system.clone(), Message::new(Role::User, "x".repeat(length))];
        let (prompt, stable_prefix) =
            encode_aligned_prefix(vocab, &messages, &tools, unit).unwrap();
        assert_eq!(stable_prefix, prefix_end);
        assert_eq!(prompt[eoc_at], vocab.ids.eoc);
        assert!(prompt[eoc_at + 1..prefix_end].iter().all(|&id| id == vocab.ids.pad));
        let prefix = &prompt[..prefix_end];
        assert_eq!(prefix, expected.get_or_insert_with(|| prefix.to_vec()).as_slice());

        let mut job = request(prompt, 1, SamplingParams::GREEDY);
        job.stable_prefix = stable_prefix;
        let stats = aligned.generate(job, &mut |_| true).unwrap();
        aligned_hits += usize::from(stats.cached_tokens > 0);
        let plain = cursus_server::chat::render(&messages, &tools, true);
        let (_, plain_stats) = run(&standard, &plain, 1, SamplingParams::GREEDY);
        standard_hits += usize::from(plain_stats.cached_tokens > 0);
        if length > 1 {
            assert!(stats.cached_tokens >= prefix_end);
        }
    }
    eprintln!(
        "packing | cache hits / 50\nstandard | {standard_hits} / 50\naligned | {aligned_hits} / 50"
    );
}

#[test]
fn cancelling_a_running_request_releases_the_slot() {
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::time::Duration;

    let engine = Arc::new(sequential(tiny_tok_config(), 512));
    let job = request(prompt("begin a long response"), 256, SamplingParams::GREEDY);
    let cancel = job.cancel.clone();
    let (started, running) = mpsc::sync_channel(1);
    let (resume, paused) = mpsc::sync_channel(1);
    let (finished, released) = mpsc::sync_channel(1);
    let worker = Arc::clone(&engine);
    thread::spawn(move || {
        let mut first = true;
        let stats = worker.generate(job, &mut |_| {
            if first {
                first = false;
                started.send(()).unwrap();
                paused.recv().unwrap();
            }
            true
        });
        finished.send(stats).unwrap();
    });
    let deadline = Duration::from_secs(10);
    running.recv_timeout(deadline).expect("generation started");
    cancel.store(true, Ordering::Relaxed);
    resume.send(()).unwrap();
    let cancelled = released.recv_timeout(deadline).expect("slot released").unwrap();
    assert_eq!(cancelled.finish, cursus_server::engine::Finish::Stop);
    let (completed, next) = mpsc::sync_channel(1);
    thread::spawn(move || {
        completed.send(run(&engine, "a new request", 1, SamplingParams::GREEDY).1).unwrap();
    });
    assert_eq!(next.recv_timeout(deadline).unwrap().completion_tokens, 1);
}

#[test]
fn timings_report_the_batch() {
    let batched = engine_with_slots(tiny_tok_config(), 256, 2);
    let (_, stats) = run(&batched, "timings", 4, SamplingParams::GREEDY);
    let timings = cursus_server::api::timings_json(&stats, 0);
    assert_eq!(timings["decode_path"], "batched");
    assert!(timings["queue_ms"].as_f64().is_some());
    assert_eq!(timings["mean_batch"].as_f64(), Some(1.0));
    assert_eq!(timings["forked"], false);
}
