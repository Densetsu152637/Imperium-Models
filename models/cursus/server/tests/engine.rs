//! The generation loop on tiny random models (CPU): both architectures, sampling, limits,
//! context handling and constrained tool calls.

mod common;

use std::sync::Arc;

use common::{
    engine as build, request, tiny_ncm_config, tiny_ncm_v2_config, tiny_tok_config,
    tiny_tok_v2_config, vocab,
};
use cursus_server::constrain::ToolCallGuard;
use cursus_server::engine::{Backend, Engine, EngineError, Finish, GenRequest};
use cursus_server::sampling::SamplingParams;

fn prompt(text: &str) -> Vec<u32> {
    vocab().encode(text).unwrap()
}

fn run(engine: &Engine, request: GenRequest) -> (Vec<u32>, cursus_server::engine::GenStats) {
    let mut tokens = Vec::new();
    let stats = engine
        .generate(request, &mut |t| {
            tokens.push(t);
            true
        })
        .unwrap();
    (tokens, stats)
}

#[test]
fn both_models_decode_and_stop_at_the_token_limit() {
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let engine = build(config, 256);
        let (tokens, stats) =
            run(&engine, request(prompt("hello world"), 10, SamplingParams::GREEDY));
        assert_eq!(tokens.len(), stats.completion_tokens);
        assert!(stats.completion_tokens <= 10 && stats.completion_tokens > 0);
        assert_eq!(stats.prompt_tokens, 11);
        assert!(stats.prompt_s > 0.0);
        if stats.finish == Finish::Length {
            assert_eq!(stats.completion_tokens, 10);
        }
        assert!(tokens.iter().all(|&t| (t as usize) < 272));
    }
}

#[test]
fn greedy_decoding_is_deterministic_and_repeatable_across_requests() {
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let engine = build(config, 256);
        let first = run(&engine, request(prompt("abcdefgh"), 24, SamplingParams::GREEDY)).0;
        let second = run(&engine, request(prompt("abcdefgh"), 24, SamplingParams::GREEDY)).0;
        assert_eq!(first, second, "the caches are reset between requests");
        // Another prompt in between does not leak into the next run.
        run(&engine, request(prompt("something else entirely"), 5, SamplingParams::GREEDY));
        assert_eq!(first, run(&engine, request(prompt("abcdefgh"), 24, SamplingParams::GREEDY)).0);
    }
}

#[test]
fn v2_models_decode_and_reset_between_requests() {
    // Prompts long enough that retrieval selects blocks and DeltaNet spans several chunks.
    for config in [tiny_tok_v2_config(), tiny_ncm_v2_config()] {
        let engine = build(config, 256);
        let text = "the quick brown fox jumps over the lazy dog, twice: the quick brown fox";
        let (first, stats) = run(&engine, request(prompt(text), 12, SamplingParams::GREEDY));
        assert!(stats.completion_tokens > 0);
        let (second, _) = run(&engine, request(prompt(text), 12, SamplingParams::GREEDY));
        assert_eq!(first, second, "a request must not see the previous one's state");
    }
}

#[test]
fn a_seed_makes_sampled_decoding_repeatable() {
    let params = SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, seed: Some(11) };
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let engine = build(config, 256);
        let a = run(&engine, request(prompt("seed"), 20, params)).0;
        let b = run(&engine, request(prompt("seed"), 20, params)).0;
        let other =
            run(&engine, request(prompt("seed"), 20, SamplingParams { seed: Some(12), ..params }))
                .0;
        assert_eq!(a, b);
        assert_ne!(a, other);
    }
}

/// Prompts of any length: a trailing partial concept starts the first decoded one, and a
/// prompt shorter than one concept is padded to one.
#[test]
fn the_ncm_serves_prompts_that_are_not_whole_concepts() {
    let engine = build(tiny_ncm_config(), 256);
    // 1 to 5 tokens: all valid even though k = 4.
    for n in 1..=5 {
        let text: String = "abcde".chars().take(n).collect();
        let (_, stats) = run(&engine, request(prompt(&text), 4, SamplingParams::GREEDY));
        assert_eq!(stats.prompt_tokens, n);
    }
}

#[test]
fn the_context_is_enforced() {
    let tok = build(tiny_tok_config(), 32);
    assert!(matches!(
        tok.generate(request(vec![20; 40], 4, SamplingParams::GREEDY), &mut |_| true),
        Err(EngineError::ContextExceeded { prompt: 40, ctx: 32 })
    ));
    assert!(matches!(
        tok.generate(request(Vec::new(), 4, SamplingParams::GREEDY), &mut |_| true),
        Err(EngineError::EmptyPrompt)
    ));
    // A prompt that nearly fills the context stops with `length` at the end of it.
    let (tokens, stats) = run(&tok, request(vec![65; 30], usize::MAX, SamplingParams::GREEDY));
    assert!(30 + tokens.len() <= 33, "{} tokens", tokens.len());
    if stats.finish == Finish::Length {
        assert!(30 + tokens.len() >= 32);
    }

    let ncm = build(tiny_ncm_config(), 32);
    assert!(matches!(
        ncm.generate(request(vec![20; 33], 4, SamplingParams::GREEDY), &mut |_| true),
        Err(EngineError::ContextExceeded { .. })
    ));
    let (tokens, _) = run(&ncm, request(vec![65; 30], usize::MAX, SamplingParams::GREEDY));
    assert!(tokens.len() <= 8, "{} tokens", tokens.len());
}

#[test]
fn contexts_too_small_for_the_model_are_refused() {
    let options = |ctx| cursus_server::engine::EngineOptions {
        config: tiny_ncm_config(),
        ctx,
        device: cursus_server::engine::make_device(
            cursus_server::engine::DeviceChoice::Cpu,
            burn::tensor::FloatDType::F32,
        )
        .unwrap(),
        device_name: "cpu".into(),
        dtype: burn::tensor::FloatDType::F32,
        weights: None,
        seed: 0,
        prefill_chunk: 16,
        speculate: false,
        prefix_reuse: true,
        warmup: false,
        slots: 1,
        quant: None,
    };
    assert!(matches!(
        Engine::new(options(4), vocab()),
        Err(EngineError::ContextTooSmall { ctx: 4, min: 8 })
    ));
}

#[test]
fn a_listener_that_leaves_stops_generation() {
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let engine = build(config, 256);
        let mut seen = 0;
        let stats = engine
            .generate(request(prompt("hi"), 100, SamplingParams::GREEDY), &mut |_| {
                seen += 1;
                seen < 3
            })
            .unwrap();
        assert_eq!(seen, 3);
        assert_eq!(stats.finish, Finish::Stop);
    }
}

#[test]
fn model_info_reports_the_launch_context_and_cache() {
    let engine = build(tiny_ncm_config(), 130);
    let info = engine.info();
    assert_eq!(info.arch, "legacy-ncm");
    assert_eq!(info.ctx, 128, "rounded down to whole concepts");
    assert_eq!(info.unit, 4);
    assert!(info.cache_bytes > 0);
    let big = build(tiny_tok_config(), 1024);
    assert!(big.info().cache_bytes > build(tiny_tok_config(), 64).info().cache_bytes);
}

/// With a guard that starts inside a `<tool_call>` block, whatever the random model writes is a
/// prefix of a JSON object, and a closed block parses.
#[test]
fn constrained_decoding_writes_valid_json_inside_a_tool_call() {
    let vocab = vocab();
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let engine = build(config, 512);
        let mut closed = 0;
        for seed in 0..12 {
            let params =
                SamplingParams { temperature: 1.5, top_k: 0, top_p: 1.0, seed: Some(seed) };
            let guard = ToolCallGuard::inside_call(Arc::clone(&vocab));
            let mut request = request(prompt("call"), 300, params);
            request.constraint = Some(Box::new(guard));
            let (tokens, _) = run(&engine, request);
            let text: Vec<u8> = tokens
                .iter()
                .take_while(|&&t| t != vocab.ids.tool_call_end)
                .flat_map(|&t| vocab.bytes(t).to_vec())
                .collect();
            let text = String::from_utf8_lossy(&text).into_owned();
            if tokens.contains(&vocab.ids.tool_call_end) {
                closed += 1;
                let value: serde_json::Value = serde_json::from_str(text.trim())
                    .unwrap_or_else(|e| panic!("seed {seed}: {text:?}: {e}"));
                assert!(value.is_object(), "{text:?}");
            } else {
                // Still open: must be a prefix the JSON state machine accepts.
                let mut state = cursus_server::constrain::JsonState::new();
                assert!(text.bytes().all(|b| state.step(b)), "seed {seed}: {text:?}");
            }
            assert!(
                !tokens
                    .iter()
                    .take_while(|&&t| t != vocab.ids.tool_call_end)
                    .any(|&t| vocab.is_special(t)),
                "no special token inside a call: {tokens:?}"
            );
        }
        // A random model closes some of them (an object can be as short as `{}`).
        assert!(closed > 0, "no tool call closed");
    }
}

/// Outside a tool call the guard changes nothing; the first `<tool_call>` the model writes
/// switches it on.
#[test]
fn the_guard_is_free_until_a_tool_call_opens() {
    use cursus_server::constrain::Constraint;
    let vocab = vocab();
    let mut guard = ToolCallGuard::new(Arc::clone(&vocab));
    let word = vocab.encode("hello").unwrap();
    assert!(word.iter().all(|&t| guard.allows(t)));
    assert!(guard.allows(vocab.ids.im_end));
    guard.advance(vocab.ids.tool_call);
    assert!(guard.in_call());
    assert!(!guard.allows(vocab.ids.im_end), "no escape from a call");
    assert!(!guard.allows(vocab.ids.tool_call_end), "an empty call is not closed");
    let brace = vocab.encode("{").unwrap()[0];
    assert!(guard.allows(brace));
    assert!(!guard.allows(vocab.encode("[").unwrap()[0]));
    for t in vocab.encode("{\"a\":1}").unwrap() {
        assert!(guard.allows(t));
        guard.advance(t);
    }
    assert!(guard.allows(vocab.ids.tool_call_end), "the object is complete");
    assert!(!guard.allows(brace), "nothing but whitespace after the object");
    guard.advance(vocab.ids.tool_call_end);
    assert!(!guard.in_call());
}

#[test]
fn quantised_engines_load_dense_and_quantised_weight_files() {
    use burn::tensor::FloatDType;
    use cursus_model::quant::{self, Format, QuantSpec};
    use cursus_model::weights::save_weights;
    use cursus_model::{Config, NcmLm, TokenLm};
    use cursus_server::engine::{DeviceChoice, EngineOptions, make_device};

    let _build = common::build_lock();
    let dir = tempfile::tempdir().unwrap();
    let device = make_device(DeviceChoice::Cpu, FloatDType::F32).unwrap();
    let spec = QuantSpec { format: Format::q4(64), head: true };
    for (i, config) in [tiny_tok_v2_config(), tiny_ncm_v2_config()].into_iter().enumerate() {
        let dense = dir.path().join(format!("dense-{i}.safetensors"));
        let packed = dir.path().join(format!("q4-{i}.safetensors"));
        match &config {
            Config::Tok(c) => {
                let model = TokenLm::new(c, &device);
                save_weights(&model, &config, &dense).unwrap();
                let q = quant::quantize_model(&model, spec, &device, || TokenLm::new(c, &device));
                quant::save_quantized(&q.unwrap(), &config, spec, &packed).unwrap();
            }
            Config::Ncm(c) => {
                let model = NcmLm::new(c, &device);
                save_weights(&model, &config, &dense).unwrap();
                let q = quant::quantize_model(&model, spec, &device, || NcmLm::new(c, &device));
                quant::save_quantized(&q.unwrap(), &config, spec, &packed).unwrap();
            }
        }
        let options = |weights: &std::path::Path, quant| EngineOptions {
            config: config.clone(),
            ctx: 64,
            device: device.clone(),
            device_name: "cpu".into(),
            dtype: FloatDType::F32,
            weights: Some(weights.to_path_buf()),
            seed: 0,
            prefill_chunk: 16,
            speculate: false,
            prefix_reuse: true,
            warmup: false,
            slots: 1,
            quant,
        };
        // Quantising a dense file at load and loading the quantised file give the same model.
        let converted = Engine::new(options(&dense, Some(spec)), vocab()).unwrap();
        let loaded = Engine::new(options(&packed, None), vocab()).unwrap();
        let greedy = || request(prompt("quantised"), 8, SamplingParams::GREEDY);
        let (tokens, stats) = run(&converted, greedy());
        assert!(stats.completion_tokens > 0);
        assert_eq!(tokens, run(&loaded, greedy()).0);
        // A quantised file does not convert to another quantisation.
        let q8 = QuantSpec { format: Format::q8(), head: true };
        assert!(matches!(
            Engine::new(options(&packed, Some(q8)), vocab()),
            Err(EngineError::QuantMismatch { .. })
        ));
    }
}

/// An engine of `config` that reuses prompt prefixes (`reuse`) or prefills every prompt anew.
fn engine_with_reuse(config: cursus_model::Config, reuse: bool) -> Engine {
    let options = cursus_server::engine::EngineOptions {
        config,
        ctx: 256,
        device: cursus_server::engine::make_device(
            cursus_server::engine::DeviceChoice::Cpu,
            burn::tensor::FloatDType::F32,
        )
        .unwrap(),
        device_name: "cpu".into(),
        dtype: burn::tensor::FloatDType::F32,
        weights: None,
        seed: 3,
        prefill_chunk: 16,
        quant: None,
        speculate: false,
        prefix_reuse: reuse,
        warmup: false,
        slots: 1,
    };
    let _build = common::build_lock();
    Engine::new(options, vocab()).unwrap()
}

/// One engine throughout: tests run in parallel and seed the shared CPU generator, so two
/// engines of one config need not hold the same random weights. For each config, prompts of
/// every length modulo 4 (the NCM's k) extend an earlier prompt of every length modulo 4: the
/// earlier prompt's whole concepts (all of it for the token baseline) are reused, and the reply
/// equals the one decoded after a full prefill.
#[test]
fn a_prompt_extending_the_last_one_reuses_its_prefix_and_decodes_the_same() {
    let configs =
        [tiny_tok_config(), tiny_tok_v2_config(), tiny_ncm_config(), tiny_ncm_v2_config()];
    let greedy = SamplingParams::GREEDY;
    for config in configs {
        let engine = engine_with_reuse(config.clone(), true);
        let ncm = matches!(config, cursus_model::Config::Ncm(_));
        for a in 0..4 {
            let first = prompt(&format!("the first turn of a conversation{}", ".".repeat(a)));
            for b in 0..4 {
                let mut second = first.clone();
                second.extend(prompt(&format!(" and a follow-up{}", "!".repeat(b))));
                run(&engine, request(first.clone(), 8, greedy));
                let (extended, stats) = run(&engine, request(second.clone(), 8, greedy));
                let reused = if ncm { first.len() - first.len() % 4 } else { first.len() };
                assert_eq!(stats.cached_tokens, reused, "{config:?} {a} {b}: prefix reuse");
                // The same prompt again reuses all of it but a pending partial concept.
                let (again, stats) = run(&engine, request(second.clone(), 8, greedy));
                let whole = if ncm { second.len() - second.len() % 4 } else { second.len() };
                assert_eq!(stats.cached_tokens, whole);
                // A prompt that does not extend the last one starts afresh: the full prefill.
                let (_, stats) = run(&engine, request(prompt("something else"), 4, greedy));
                assert_eq!(stats.cached_tokens, 0);
                let (want, stats) = run(&engine, request(second.clone(), 8, greedy));
                assert_eq!(stats.cached_tokens, 0);
                assert_eq!(extended, want, "{config:?} {a} {b}: prefix reuse changes the reply");
                assert_eq!(again, want, "{config:?} {a} {b}: a whole hit changes the reply");
            }
        }
    }
    // Turned off, nothing is reused.
    let engine = engine_with_reuse(tiny_ncm_config(), false);
    run(&engine, request(prompt("abcdefgh"), 4, SamplingParams::GREEDY));
    let (_, stats) = run(&engine, request(prompt("abcdefghijkl"), 4, SamplingParams::GREEDY));
    assert_eq!(stats.cached_tokens, 0);
}

/// The next turn of an agent loop repeats the previous prompt and its reply: the cache as it
/// stood at the end of the reply is reused (beyond the prompt), and the next reply equals the
/// one decoded after a full prefill.
#[test]
fn a_prompt_repeating_the_last_reply_reuses_the_reply_too() {
    let greedy = SamplingParams::GREEDY;
    for config in [tiny_tok_v2_config(), tiny_ncm_v2_config(), tiny_tok_config(), tiny_ncm_config()]
    {
        let engine = engine_with_reuse(config.clone(), true);
        let ncm = matches!(config, cursus_model::Config::Ncm(_));
        let first = prompt("an agent's first prompt, of some length");
        let (reply, _) = run(&engine, request(first.clone(), 24, greedy));
        let mut next = first.clone();
        next.extend(&reply);
        next.extend(prompt(" and the tool's answer"));
        let (got, stats) = run(&engine, request(next.clone(), 8, greedy));
        let prompt_end = if ncm { first.len() - first.len() % 4 } else { first.len() };
        assert!(stats.cached_tokens >= prompt_end, "{config:?}: {}", stats.cached_tokens);
        if !ncm {
            // All but the last reply token went back into the cache.
            assert_eq!(stats.cached_tokens, first.len() + reply.len() - 1, "{config:?}");
        }
        eprintln!("{config:?}: reused {} of {}", stats.cached_tokens, next.len());
        run(&engine, request(prompt("something else"), 4, greedy));
        let (want, stats) = run(&engine, request(next, 8, greedy));
        assert_eq!(stats.cached_tokens, 0);
        assert_eq!(got, want, "{config:?}: reply reuse changes the reply");
    }
}

/// A request abandoned before its prefill (its cancel flag set) generates nothing and leaves no
/// kept state claiming its prompt: the next request prefills from scratch and decodes what a
/// full prefill does.
#[test]
fn an_abandoned_prefill_keeps_no_prompt_state() {
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let engine = engine_with_reuse(config.clone(), true);
        let first = prompt("a prompt the next one extends");
        let mut second = first.clone();
        second.extend(prompt(" with more text"));
        run(&engine, request(first.clone(), 4, SamplingParams::GREEDY));
        let abandoned = request(second.clone(), 8, SamplingParams::GREEDY);
        abandoned.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        let (tokens, stats) = run(&engine, abandoned);
        assert!(tokens.is_empty() && stats.completion_tokens == 0, "{config:?}");
        let (after, stats) = run(&engine, request(second.clone(), 8, SamplingParams::GREEDY));
        assert_eq!(stats.cached_tokens, 0, "{config:?}: the aborted prefill was forgotten");
        run(&engine, request(prompt("unrelated"), 2, SamplingParams::GREEDY));
        let (want, _) = run(&engine, request(second, 8, SamplingParams::GREEDY));
        assert_eq!(after, want, "{config:?}");
    }
}
