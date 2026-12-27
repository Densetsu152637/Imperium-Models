//! The looped decoder behind the server, on the CPU with random weights: the engine, the launch
//! rules and the HTTP API.

mod common;

use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

use burn::module::Module;
use burn::tensor::{Device, FloatDType};
use clap::Parser;
use common::{request, sse_payloads, tiny_ncm_config, vocab};
use cursus_model::looped::{LoopConfig, LoopLm};
use cursus_server::app::{Running, plan, start};
use cursus_server::cli::{Cli, normalize_args};
use cursus_server::constrain::Constraint;
use cursus_server::engine::{
    Backend, DeviceChoice, DeviceGuard, Engine, Finish, GenRequest, GenStats, LoopedOptions,
    make_device,
};
use cursus_server::model_config::ModelConfig;
use cursus_server::registry::estimate_loop_bytes;
use cursus_server::sampling::SamplingParams;
use cursus_server::testing::byte_tokenizer_json;
use cursus_server::vocab::Specials;
use serde_json::{Value, json};

/// Model construction seeds a process-wide generator, so tests that build models take turns.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn tiny() -> LoopConfig {
    let ModelConfig::Looped { config, .. } = ModelConfig::loop_tiny() else {
        unreachable!("loop-tiny is looped")
    };
    config
}

fn engine(ctx: usize, prefix_reuse: bool) -> Engine {
    let config = tiny();
    let options = LoopedOptions {
        schedule: config.full_schedule(),
        config,
        ctx,
        device: make_device(DeviceChoice::Cpu, FloatDType::F32).unwrap(),
        device_name: "cpu".into(),
        dtype: FloatDType::F32,
        weights: None,
        seed: 0,
        prefix_reuse,
    };
    Engine::looped(options, vocab(), DeviceGuard::default()).unwrap()
}

/// Keeps a random model from ending its reply.
struct NoStop(Specials);

impl Constraint for NoStop {
    fn allows(&self, token: u32) -> bool {
        !self.0.is_stop(token)
    }

    fn advance(&mut self, _token: u32) {}
}

fn endless(text: &str, max_tokens: usize) -> GenRequest {
    let prompt = vocab().encode(text).unwrap();
    let mut request = request(prompt, max_tokens, SamplingParams::GREEDY);
    request.constraint = Some(Box::new(NoStop(vocab().ids)));
    request
}

fn run(engine: &Engine, request: GenRequest) -> (Vec<u32>, GenStats) {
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
fn prefix_reuse_restores_snapshots_and_changes_no_token() {
    let _serial = SERIAL.blocking_lock();
    let (reusing, fresh) = (engine(256, true), engine(256, false));
    // The same prompt, an extension of it, an unrelated one, then the first again.
    let prompts = ["abc", "abc", "abcdefgh", "zzz", "abc"];
    let mut cached = Vec::new();
    for text in prompts {
        let (tokens, stats) = run(&reusing, endless(text, 8));
        assert_eq!(tokens, run(&fresh, endless(text, 8)).0, "{text}");
        assert_eq!((tokens.len(), stats.finish), (8, Finish::Length));
        cached.push(stats.cached_tokens);
    }
    assert_eq!(cached, [0, 3, 3, 0, 0]);
}

#[test]
fn a_reply_ends_at_the_end_of_the_context() {
    let _serial = SERIAL.blocking_lock();
    let engine = engine(16, true);
    let (tokens, stats) = run(&engine, endless("0123456789", 100));
    assert_eq!((tokens.len(), stats.finish), (7, Finish::Length));
    assert_eq!(engine.info().arch, "looped");
    assert!(engine.info().cache_bytes > 0);
}

#[test]
fn cancellation_stops_prefill_and_decoding_and_leaves_the_engine_usable() {
    let _serial = SERIAL.blocking_lock();
    let engine = engine(256, true);
    let expected = run(&engine, endless("hello", 6)).0;

    let mut seen = 0;
    let stats = engine
        .generate(endless("hello", 100), &mut |_| {
            seen += 1;
            seen < 3
        })
        .unwrap();
    assert_eq!((seen, stats.finish), (3, Finish::Stop));

    let cancelled = endless("a prompt nobody waits for", 6);
    cancelled.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    let (tokens, stats) = run(&engine, cancelled);
    assert_eq!((tokens.len(), stats.completion_tokens), (0, 0));

    assert_eq!(run(&engine, endless("hello", 6)).0, expected);
}

#[test]
fn queued_interactive_requests_run_before_background_ones() {
    let _serial = SERIAL.blocking_lock();
    let engine = engine(256, true);
    let order = Mutex::new(Vec::new());
    let (release, held) = mpsc::channel::<()>();
    let (engine, order) = (&engine, &order);
    let submit = move |name: &'static str, background: bool| {
        let mut request = endless(name, 40);
        request.background = background;
        let mut first = true;
        engine
            .generate(request, &mut |_| {
                if std::mem::take(&mut first) {
                    order.lock().unwrap().push(name);
                }
                true
            })
            .unwrap();
    };
    std::thread::scope(|scope| {
        // Its listener stalls, so the worker stays on it while the others queue.
        let running = scope.spawn(move || {
            let mut first = true;
            engine
                .generate(endless("running", 40), &mut |_| {
                    if std::mem::take(&mut first) {
                        held.recv().unwrap();
                    }
                    true
                })
                .unwrap();
        });
        std::thread::sleep(Duration::from_millis(200));
        scope.spawn(move || submit("background", true));
        std::thread::sleep(Duration::from_millis(200));
        scope.spawn(move || submit("interactive", false));
        std::thread::sleep(Duration::from_millis(200));
        release.send(()).unwrap();
        running.join().unwrap();
    });
    assert_eq!(*order.lock().unwrap(), ["interactive", "background"]);
}

fn cli(args: &[&str]) -> Cli {
    let args = ["cursus-server"].into_iter().chain(args.iter().copied()).map(str::to_owned);
    Cli::try_parse_from(normalize_args(args)).unwrap()
}

#[test]
fn random_weights_alone_are_loop_tiny_with_one_slot_over_the_whole_context() {
    let plan = plan(&cli(&["--random-weights", "-c", "512", "--parallel", "4"])).unwrap();
    let ModelConfig::Looped { config, schedule } = &plan.config else {
        panic!("not looped: {:?}", plan.config)
    };
    assert_eq!(*config, tiny());
    assert_eq!(*schedule, config.full_schedule());
    assert_eq!(config.vocab, vocab().len());
    assert_eq!((plan.slots, plan.ctx), (1, 512));
    assert!(plan.notes[0].contains("one at a time in priority order"), "{:?}", plan.notes);
}

#[test]
fn options_a_looped_model_cannot_serve_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let untied = dir.path().join("untied.toml");
    let text = include_str!("../../configs/loop-tiny.toml").replace("shared", "untied");
    std::fs::write(&untied, text).unwrap();
    let untied = untied.display().to_string();
    let legacy = dir.path().join("legacy.toml");
    std::fs::write(&legacy, tiny_ncm_config().to_toml()).unwrap();
    let legacy = legacy.display().to_string();

    let refused = |args: &[&str], expected: &str| {
        let args = [&["--random-weights"], args].concat();
        let error = plan(&cli(&args)).unwrap_err();
        assert!(error.contains(expected), "{args:?}: {error}");
    };
    refused(&["--quant", "q8"], "--quant");
    refused(&["--speculate"], "--speculate");
    refused(&["--config", &untied, "--depth", "1"], "--depth 1");
    refused(&["--config", &untied, "--readout", "1"], "Untied");
    refused(&["--depth", "4"], "--depth 4");
    refused(&["--depth", "1", "--readout", "2"], "schedule");
    refused(&["--config", &legacy, "--arch", "looped"], "but --arch is Looped");
    refused(&["--arch", "legacy-ncm", "--depth", "1"], "looped models only");
    let loop_tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/loop-tiny.toml");
    refused(&["--config", loop_tiny, "--arch", "legacy-ncm"], "but --arch is Ncm");

    // Shared weights run any depth; a legacy config keeps its own architecture.
    assert!(plan(&cli(&["--random-weights", "--depth", "2", "--readout", "1"])).is_ok());
    assert!(plan(&cli(&["--random-weights", "--config", &untied])).is_ok());
    let kept = plan(&cli(&["--random-weights", "--config", &legacy])).unwrap();
    assert!(matches!(kept.config, ModelConfig::Legacy(_)));
}

#[test]
fn the_memory_estimate_grows_with_the_context_and_depth() {
    let config = tiny();
    let bytes = |ctx, executed| {
        let schedule = cursus_model::looped::Schedule { readout: executed, executed };
        estimate_loop_bytes(&config, schedule, ctx, FloatDType::F32).unwrap()
    };
    assert!(bytes(64, 3) > config.weights().unwrap().unique * 4);
    assert!(bytes(128, 3) > bytes(64, 3));
    assert!(bytes(64, 3) > bytes(64, 1));
}

#[tokio::test]
async fn a_model_over_the_budget_is_refused_at_launch() {
    let error = start(cli(&["--random-weights", "--port", "0", "--vram-budget", "0"]))
        .await
        .err()
        .expect("nothing fits in no memory");
    assert!(error.contains("MiB"), "{error}");
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(60)).build().unwrap()
}

async fn serve(args: &[&str]) -> Running {
    let args = [&["--port", "0"], args].concat();
    let running = start(cli(&args)).await.unwrap();
    let url = format!("http://{}/health", running.addr);
    let deadline = Instant::now() + Duration::from_secs(120);
    while !client().get(&url).send().await.is_ok_and(|r| r.status() == 200) {
        assert!(running.state.failure().is_none(), "{:?}", running.state.failure());
        assert!(Instant::now() < deadline, "the model did not load");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    running
}

async fn post(running: &Running, path: &str, body: &Value) -> (u16, String) {
    let url = format!("http://{}{path}", running.addr);
    let response = client().post(url).json(body).send().await.unwrap();
    (response.status().as_u16(), response.text().await.unwrap())
}

async fn chat(running: &Running, extra: Value) -> Value {
    let mut body = json!({
        "messages": [{"role": "user", "content": "What time is it?"}],
        "temperature": 0,
        "max_tokens": 8,
    });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    let (status, text) = post(running, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{text}");
    if body["stream"] == true {
        return Value::String(text);
    }
    serde_json::from_str(&text).unwrap()
}

fn time_tool() -> Value {
    json!([{"type": "function", "function": {
        "name": "get_time", "description": "Current time.",
        "parameters": {
            "type": "object", "properties": {"utc": {"type": "boolean"}},
            "required": ["utc"], "additionalProperties": false,
        },
    }}])
}

#[tokio::test]
async fn the_server_streams_with_usage_and_reports_one_slot() {
    let _serial = SERIAL.lock().await;
    let running = serve(&["--random-weights", "-c", "1024", "--parallel", "4"]).await;
    let get = async |path: &str| -> Value {
        let url = format!("http://{}{path}", running.addr);
        client().get(url).send().await.unwrap().json().await.unwrap()
    };
    assert_eq!(get("/v1/models").await["data"][0]["meta"]["arch"], "looped");
    let props = get("/props").await;
    assert_eq!(props["default_generation_settings"]["n_ctx"], 1024);
    assert_eq!(props["total_slots"], 1);

    let options = json!({
        "stream": true, "stream_options": {"include_usage": true},
        "tools": time_tool(), "id_slot": 0,
    });
    let text = chat(&running, options.clone()).await;
    let payloads = sse_payloads(text.as_str().unwrap());
    assert_eq!(payloads.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> =
        payloads[..payloads.len() - 1].iter().map(|p| serde_json::from_str(p).unwrap()).collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(chunks.iter().any(|c| c["choices"][0]["finish_reason"].is_string()));
    let usage = &chunks.last().unwrap()["usage"];
    assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(usage["completion_tokens"].as_u64().unwrap() > 0);

    // The same request again takes its prompt from the cache.
    let again = chat(&running, options).await;
    let last = &sse_payloads(again.as_str().unwrap());
    let usage: Value = serde_json::from_str(&last[last.len() - 2]).unwrap();
    let usage = &usage["usage"];
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"]);

    let body = json!({"messages": [{"role": "user", "content": "hi"}], "id_slot": 1});
    let (status, text) = post(&running, "/v1/chat/completions", &body).await;
    assert_eq!(status, 400, "{text}");
    running.stop().await.unwrap();
}

#[tokio::test]
async fn a_client_that_leaves_frees_the_slot() {
    let _serial = SERIAL.lock().await;
    let running = serve(&["--random-weights", "-c", "4096"]).await;
    let url = format!("http://{}/v1/chat/completions", running.addr);
    let body = json!({
        "messages": [{"role": "user", "content": "go on ".repeat(300)}],
        "stream": true,
    });
    let response = client().post(url).json(&body).send().await.unwrap();
    assert_eq!(response.status(), 200);
    drop(response);
    let deadline = Instant::now() + Duration::from_secs(60);
    while running.state.models()[0].processing() > 0 {
        assert!(Instant::now() < deadline, "the abandoned request still runs");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    chat(&running, json!({})).await;
    running.stop().await.unwrap();
}

#[tokio::test]
async fn tool_calls_and_schemas_constrain_the_reply() {
    let _serial = SERIAL.lock().await;
    let running = serve(&["--random-weights", "-c", "2048"]).await;
    let body =
        chat(&running, json!({"tools": time_tool(), "tool_choice": "required", "max_tokens": 600}))
            .await;
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{body}");
    let call = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(call["name"], "get_time");
    let arguments: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
    assert!(arguments["utc"].is_boolean(), "{arguments}");

    let schema = json!({
        "type": "object", "properties": {"answer": {"const": "yes"}},
        "required": ["answer"], "additionalProperties": false,
    });
    let format = json!({
        "type": "json_schema", "json_schema": {"name": "a", "schema": schema},
    });
    let body = chat(&running, json!({"response_format": format, "max_tokens": 600})).await;
    let content = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(serde_json::from_str::<Value>(content).unwrap(), json!({"answer": "yes"}));
    running.stop().await.unwrap();
}

/// The served scores come from a saved checkpoint, so they can be checked against the model's
/// own uncached pass over the same tokens.
#[tokio::test]
async fn logprobs_and_sequence_scores_match_the_model_loaded_from_its_checkpoint() {
    let _serial = SERIAL.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let weights = dir.path().join("loop.safetensors");
    std::fs::write(dir.path().join("tokenizer.json"), byte_tokenizer_json().to_string()).unwrap();
    let device = Device::flex();
    let model = LoopLm::new(tiny(), &device).unwrap().map(&mut Identity);
    model.save_checkpoint(&weights).unwrap();
    let weights = weights.display().to_string();
    let running = serve(&["--model", &weights, "-c", "512"]).await;

    let body = chat(&running, json!({"logprobs": true, "top_logprobs": 3, "max_tokens": 4})).await;
    let rows = body["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert!(!rows.is_empty());
    assert_eq!(rows[0]["top_logprobs"].as_array().unwrap().len(), 3);

    let messages = json!({"messages": [{"role": "user", "content": "What time is it?"}]});
    let (_, text) = post(&running, "/apply-template", &messages).await;
    let prompt = serde_json::from_str::<Value>(&text).unwrap()["prompt"].clone();
    let prompt = vocab().encode(prompt.as_str().unwrap()).unwrap();
    let forced = vocab().encode("noon").unwrap();
    let tokens: Vec<usize> = prompt.iter().chain(&forced).map(|&t| t as usize).collect();
    let logits = model.forward(&tokens).unwrap().logits.into_data();
    let logits = logits.try_into_vec::<f32>().unwrap();
    let vocab_size = tiny().vocab;
    let expected: f64 = forced
        .iter()
        .enumerate()
        .map(|(i, &token)| {
            let row = &logits[(prompt.len() + i - 1) * vocab_size..][..vocab_size];
            let mass: f64 = row.iter().map(|&x| f64::from(x).exp()).sum();
            f64::from(row[token as usize]) - mass.ln()
        })
        .sum();

    let body = chat(&running, json!({"forced_continuation": "noon", "max_tokens": 16})).await;
    let choice = &body["choices"][0];
    assert_eq!(choice["message"]["content"], "noon");
    let scored = choice["logprobs"]["sequence_logprob"].as_f64().unwrap();
    assert!((scored - expected).abs() < 1e-3, "served {scored}, model {expected}");
    running.stop().await.unwrap();
}

/// Burn creates parameters when first used: mapping them here fixes the weights before saving.
struct Identity;

impl burn::module::ModuleMapper for Identity {
    fn map_float<const D: usize>(
        &mut self,
        param: burn::module::Param<burn::tensor::Tensor<D>>,
    ) -> burn::module::Param<burn::tensor::Tensor<D>> {
        param.map(|tensor| tensor)
    }
}
