//! Several models in one server: routing by model name, the device-memory budget, per-model
//! status and `id_slot` validation. CPU backend, tiny random models.

mod common;

use std::time::{Duration, Instant};

use clap::Parser;
use common::{tiny_ncm_config, tiny_tok_config};
use cursus_server::app::{Running, start};
use cursus_server::cli::{Cli, normalize_args};
use serde_json::{Value, json};

/// Model construction seeds a process-wide generator, so tests that build models take turns.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn cli(args: &[String]) -> Cli {
    let args = ["cursus-server".to_owned()].into_iter().chain(args.iter().cloned());
    Cli::try_parse_from(normalize_args(args)).unwrap()
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(60)).build().unwrap()
}

async fn get_json(running: &Running, path: &str) -> Value {
    let url = format!("http://{}{path}", running.addr);
    client().get(url).send().await.unwrap().json().await.unwrap()
}

/// The launch arguments serving a token model `base` (2 slots) and an NCM `concept` (1 slot).
fn two_models(dir: &std::path::Path, extra: &[&str]) -> Vec<String> {
    let tok = dir.join("tok.toml");
    let ncm = dir.join("ncm.toml");
    std::fs::write(&tok, tiny_tok_config().to_toml()).unwrap();
    std::fs::write(&ncm, tiny_ncm_config().to_toml()).unwrap();
    let mut args: Vec<String> = [
        "--random-weights",
        "--config",
        &tok.display().to_string(),
        "--alias",
        "base",
        "--port",
        "0",
        "-c",
        "512",
        "--parallel",
        "2",
        "--add-model",
        &format!("concept=random:ncm,slots=1,ctx=256,config={}", ncm.display()),
    ]
    .map(str::to_owned)
    .into();
    args.extend(extra.iter().map(|s| (*s).to_owned()));
    args
}

async fn wait_ready(running: &Running) {
    let url = format!("http://{}/health", running.addr);
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if client().get(&url).send().await.is_ok_and(|r| r.status() == 200) {
            return;
        }
        assert!(running.state.failure().is_none(), "{:?}", running.state.failure());
        assert!(Instant::now() < deadline, "the models did not load");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn chat(running: &Running, body: Value) -> (u16, Value) {
    let response = client()
        .post(format!("http://{}/v1/chat/completions", running.addr))
        .json(&body)
        .send()
        .await
        .expect("the chat request");
    (response.status().as_u16(), response.json().await.expect("the chat reply"))
}

fn greedy(model: Option<&str>, content: &str) -> Value {
    let mut body = json!({
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 8,
    });
    if let Some(model) = model {
        body["model"] = json!(model);
    }
    body
}

async fn started(dir: &std::path::Path, extra: &[&str]) -> Running {
    let running = start(cli(&two_models(dir, extra))).await.unwrap();
    wait_ready(&running).await;
    running
}

#[tokio::test]
async fn requests_route_to_the_model_they_name_and_status_lists_both() {
    let _serial = SERIAL.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let running = started(dir.path(), &[]).await;

    let (_, base_reply) = chat(&running, greedy(Some("base"), "hello")).await;
    let (_, concept_reply) = chat(&running, greedy(Some("concept"), "hello")).await;
    assert_eq!(base_reply["model"], "base");
    assert_eq!(concept_reply["model"], "concept");
    let (_, nameless) = chat(&running, greedy(None, "hello")).await;
    assert_eq!(nameless["model"], "base", "no model name means the main model");
    assert_eq!(nameless["choices"], base_reply["choices"]);
    let (status, error) = chat(&running, greedy(Some("nope"), "hello")).await;
    assert_eq!(status, 404, "{error}");

    let props = get_json(&running, "/props").await;
    let models = props["models"].as_array().unwrap();
    assert!(models.iter().all(|m| m["state"] == "ready"));
    assert_eq!(
        (models[0]["requests_served"].as_u64(), models[0]["slots"].as_u64()),
        (Some(2), Some(2))
    );
    assert_eq!(
        (models[1]["requests_served"].as_u64(), models[1]["slots"].as_u64()),
        (Some(1), Some(1))
    );
    let listed = get_json(&running, "/v1/models").await;
    let ids: Vec<&str> =
        listed["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["base", "concept"]);
    running.stop().await.unwrap();
}

#[tokio::test]
async fn concurrent_requests_on_two_models_match_their_solo_replies() {
    let _serial = SERIAL.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let running = started(dir.path(), &[]).await;
    let (_, solo_base) = chat(&running, greedy(Some("base"), "one")).await;
    let (_, solo_concept) = chat(&running, greedy(Some("concept"), "two")).await;
    let ((_, a), (_, b), (_, c)) = tokio::join!(
        chat(&running, greedy(Some("base"), "one")),
        chat(&running, greedy(Some("concept"), "two")),
        chat(&running, greedy(Some("base"), "one")),
    );
    assert_eq!(a["choices"], solo_base["choices"]);
    assert_eq!(c["choices"], solo_base["choices"]);
    assert_eq!(b["choices"], solo_concept["choices"]);
    running.stop().await.unwrap();
}

#[tokio::test]
async fn the_vram_budget_refuses_models_that_do_not_fit() {
    let _serial = SERIAL.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let error =
        start(cli(&two_models(dir.path(), &["--vram-budget", "0"]))).await.err().expect("refused");
    assert!(error.contains("budget") && error.contains("`base`"), "{error}");

    let probe = started(dir.path(), &[]).await;
    let props = get_json(&probe, "/props").await;
    let first = props["models"][0]["reserved_bytes"].as_u64().unwrap();
    let total = props["vram_reserved_bytes"].as_u64().unwrap();
    assert!(first > 0 && total > first);
    // The main model (`--parallel 2`) reserves its weights (f32 on the CPU) plus the cache the
    // engine reports: a change in how many caches the engine holds must move both.
    let ncm = &props["ncm"];
    let weights = ncm["n_params"].as_u64().unwrap() * 4;
    assert_eq!(ncm["dtype"], "f32");
    assert_eq!(first, weights + ncm["cache_bytes"].as_u64().unwrap());
    probe.stop().await.unwrap();

    // The tiny models are far below a MiB, so the budget is set by the unit test of `admit`;
    // here the whole path runs with a budget that fits both.
    let both = total.div_ceil(1 << 20).max(1);
    let fits = started(dir.path(), &["--vram-budget", &both.to_string()]).await;
    let props = get_json(&fits, "/props").await;
    assert_eq!(props["vram_budget_bytes"].as_u64().unwrap(), both << 20);
    assert_eq!(props["vram_reserved_bytes"].as_u64().unwrap(), total);
    fits.stop().await.unwrap();
}

#[tokio::test]
async fn id_slot_must_name_one_of_the_models_slots() {
    let _serial = SERIAL.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let running = started(dir.path(), &[]).await;
    for (model, slot, expected) in [
        ("base", 1, 200),
        ("base", 2, 400),
        ("concept", 1, 400),
        ("concept", 0, 200),
        ("base", -1, 200),
    ] {
        let mut body = greedy(Some(model), "hi");
        body["id_slot"] = json!(slot);
        let (status, reply) = chat(&running, body).await;
        assert_eq!(status, expected, "{model} slot {slot}: {reply}");
    }
    running.stop().await.unwrap();
}

#[test]
fn the_reservation_is_the_engines_own_allocation() {
    use burn::tensor::FloatDType;
    use cursus_server::engine::{Backend, itemsize};
    use cursus_server::registry::estimate_bytes;
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        for ctx in [30, 64, 250] {
            let engine = common::engine(config.clone(), ctx);
            let info = engine.info();
            let reserved = estimate_bytes(&config, ctx, 1, FloatDType::F32);
            assert_eq!(reserved, info.params * itemsize(FloatDType::F32) + info.cache_bytes);
        }
    }
}

#[tokio::test]
async fn a_bad_id_slot_type_is_rejected() {
    let _serial = SERIAL.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let running = started(dir.path(), &[]).await;
    for slot in [json!("0"), json!(0.5)] {
        let mut body = greedy(Some("base"), "hi");
        body["id_slot"] = slot;
        assert_eq!(chat(&running, body).await.0, 400);
    }
    let mut body = greedy(Some("base"), "hi");
    body["id_slot"] = Value::Null;
    assert_eq!(chat(&running, body).await.0, 200);
    running.stop().await.unwrap();
}
