//! The real server, in process: command line to model to HTTP answers, with random and saved
//! weights. CPU backend, tiny models.

mod common;

use std::path::Path;
use std::time::{Duration, Instant};

use burn::tensor::Device;
use clap::Parser;
use common::{tiny_ncm_config, tiny_tok_config};
use cursus_model::weights::save_weights;
use cursus_model::{Config, NcmLm, TokenLm};
use cursus_server::app::{Running, start};
use cursus_server::cli::{Cli, normalize_args};
use cursus_server::testing::byte_tokenizer_json;
use serde_json::{Value, json};

/// Model construction seeds a process-wide generator, so tests that build models take turns.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn cli(args: &[&str]) -> Cli {
    let args = ["cursus-server"].into_iter().chain(args.iter().copied()).map(str::to_owned);
    Cli::try_parse_from(normalize_args(args)).unwrap()
}

/// Every request has a deadline, so a stuck server fails the test instead of hanging it.
fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(60)).build().unwrap()
}

async fn get(url: &str) -> reqwest::Result<reqwest::Response> {
    client().get(url).send().await
}

/// Server lifecycle calls (`start`, `stop`, `wait`) have a deadline too.
async fn within<T>(what: &str, f: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(120), f)
        .await
        .unwrap_or_else(|_| panic!("{what} did not finish within 120 s"))
}

async fn wait_ready(running: &Running) {
    let url = format!("http://{}/health", running.addr);
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        // Each poll waits at most until the deadline, so the loop cannot overrun it.
        let left = deadline.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
        let poll = client().get(&url).timeout(left).send().await;
        if poll.is_ok_and(|r| r.status() == 200) {
            return;
        }
        assert!(running.state.failure().is_none(), "{:?}", running.state.failure());
        assert!(Instant::now() < deadline, "the model did not load");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn chat(running: &Running, body: Value) -> Value {
    client()
        .post(format!("http://{}/v1/chat/completions", running.addr))
        .json(&body)
        .send()
        .await
        .expect("the chat request")
        .json()
        .await
        .expect("the chat reply")
}

fn greedy(content: &str) -> Value {
    json!({"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 12})
}

fn write_tiny(dir: &Path, config: &Config) -> (String, String) {
    let config_path = dir.join("config.toml");
    std::fs::write(&config_path, config.to_toml()).unwrap();
    let tokenizer = dir.join("tokenizer.json");
    std::fs::write(&tokenizer, byte_tokenizer_json().to_string()).unwrap();
    (config_path.display().to_string(), tokenizer.display().to_string())
}

#[tokio::test]
async fn random_weights_serve_a_chat_completion_for_both_architectures() {
    let _serial = SERIAL.lock().await;
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let dir = tempfile::tempdir().unwrap();
        let (config_path, _) = write_tiny(dir.path(), &config);
        let running = within(
            "start",
            start(cli(&[
                "--random-weights",
                "--config",
                &config_path,
                "--port",
                "0",
                "-c",
                "512",
                "--parallel",
                "2",
            ])),
        )
        .await
        .unwrap();
        // Listening at once; ready once the model has loaded.
        wait_ready(&running).await;
        let base = format!("http://{}", running.addr);

        let props: Value =
            get(&format!("{base}/props")).await.expect("/props").json().await.unwrap();
        assert_eq!(props["default_generation_settings"]["n_ctx"], 256, "512 split over 2 slots");
        assert_eq!(props["total_slots"], 2);

        let body = chat(&running, greedy("hello")).await;
        assert_eq!(body["object"], "chat.completion");
        assert!(body["usage"]["completion_tokens"].as_u64().unwrap() > 0);
        assert!(body["timings"]["prompt_per_second"].as_f64().unwrap() > 0.0);
        let again = chat(&running, greedy("hello")).await;
        assert_eq!(body["choices"], again["choices"], "greedy replies repeat");

        within("stop", running.stop()).await.unwrap();
    }
}

#[tokio::test]
async fn saved_weights_load_and_give_the_same_replies_as_the_random_weights_they_came_from() {
    let _serial = SERIAL.lock().await;
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let dir = tempfile::tempdir().unwrap();
        let (config_path, tokenizer) = write_tiny(dir.path(), &config);
        let weights = dir.path().join("tiny.safetensors");
        // The server seeds the device and then builds the model; do the same to save it. Both
        // servers run on the CPU: random weights come from the device's own generator, so a CUDA
        // server would draw different ones from the same seed.
        let device = Device::flex();
        device.seed(5);
        match &config {
            Config::Tok(c) => save_weights(&TokenLm::new(c, &device), &config, &weights).unwrap(),
            Config::Ncm(c) => save_weights(&NcmLm::new(c, &device), &config, &weights).unwrap(),
        }
        let weights = weights.display().to_string();

        // The config comes from the weight file's header: no --config, no --arch.
        let loaded = within(
            "start",
            start(cli(&[
                "--model",
                &weights,
                "--tokenizer",
                &tokenizer,
                "--device",
                "cpu",
                "--port",
                "0",
                "-c",
                "256",
            ])),
        )
        .await
        .unwrap();
        wait_ready(&loaded).await;
        // Built one after the other: model construction seeds a process-wide generator.
        let random = within(
            "start",
            start(cli(&[
                "--random-weights",
                "--weights-seed",
                "5",
                "--config",
                &config_path,
                "--device",
                "cpu",
                "--port",
                "0",
                "-c",
                "256",
            ])),
        )
        .await
        .unwrap();
        wait_ready(&random).await;
        let b = chat(&loaded, greedy("compare these")).await;
        let a = chat(&random, greedy("compare these")).await;
        assert_eq!(a["choices"][0]["message"], b["choices"][0]["message"]);
        assert_eq!(b["model"], "tiny", "the alias defaults to the weight file's name");
        within("stop", random.stop()).await.unwrap();
        within("stop", loaded.stop()).await.unwrap();
    }
}

#[tokio::test]
async fn a_bad_weight_file_fails_the_launch() {
    let _serial = SERIAL.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let (config_path, tokenizer) = write_tiny(dir.path(), &tiny_tok_config());
    let weights = dir.path().join("bad.safetensors");
    std::fs::write(&weights, b"not a safetensors file at all").unwrap();
    let running = within(
        "start",
        start(cli(&[
            "--model",
            &weights.display().to_string(),
            "--tokenizer",
            &tokenizer,
            "--config",
            &config_path,
            "--port",
            "0",
        ])),
    )
    .await
    .unwrap();
    // The server answers 503 while loading and then exits with the reason, so a supervisor that
    // polls /health sees the process die instead of waiting forever.
    let error = within("wait", running.wait()).await.unwrap_err();
    assert!(error.contains("bad.safetensors"), "{error}");
}

#[tokio::test]
async fn launch_mistakes_are_explained_before_anything_starts() {
    let message = |args: &[&str]| {
        let cli = cli(args);
        async move { within("start", start(cli)).await.err().expect("a refused launch") }
    };
    // No weights, no config and no --arch: nothing says which model to serve. (With
    // --random-weights it is `loop-tiny`, see `looped.rs`.)
    assert!(message(&[]).await.contains("--arch"));
    assert!(message(&["--arch", "tok"]).await.contains("--model is required"));
    assert!(
        message(&["--arch", "tok", "--model", "/nope/m.safetensors"]).await.contains("not found")
    );
    let dir = tempfile::tempdir().unwrap();
    let (config_path, _) = write_tiny(dir.path(), &tiny_tok_config());
    assert!(
        message(&["--random-weights", "--config", &config_path, "--arch", "ncm"])
            .await
            .contains("--arch")
    );
}

#[test]
fn imperiums_llama_server_launch_line_parses() {
    // What imperium-local's LlamaCpp backend passes, then the port ProcessLauncher adds.
    let parsed = cli(&[
        "--model",
        "m.safetensors",
        "--host",
        "127.0.0.1",
        "--ctx-size",
        "8192",
        "--parallel",
        "2",
        "--n-gpu-layers",
        "999",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--jinja",
        "--port",
        "40123",
    ]);
    assert_eq!(parsed.ctx_size, 8192);
    assert_eq!(parsed.parallel, 2);
    assert_eq!(parsed.port, 40123);
    assert_eq!(parsed.host, "127.0.0.1");
    assert!(parsed.jinja);
    assert!(parsed.warnings().iter().all(|w| !w.contains("cache-type")));
    // llama.cpp's single-dash long flags (as users write them in extra_args).
    let short = cli(&[
        "-m",
        "m.safetensors",
        "-c",
        "1000000",
        "-ngl",
        "0",
        "-np",
        "3",
        "-fa",
        "-ctk",
        "q8_0",
    ]);
    assert_eq!(short.ctx_size, 1_000_000);
    assert_eq!(short.n_gpu_layers.as_deref(), Some("0"));
    assert_eq!(short.parallel, 3);
    assert!(short.warnings().iter().any(|w| w.contains("--cache-type-k q8_0")));
    // --parallel is real batching now: no note.
    assert!(!short.warnings().iter().any(|w| w.contains("--parallel")));
}
