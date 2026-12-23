//! What the server does when its device is lost, its memory pool is full, the card's clocks are
//! raised or the model computes NaN: all on the CPU, with a scripted device and a scripted card.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor};
use clap::Parser;
use common::{TestServer, guarded_engine, request, tiny_ncm_config, tiny_tok_config, vocab};
use ncm_guard::clocks::{CardClocks, ClockReading};
use ncm_guard::loss::DeviceLost;
use ncm_guard::probe::DeviceProbe;
use ncm_guard::start::GpuReader;
use ncm_model::{Config, NcmLm, TokenLm};
use ncm_server::app::start_on;
use ncm_server::cli::Cli;
use ncm_server::engine::{Backend, DeviceGuard, Engine, EngineError};
use ncm_server::sampling::SamplingParams;
use ncm_server::server::AppState;
use serde_json::{Value, json};

/// A device that is lost on command and holds as much memory as it is told.
#[derive(Default)]
struct ScriptedDevice {
    lost: AtomicBool,
    syncs: AtomicUsize,
    reserved: AtomicU64,
    releases: AtomicUsize,
}

impl DeviceProbe for ScriptedDevice {
    fn sync(&self, _: &Device) -> Result<(), DeviceLost> {
        self.syncs.fetch_add(1, Ordering::SeqCst);
        if self.lost.load(Ordering::SeqCst) {
            return Err(DeviceLost::from_sync("a scripted reset"));
        }
        Ok(())
    }

    fn reserved(&self, _: &Device) -> Option<u64> {
        Some(self.reserved.load(Ordering::SeqCst))
    }

    fn release_unused(&self, _: &Device) {
        self.releases.fetch_add(1, Ordering::SeqCst);
    }
}

fn engine_on(device: &Arc<ScriptedDevice>, slots: usize) -> Result<Engine, EngineError> {
    let guard = DeviceGuard { probe: device.clone(), cap: Some(100) };
    guarded_engine(tiny_tok_config(), 256, slots, None, guard)
}

fn ask(engine: &Engine) -> Result<usize, EngineError> {
    let prompt = vocab().encode("hello there").unwrap();
    let mut tokens = 0;
    engine
        .generate(request(prompt, 4, SamplingParams::GREEDY), &mut |_| {
            tokens += 1;
            true
        })
        .map(|_| tokens)
}

#[test]
fn a_lost_device_stops_the_engine_and_is_never_touched_again() {
    for slots in [1, 2] {
        let device = Arc::new(ScriptedDevice::default());
        let engine = engine_on(&device, slots).unwrap();
        assert!(ask(&engine).is_ok());
        assert_eq!(engine.device_lost(), None);

        device.lost.store(true, Ordering::SeqCst);
        let error = ask(&engine).unwrap_err();
        assert!(matches!(error, EngineError::DeviceLost(_)), "{slots} slots: {error}");
        assert_eq!(engine.device_lost().unwrap().reason, "a scripted reset");
        assert!(engine.broken().is_some());

        // Even a device that answers again is left alone.
        device.lost.store(false, Ordering::SeqCst);
        let touched = device.syncs.load(Ordering::SeqCst);
        for _ in 0..3 {
            assert!(matches!(ask(&engine), Err(EngineError::DeviceLost(_))));
        }
        assert_eq!(device.syncs.load(Ordering::SeqCst), touched);
    }
}

#[test]
fn a_device_lost_while_loading_fails_the_load_as_such() {
    let device = Arc::new(ScriptedDevice::default());
    device.lost.store(true, Ordering::SeqCst);
    let error = engine_on(&device, 1).err().expect("the load fails");
    assert!(matches!(error, EngineError::DeviceLost(_)), "{error}");
}

#[test]
fn a_pool_over_its_cap_refuses_requests_until_it_shrinks() {
    for slots in [1, 2] {
        let device = Arc::new(ScriptedDevice::default());
        let engine = engine_on(&device, slots).unwrap();
        device.reserved.store(101, Ordering::SeqCst);
        let error = ask(&engine).unwrap_err();
        assert!(matches!(error, EngineError::PoolFull { .. }), "{slots} slots: {error}");
        assert_eq!(device.releases.load(Ordering::SeqCst), 1, "unused memory is given back first");
        device.reserved.store(100, Ordering::SeqCst);
        assert!(ask(&engine).is_ok());
        assert_eq!(engine.broken(), None);
    }
    let full = Arc::new(ScriptedDevice::default());
    full.reserved.store(101, Ordering::SeqCst);
    assert!(matches!(engine_on(&full, 1), Err(EngineError::PoolFull { .. })));
}

struct Poison;

impl ModuleMapper for Poison {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|tensor| tensor * f32::NAN)
    }
}

/// A weight file of `config` whose every value is NaN.
fn nan_weights(config: &Config, dir: &std::path::Path) -> std::path::PathBuf {
    let device = Device::flex();
    let path = dir.join("nan.safetensors");
    match config {
        Config::Tok(c) => ncm_model::weights::save_weights(
            &TokenLm::new(c, &device).map(&mut Poison),
            config,
            &path,
        ),
        Config::Ncm(c) => ncm_model::weights::save_weights(
            &NcmLm::new(c, &device).map(&mut Poison),
            config,
            &path,
        ),
    }
    .unwrap();
    path
}

#[test]
fn nan_logits_fail_the_request_before_a_token_leaves() {
    let dir = tempfile::tempdir().unwrap();
    let sampled = SamplingParams { temperature: 0.8, top_k: 40, top_p: 0.95, seed: Some(1) };
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let weights = nan_weights(&config, dir.path());
        for slots in [1, 2] {
            let engine = guarded_engine(
                config.clone(),
                256,
                slots,
                Some(weights.clone()),
                DeviceGuard::default(),
            )
            .unwrap();
            for sampling in [SamplingParams::GREEDY, sampled] {
                let mut tokens = 0;
                let prompt = vocab().encode("hello there").unwrap();
                let error = engine
                    .generate(request(prompt, 4, sampling), &mut |_| {
                        tokens += 1;
                        true
                    })
                    .unwrap_err();
                assert!(matches!(error, EngineError::NotFinite), "{slots} slots: {error}");
                // The batch checks at the end of its step, so its first tokens may be out.
                assert!(slots > 1 || tokens == 0, "{tokens} tokens left");
            }
            assert_eq!(engine.broken(), None, "the engine serves on");
        }
    }
}

#[tokio::test]
async fn the_server_answers_503_with_the_reason_after_a_lost_device() {
    let device = Arc::new(ScriptedDevice::default());
    let engine = Arc::new(engine_on(&device, 1).unwrap());
    let state = Arc::new(AppState::ready(engine, "m", SamplingParams::GREEDY));
    let server = TestServer::start(state.clone()).await;
    let health = || async { reqwest::get(server.url("/health")).await.unwrap() };
    assert_eq!(health().await.status(), 200);

    device.lost.store(true, Ordering::SeqCst);
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4});
    let chat = reqwest::Client::new()
        .post(server.url("/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .unwrap();
    for response in [chat, health().await] {
        assert_eq!(response.status(), 503);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["error"]["reason"], "device_lost", "{body}");
        assert_eq!(body["error"]["code"], 503);
    }
    assert!(state.device_lost().is_some());
}

/// A card with these offsets above stock and this much free memory.
struct Card {
    core: i32,
    memory: i32,
    free: u64,
}

impl GpuReader for Card {
    fn clocks(&self) -> Result<Vec<CardClocks>, String> {
        let reading = |offset| ClockReading { offset: Some(offset), ..Default::default() };
        Ok(vec![CardClocks { core: reading(self.core), memory: reading(self.memory) }])
    }

    fn free_memory(&self) -> Result<u64, String> {
        Ok(self.free)
    }
}

async fn start_error(card: Card, flags: &[&str]) -> Option<String> {
    let base = ["ncm-server", "--random-weights", "--arch", "tok", "--port", "0"];
    let cli = Cli::try_parse_from(base.iter().chain(flags)).unwrap();
    let config = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(config.path(), tiny_tok_config().to_toml()).unwrap();
    let cli = Cli { config: Some(config.path().to_owned()), ..cli };
    match start_on(cli, &card).await {
        Ok(running) => {
            running.stop().await.ok();
            None
        }
        Err(message) => Some(message),
    }
}

#[tokio::test]
async fn a_cuda_start_is_refused_above_the_clock_ceiling_or_without_memory() {
    const GIB: u64 = 1 << 30;
    let card = |core, memory| Card { core, memory, free: 8 * GIB };
    let cuda = ["--device", "cuda"];
    let refusal = start_error(card(0, 1000), &cuda).await.expect("refused");
    assert!(refusal.contains("the memory clock of GPU 0 is 1000 MHz above stock"), "{refusal}");
    assert!(start_error(card(50, 0), &cuda).await.unwrap().contains("core clock"));
    // At stock, within the ceiling, or with the override it goes on to load.
    assert_eq!(start_error(card(0, 0), &cuda).await, None);
    let raised = ["--device", "cuda", "--max-memory-offset", "1000"];
    assert_eq!(start_error(card(0, 1000), &raised).await, None);
    let overridden = ["--device", "cuda", "--allow-raised-clocks"];
    assert_eq!(start_error(card(300, 1000), &overridden).await, None);
    // The CPU needs no card.
    assert_eq!(start_error(card(300, 1000), &["--device", "cpu"]).await, None);
    // The models must fit in what the reserve leaves.
    let tight = Card { core: 0, memory: 0, free: GIB + 1000 };
    let refusal = start_error(tight, &cuda).await.expect("refused");
    assert!(refusal.contains("not enough free memory on the GPU"), "{refusal}");
}

#[tokio::test]
async fn a_lost_device_ends_the_server_after_it_has_said_why() {
    let state = Arc::new(AppState::loading("m", "", 1, SamplingParams::GREEDY));
    let ending = tokio::spawn(ncm_server::app::device_loss(state.clone(), Duration::from_secs(1)));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!ending.is_finished(), "a healthy server goes on");
    state.set_device_lost(DeviceLost { reason: "a scripted reset".into() });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!ending.is_finished(), "it still answers");
    let lost = tokio::time::timeout(Duration::from_secs(30), ending).await.expect("it ends");
    assert_eq!(lost.unwrap().reason, "a scripted reset");
}
