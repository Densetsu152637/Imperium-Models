//! What the server does when its device is lost, its memory pool is full, the card's clocks are
//! raised or the model computes NaN: all on the CPU, with a scripted device and a scripted card.

mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak, mpsc};
use std::time::Duration;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor};
use clap::Parser;
use common::{TestServer, guarded_engine, request, tiny_ncm_config, tiny_tok_config, vocab};
use cursus_guard::clocks::{CardClocks, ClockReading};
use cursus_guard::loss::DeviceLost;
use cursus_guard::probe::DeviceProbe;
use cursus_guard::start::{Card, GpuReader, PciAddress};
use cursus_model::{Config, NcmLm, TokenLm};
use cursus_server::app::{Machine, run, start_on};
use cursus_server::cli::Cli;
use cursus_server::engine::{Backend, DeviceGuard, Engine, EngineError};
use cursus_server::sampling::SamplingParams;
use cursus_server::server::AppState;
use serde_json::{Value, json};

/// A device that is lost on command and holds as much memory as it is told.
#[derive(Default)]
struct ScriptedDevice {
    lost: AtomicBool,
    syncs: AtomicUsize,
    reserved: AtomicU64,
    /// What it holds once unused memory was given back, if that helps.
    after_release: Option<u64>,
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
        if let Some(bytes) = self.after_release {
            self.reserved.store(bytes, Ordering::SeqCst);
        }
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

struct OwnedProbe {
    lost: Arc<AtomicBool>,
    released: mpsc::SyncSender<()>,
}

impl Drop for OwnedProbe {
    fn drop(&mut self) {
        self.released.try_send(()).ok();
    }
}

impl DeviceProbe for OwnedProbe {
    fn sync(&self, _: &Device) -> Result<(), DeviceLost> {
        if self.lost.load(Ordering::Acquire) {
            return Err(DeviceLost::from_sync("scripted owner loss"));
        }
        Ok(())
    }

    fn reserved(&self, _: &Device) -> Option<u64> {
        Some(0)
    }

    fn release_unused(&self, _: &Device) {}
}

struct ProbeLifetime {
    lost: Arc<AtomicBool>,
    probe: Weak<OwnedProbe>,
    released: mpsc::Receiver<()>,
}

impl ProbeLifetime {
    fn guard(lost: bool) -> (DeviceGuard, Self) {
        let (release, released) = mpsc::sync_channel(1);
        let lost = Arc::new(AtomicBool::new(lost));
        let probe = Arc::new(OwnedProbe { lost: lost.clone(), released: release });
        let witness = Self { lost, probe: Arc::downgrade(&probe), released };
        (DeviceGuard { probe, cap: Some(100) }, witness)
    }

    fn assert_retained(&self) {
        assert_eq!(self.probe.strong_count(), 1, "Core must still own the lost probe");
        assert_eq!(self.released.try_recv(), Err(mpsc::TryRecvError::Empty));
    }
}

#[test]
fn ordinary_startup_loss_retains_the_actual_core() {
    let (guard, witness) = ProbeLifetime::guard(true);
    let error = guarded_engine(tiny_tok_config(), 256, 1, None, guard)
        .err()
        .expect("startup must report the guard's device loss");
    assert!(matches!(error, EngineError::DeviceLost(lost) if lost.reason == "scripted owner loss"));
    witness.assert_retained();
}

#[test]
fn ordinary_sequential_loss_retains_the_actual_core() {
    let (guard, witness) = ProbeLifetime::guard(false);
    let engine = guarded_engine(tiny_tok_config(), 256, 1, None, guard).unwrap();
    assert!(ask(&engine).is_ok());
    witness.lost.store(true, Ordering::Release);
    assert!(
        matches!(ask(&engine), Err(EngineError::DeviceLost(lost)) if lost.reason == "scripted owner loss")
    );
    drop(engine);
    witness.assert_retained();
}

#[test]
fn healthy_ordinary_teardown_drops_the_actual_core() {
    let (guard, witness) = ProbeLifetime::guard(false);
    let engine = guarded_engine(tiny_tok_config(), 256, 1, None, guard).unwrap();
    assert!(ask(&engine).is_ok());
    assert_eq!(witness.probe.strong_count(), 1);
    drop(engine);
    witness.released.recv_timeout(Duration::from_secs(30)).expect("healthy owner destructor");
    assert_eq!(witness.probe.strong_count(), 0);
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

/// A pool that only shrinks when the engine drops its kept prompt states: the second, equal
/// prompt is then prefilled again instead of being served from them, and requests go on.
#[test]
fn a_pool_over_its_cap_first_gives_up_the_kept_prompts() {
    let cached = |engine: &Engine| {
        let prompt = vocab().encode("hello there").unwrap();
        engine
            .generate(request(prompt, 4, SamplingParams::GREEDY), &mut |_| true)
            .map(|stats| stats.cached_tokens)
    };
    for slots in [1, 2] {
        let device =
            Arc::new(ScriptedDevice { after_release: Some(100), ..ScriptedDevice::default() });
        let engine = engine_on(&device, slots).unwrap();
        assert_eq!(cached(&engine).unwrap(), 0);
        assert!(cached(&engine).unwrap() > 0, "{slots} slots: the prompt is kept");
        device.reserved.store(101, Ordering::SeqCst);
        assert_eq!(cached(&engine).unwrap(), 0, "{slots} slots: the kept prompt was dropped");
        assert_eq!(device.releases.load(Ordering::SeqCst), 1);
        assert!(cached(&engine).unwrap() > 0, "{slots} slots: and is kept again");
    }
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
    let _build = common::build_lock();
    match config {
        Config::Tok(c) => cursus_model::weights::save_weights(
            &TokenLm::new(c, &device).map(&mut Poison),
            config,
            &path,
        ),
        Config::Ncm(c) => cursus_model::weights::save_weights(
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

const GIB: u64 = 1 << 30;

/// One card with these offsets above stock and this much free memory.
struct OneCard {
    core: i32,
    memory: i32,
    free: u64,
}

impl GpuReader for OneCard {
    fn used(&self) -> Result<PciAddress, String> {
        Ok(PciAddress(0, 1, 0))
    }

    fn cards(&self) -> Result<Vec<Card>, String> {
        let reading = |offset| ClockReading { offset: Some(offset), ..Default::default() };
        let clocks = CardClocks { core: reading(self.core), memory: reading(self.memory) };
        Ok(vec![Card { address: PciAddress(0, 1, 0), clocks, free: Some(self.free) }])
    }
}

/// A server for a tiny random model, with `flags` added.
fn tiny_server(config: &std::path::Path, flags: &[&str]) -> Cli {
    std::fs::write(config, tiny_tok_config().to_toml()).unwrap();
    let base = ["cursus-server", "--random-weights", "--arch", "tok", "--port", "0", "--no-warmup"];
    let cli = Cli::try_parse_from(base.iter().chain(flags)).unwrap();
    Cli { config: Some(config.to_owned()), ..cli }
}

async fn start_error(card: OneCard, flags: &[&str]) -> Option<String> {
    let dir = tempfile::tempdir().unwrap();
    let cli = tiny_server(&dir.path().join("config.toml"), flags);
    let machine = Machine { reader: Box::new(card), probe: Arc::new(ScriptedDevice::default()) };
    match start_on(cli, &machine).await {
        Ok(running) => {
            running.stop().await.ok();
            None
        }
        Err(message) => Some(message),
    }
}

#[tokio::test]
async fn a_cuda_start_is_refused_above_a_ceiling_that_was_set_or_without_memory() {
    let card = |core, memory| OneCard { core, memory, free: 8 * GIB };
    let cuda = ["--device", "cuda"];
    // Without a ceiling the server only warns.
    assert_eq!(start_error(card(300, 1000), &cuda).await, None);
    let set = ["--device", "cuda", "--max-memory-offset", "500"];
    let refusal = start_error(card(0, 1000), &set).await.expect("refused");
    assert!(refusal.contains("the memory clock is 1000 MHz above stock"), "{refusal}");
    assert_eq!(start_error(card(0, 500), &set).await, None);
    let set_low = ["--device", "cpu", "--max-memory-offset", "500"];
    assert_eq!(start_error(card(0, 1000), &set_low).await, None, "the CPU needs no card");
    // The models must fit in what the reserve leaves.
    let tight = OneCard { core: 0, memory: 0, free: GIB + 1000 };
    let refusal = start_error(tight, &cuda).await.expect("refused");
    assert!(refusal.contains("not enough free memory on the GPU"), "{refusal}");
}

const CHILD: &str = "CURSUS_TEST_SERVER_THAT_LOSES_ITS_DEVICE";

/// Not a test of its own: the server process of the next test.
#[test]
fn child_server_that_loses_its_device() {
    let Some(dir) = std::env::var_os(CHILD) else { return };
    let device = ScriptedDevice::default();
    device.lost.store(true, Ordering::SeqCst);
    let card = OneCard { core: 0, memory: 0, free: 8 * GIB };
    let machine = Machine { reader: Box::new(card), probe: Arc::new(device) };
    let cli = tiny_server(&std::path::Path::new(&dir).join("config.toml"), &["--device", "cpu"]);
    tokio::runtime::Runtime::new().unwrap().block_on(run(cli, &machine));
    panic!("the server ended without losing its device");
}

/// Ends the child process when the test fails.
struct Child(std::process::Child);

impl Drop for Child {
    fn drop(&mut self) {
        self.0.kill().ok();
        self.0.wait().ok();
    }
}

#[tokio::test]
async fn the_server_process_ends_with_its_own_exit_code_after_a_lost_device() {
    use std::io::{BufRead, BufReader};

    let dir = tempfile::tempdir().unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_server_that_loses_its_device", "--nocapture"])
        .env(CHILD, dir.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map(Child)
        .unwrap();
    let mut lines = BufReader::new(child.0.stderr.take().unwrap()).lines().map_while(Result::ok);
    let line = lines.find(|l| l.contains("listening on ")).expect("the server listens");
    let base = line.split("listening on ").nth(1).unwrap().split(',').next().unwrap().to_owned();
    lines.find(|l| l.contains(" ready in ")).expect("the model loads");
    // Keeps reading, so that the child never waits for a full pipe.
    let log = std::thread::spawn(move || lines.collect::<Vec<_>>().join("\n"));

    let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4});
    let url = format!("{base}/v1/chat/completions");
    let reply = reqwest::Client::new().post(url).json(&body).send().await.unwrap();
    assert_eq!(reply.status(), 503);
    let reply: Value = reply.json().await.unwrap();
    assert_eq!(reply["error"]["reason"], "device_lost", "{reply}");

    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    let status = loop {
        if let Some(status) = child.0.try_wait().unwrap() {
            break status;
        }
        assert!(std::time::Instant::now() < deadline, "the process goes on");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert_eq!(status.code(), Some(88));
    assert!(log.join().unwrap().contains("the graphics device was lost"));
}

#[tokio::test]
async fn a_lost_device_ends_the_server_after_it_has_said_why() {
    let state = Arc::new(AppState::loading("m", "", 1, SamplingParams::GREEDY));
    let ending =
        tokio::spawn(cursus_server::app::device_loss(state.clone(), Duration::from_secs(1)));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!ending.is_finished(), "a healthy server goes on");
    state.set_device_lost(DeviceLost { reason: "a scripted reset".into() });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!ending.is_finished(), "it still answers");
    let lost = tokio::time::timeout(Duration::from_secs(30), ending).await.expect("it ends");
    assert_eq!(lost.unwrap().reason, "a scripted reset");
}
