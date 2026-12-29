use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, FloatDType, Tensor, TensorData};
use cursus_guard::loss::DeviceLost;
use cursus_guard::probe::DeviceProbe;
use cursus_model::looped::offload::SplitExecution;
use cursus_model::looped::{LoopConfig, LoopLm, MiddleWeights, Schedule};
use serde_json::{Value, json};

use super::*;
use crate::engine::worker::{ChannelStats, Event, EventReceiver};
use crate::engine::{Backend, Finish};
use crate::registry::ModelEntry;
use crate::sampling::SamplingParams;
use crate::server::{AppState, serve};
use crate::testing::{BYTE_TOKENIZER_SIZE, byte_tokenizer_json};

pub(super) const TIMEOUT: Duration = Duration::from_secs(30);
pub(super) const SEAM: usize = 16 + b'B' as usize;
const TRACE_LIMIT: usize = 4096;
pub(super) const LIMITS: Limits =
    Limits { host_load: 1 << 20, host_live: 8 << 20, primary: 1 << 20 };
pub(super) const SAMPLING: SamplingParams =
    SamplingParams { temperature: 0.7, top_k: 3, top_p: 1.0, seed: Some(90210) };

pub(super) fn split(execution: SplitExecution) -> VocabularyPlacement {
    VocabularyPlacement::Split { cpu_suffix: BYTE_TOKENIZER_SIZE - SEAM, execution }
}

pub(super) struct Fixture {
    dir: PathBuf,
    _owned: Option<tempfile::TempDir>,
    config: LoopConfig,
}

impl Fixture {
    pub fn new() -> Self {
        Self::with_ff(5)
    }

    pub fn with_ff(ff: usize) -> Self {
        Self::owned(ff, Some(3))
    }

    pub fn full_window() -> Self {
        Self::owned(5, None)
    }

    fn owned(ff: usize, window: Option<usize>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut fixture = Self::at_with_window(dir.path(), ff, window);
        fixture._owned = Some(dir);
        fixture
    }

    pub fn at(dir: &Path, ff: usize) -> Self {
        Self::at_with_window(dir, ff, Some(3))
    }

    fn at_with_window(dir: &Path, ff: usize, window: Option<usize>) -> Self {
        let config = LoopConfig {
            vocab: BYTE_TOKENIZER_SIZE,
            width: 4,
            heads: 1,
            kv_heads: 1,
            head_dim: 4,
            ff,
            middle_passes: 3,
            middle_weights: MiddleWeights::Shared,
            window,
            rope_base: 10_000.0,
            rope_scale: 1.0,
            norm_eps: 1e-6,
        };
        let fixture = Self { dir: dir.to_owned(), _owned: None, config };
        let plan = fixture.plan();
        let device = Device::flex();
        let weights =
            LoopLm::new(fixture.config.clone(), &device).unwrap().map(&mut Assign::default());
        weights.save_checkpoint(plan.weights.as_ref().unwrap()).unwrap();
        std::fs::write(plan.tokenizer.as_ref().unwrap(), byte_tokenizer_json().to_string())
            .unwrap();
        fixture
    }

    pub fn plan(&self) -> Plan {
        Plan {
            config: ModelConfig::Looped {
                config: self.config.clone(),
                schedule: Schedule { executed: 2, readout: 1 },
            },
            weights: Some(self.dir.join("weights.safetensors")),
            tokenizer: Some(self.dir.join("tokenizer.json")),
            device: DeviceChoice::Cpu,
            dtype: FloatDType::F32,
            ctx: 128,
            alias: "tiny".into(),
            slots: 1,
            notes: Vec::new(),
        }
    }

    pub fn engine(
        &self,
        placement: VocabularyPlacement,
        scope: CacheScope,
        trace: &Arc<Trace>,
        probe: &Arc<Probe>,
    ) -> (Arc<Engine>, Reservation) {
        let (engine, reservation) =
            load_flex(self.plan(), placement, LIMITS, scope, probe.guard(), trace.clone()).unwrap();
        (Arc::new(engine), reservation)
    }
}

#[derive(Default)]
struct Assign(Vec<String>);

impl ModuleMapper for Assign {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.0.push(name.into());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.0.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let name = self.0.join(".");
        let phase: usize = name.bytes().map(usize::from).sum();
        param.map(|tensor| {
            let dims = tensor.dims();
            let size = dims.iter().product::<usize>();
            let values = match name.as_str() {
                "emb.weight" => (0..BYTE_TOKENIZER_SIZE)
                    .flat_map(|id| {
                        let strength = match id {
                            id if id == SEAM - 1 => 2.0,
                            SEAM => 1.9,
                            id if id == SEAM + 1 => 1.8,
                            _ => 0.2,
                        };
                        let history = match id {
                            SEAM => 0.8,
                            id if id == SEAM + 1 => -0.45,
                            id if id == SEAM + 2 => -0.8,
                            _ => (id % 11) as f32 * 0.005,
                        };
                        [strength, history, 0.04, 0.02]
                    })
                    .collect(),
                name if name.ends_with(".gamma") => vec![1.0; size],
                name if name.ends_with(".attn.qkv.weight") => {
                    (0..size).map(|i| if i / 12 == i % 4 { 0.35 } else { 0.002 }).collect()
                }
                name if name.ends_with(".attn.o.weight") => {
                    (0..size).map(|i| if i / 4 == i % 4 { 0.25 } else { 0.003 }).collect()
                }
                _ => (0..size)
                    .map(|i| ((phase + i * 17 + i / 7) % 29) as f32 * 0.002 - 0.028)
                    .collect(),
            };
            Tensor::from_data(TensorData::new(values, dims), &tensor.device())
        })
    }
}

/// A released ticket has an explicit completion observation, independent of job reception.
#[derive(Clone, Copy, Debug)]
pub(super) enum Outcome {
    Success,
    Recoverable,
    AwaitCancel,
    WorkerStopped,
    Panic,
    Lost,
}

pub(super) struct Control<T> {
    entered: mpsc::Receiver<T>,
    release: mpsc::SyncSender<Outcome>,
}

pub(super) struct Pending<T> {
    entered: mpsc::SyncSender<T>,
    release: mpsc::Receiver<Outcome>,
}

pub(super) fn handshake<T>() -> (Control<T>, Pending<T>) {
    let (enter, entered) = mpsc::sync_channel(1);
    let (release, released) = mpsc::sync_channel(1);
    (Control { entered, release }, Pending { entered: enter, release: released })
}

impl<T> Control<T> {
    pub fn pending(&self) -> T {
        self.entered.recv_timeout(TIMEOUT).expect("operation must submit a ticket")
    }

    pub fn release(self, result: Outcome) {
        self.release.try_send(result).expect("operation must accept the release");
    }
}

impl<T> Pending<T> {
    pub fn enter(self, value: T) -> Outcome {
        self.entered
            .try_send(value)
            .unwrap_or_else(|_| panic!("observer closed before submission"));
        self.release.recv_timeout(TIMEOUT).expect("observer must acknowledge submission")
    }
}

#[derive(Clone, Debug)]
pub(super) enum Note {
    Placed(OffloadFootprint),
    Submitted(Step),
    Completed(Step, Option<Vec<f32>>, OffloadStats),
    Sampled(u64, usize, Vec<f32>),
    QueuedPayload(usize, usize),
    RuntimeDropped,
    Published(u64),
    Retired(Disposition),
    ProbeEntered(usize, ProbeOp),
    ProbeCompleted(usize, ProbeOp),
    ReportedLoss(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProbeOp {
    Sync,
    Reserve,
    Release,
}

struct PauseStep {
    phase: Phase,
    attempt: Option<u64>,
    pending: Pending<(Step, bool)>,
}

#[derive(Default)]
pub(super) struct Trace {
    notes: Mutex<Vec<Note>>,
    changed: Condvar,
    pause: Mutex<Option<PauseStep>>,
}

impl Trace {
    pub fn push(&self, entry: Note) {
        let mut notes = self.notes.lock().unwrap();
        assert!(notes.len() < TRACE_LIMIT, "test trace must stay bounded");
        notes.push(entry);
        self.changed.notify_all();
    }

    pub fn notes(&self) -> Vec<Note> {
        self.notes.lock().unwrap().clone()
    }

    pub fn arm(&self, phase: Phase) -> Control<(Step, bool)> {
        self.arm_at(phase, None)
    }

    pub fn arm_at(&self, phase: Phase, attempt: Option<u64>) -> Control<(Step, bool)> {
        let (control, pending) = handshake();
        assert!(
            self.pause.lock().unwrap().replace(PauseStep { phase, attempt, pending }).is_none()
        );
        control
    }

    pub fn await_note(&self, timeout: Duration, predicate: impl Fn(&Note) -> bool) -> bool {
        let notes = self.notes.lock().unwrap();
        let (notes, _) = self
            .changed
            .wait_timeout_while(notes, timeout, |notes| !notes.iter().any(&predicate))
            .unwrap();
        notes.iter().any(predicate)
    }
}

impl Observe for Trace {
    fn placed(&self, footprint: OffloadFootprint) {
        self.push(Note::Placed(footprint));
    }

    fn submitted(&self, step: Step, cancel: &AtomicBool) -> Result<(), OffloadError> {
        self.push(Note::Submitted(step));
        let pending = {
            let mut pause = self.pause.lock().unwrap();
            if pause.as_ref().is_some_and(|p| {
                p.phase == step.phase && p.attempt.is_none_or(|n| n == step.attempt)
            }) {
                pause.take()
            } else {
                None
            }
        };
        if let Some(PauseStep { pending, .. }) = pending {
            match pending.enter((step, cancel.load(Ordering::Acquire))) {
                Outcome::Success => {}
                Outcome::AwaitCancel => {
                    let deadline = Instant::now() + TIMEOUT;
                    while !cancel.load(Ordering::Acquire) {
                        assert!(
                            Instant::now() < deadline,
                            "HTTP disconnect must reach the queued operation"
                        );
                        std::thread::park_timeout(Duration::from_millis(1));
                    }
                }
                Outcome::Recoverable => {
                    return Err(OffloadError::Transfer("scripted retry".into()));
                }
                Outcome::WorkerStopped => return Err(OffloadError::WorkerStopped),
                Outcome::Panic => panic!("scripted owner panic"),
                Outcome::Lost => {
                    return Err(OffloadError::DeviceLost("scripted stale context".into()));
                }
            }
        }
        Ok(())
    }

    fn completed(&self, step: Step, row: Option<&[f32]>, stats: OffloadStats) {
        self.push(Note::Completed(step, row.map(<[f32]>::to_vec), stats));
    }

    fn sampled(&self, attempt: u64, position: usize, row: &[f32]) {
        self.push(Note::Sampled(attempt, position, row.to_vec()));
    }

    fn queued_payload(&self, len: usize, capacity: usize) {
        self.push(Note::QueuedPayload(len, capacity));
    }

    fn runtime_dropped(&self) {
        self.push(Note::RuntimeDropped);
    }

    fn published(&self, attempt: u64) {
        self.push(Note::Published(attempt));
    }

    fn retired(&self, disposition: Disposition) {
        self.push(Note::Retired(disposition));
    }
}

pub(super) struct Probe {
    trace: Arc<Trace>,
    sequence: std::sync::atomic::AtomicUsize,
    held: std::sync::atomic::AtomicU64,
    pause: Mutex<Option<(usize, Pending<usize>)>>,
}

impl Probe {
    pub fn new(trace: &Arc<Trace>) -> Arc<Self> {
        Arc::new(Self {
            trace: trace.clone(),
            sequence: Default::default(),
            held: Default::default(),
            pause: Mutex::new(None),
        })
    }

    pub fn guard(self: &Arc<Self>) -> DeviceGuard {
        DeviceGuard { probe: self.clone(), cap: Some(LIMITS.primary as u64) }
    }

    pub fn set_reserved(&self, bytes: u64) {
        self.held.store(bytes, Ordering::Release);
    }

    pub fn arm(&self, skip_syncs: usize) -> Control<usize> {
        let (control, pending) = handshake();
        assert!(self.pause.lock().unwrap().replace((skip_syncs, pending)).is_none());
        control
    }

    fn enter(&self, op: ProbeOp) -> usize {
        let id = self.sequence.fetch_add(1, Ordering::Relaxed);
        self.trace.push(Note::ProbeEntered(id, op));
        id
    }

    fn complete(&self, id: usize, op: ProbeOp) {
        self.trace.push(Note::ProbeCompleted(id, op));
    }
}

impl DeviceProbe for Probe {
    fn sync(&self, device: &Device) -> Result<(), DeviceLost> {
        let id = self.enter(ProbeOp::Sync);
        let pending = {
            let mut pause = self.pause.lock().unwrap();
            match pause.as_mut() {
                Some((0, _)) => pause.take(),
                Some((skip, _)) => {
                    *skip -= 1;
                    None
                }
                None => None,
            }
        };
        let outcome = pending.map_or(Outcome::Success, |(_, pending)| pending.enter(id));
        let result = match outcome {
            Outcome::Success => device.sync().map_err(DeviceLost::from_sync),
            Outcome::Lost => Err(DeviceLost::from_sync("scripted guard loss")),
            _ => panic!("unsupported guard script"),
        };
        if result.is_ok() || !lifecycle_fault("omit-guard-completion") {
            self.complete(id, ProbeOp::Sync);
        }
        if result.is_err() {
            self.trace.push(Note::ReportedLoss(id));
        }
        result
    }

    fn reserved(&self, _: &Device) -> Option<u64> {
        let id = self.enter(ProbeOp::Reserve);
        let held = self.held.load(Ordering::Acquire);
        self.complete(id, ProbeOp::Reserve);
        Some(held)
    }

    fn release_unused(&self, device: &Device) {
        if lifecycle_fault("omit-pool-release") {
            return;
        }
        let id = self.enter(ProbeOp::Release);
        device.memory_cleanup();
        self.complete(id, ProbeOp::Release);
    }
}

pub(super) fn request(engine: &Engine, text: &str) -> GenRequest {
    GenRequest {
        prompt: engine.vocab().encode(text).unwrap(),
        stable_prefix: 0,
        background: false,
        max_tokens: 4,
        sampling: SAMPLING,
        constraint: None,
        cancel: Default::default(),
    }
}

pub(super) fn finish(events: &EventReceiver) -> (Vec<u32>, Result<GenStats, EngineError>) {
    let mut tokens = Vec::new();
    let deadline = Instant::now() + TIMEOUT;
    loop {
        match events
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("request retirement")
        {
            Event::Token(token) => tokens.push(token),
            Event::Done(result) => return (tokens, result),
        }
    }
}

pub(super) fn await_channels(engine: &Engine, predicate: impl Fn(&ChannelStats) -> bool) {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        let stats = engine.channel_stats();
        if predicate(&stats) {
            return;
        }
        assert!(Instant::now() < deadline, "channel retirement acknowledgement missing: {stats:?}");
        std::thread::park_timeout(Duration::from_millis(1));
    }
}

pub(super) struct Http {
    pub state: Arc<AppState>,
    client: reqwest::Client,
    root: String,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl Http {
    pub async fn new(state: Arc<AppState>) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let root = format!("http://{}", listener.local_addr().unwrap());
        let (stop, ended) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(serve(listener, state.clone(), async move {
            let _ = ended.await;
        }));
        let client = reqwest::Client::builder().no_proxy().timeout(TIMEOUT).build().unwrap();
        Self { state, client, root, stop: Some(stop), server }
    }

    pub async fn ready(engine: Arc<Engine>, reservation: Reservation) -> Self {
        let entry = ModelEntry::new("tiny", "", 1, reservation.primary);
        let state = AppState::loading_many(vec![entry], Some(LIMITS.primary), SAMPLING);
        state.set_backend(engine);
        Self::new(Arc::new(state)).await
    }

    pub async fn props(&self) -> Value {
        self.client
            .get(format!("{}/props", self.root))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap()
    }

    pub async fn chat(&self, stream: bool) -> reqwest::Response {
        self.client
            .post(format!("{}/v1/chat/completions", self.root))
            .json(&json!({
                "messages": [{"role": "user", "content": "BCAA"}],
                "stream": stream,
                "stream_options": {"include_usage": true},
                "temperature": SAMPLING.temperature,
                "top_k": SAMPLING.top_k,
                "top_p": SAMPLING.top_p,
                "seed": SAMPLING.seed,
                "max_tokens": 4
            }))
            .send()
            .await
            .unwrap()
    }

    pub async fn health(&self) -> reqwest::Response {
        self.client.get(format!("{}/health", self.root)).send().await.unwrap()
    }

    pub async fn idle(&self, served: u64) {
        tokio::time::timeout(TIMEOUT, async {
            let entry = &self.state.models()[0];
            while entry.processing() != 0 || entry.served() != served {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("HTTP accounting retires");
    }

    pub async fn close(mut self) {
        self.stop.take().unwrap().send(()).unwrap();
        tokio::time::timeout(TIMEOUT, &mut self.server).await.unwrap().unwrap().unwrap();
    }
}

impl Drop for Http {
    fn drop(&mut self) {
        self.server.abort();
    }
}

pub(super) fn sse(text: &str) -> Vec<Value> {
    let parts: Vec<_> = text.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
    assert_eq!(parts.last(), Some(&"[DONE]"), "{text}");
    parts[..parts.len() - 1].iter().map(|part| serde_json::from_str(part).unwrap()).collect()
}

pub(super) fn contents(chunks: &[Value]) -> String {
    chunks.iter().filter_map(|item| item["choices"][0]["delta"]["content"].as_str()).collect()
}

pub(super) fn length(stats: GenStats) -> GenStats {
    assert_eq!(stats.finish, Finish::Length);
    assert_eq!(stats.completion_tokens, 4);
    stats
}
