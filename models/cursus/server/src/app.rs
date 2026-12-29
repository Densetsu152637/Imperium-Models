//! Starting the server: resolving the model, tokenizer and device from the command line,
//! listening at once, and loading the model in the background so `/health` can answer 503 while
//! it loads (Imperium polls it). A CUDA start is checked first (`cursus_guard::start`), and a lost
//! device ends the server ([`Running::wait_for_device_loss`]).

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use burn::tensor::FloatDType;
use cursus_guard::loss::{DEVICE_LOST_EXIT, DeviceLost, catch_device_loss};
use cursus_guard::probe::{BurnProbe, DeviceProbe};
use cursus_guard::start::{GpuReader, Load, Start, check_start, system_reader};
use cursus_model::looped::{LoopLm, Schedule};
use cursus_model::weights;
use cursus_model::{Config, ncm_250m, tok_250m};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use crate::cli::{ArchArg, Cli, DeviceArg, DtypeArg, QuantArg, ServingPlacement};
use crate::engine::{
    DeviceChoice, DeviceGuard, Engine, EngineError, EngineOptions, LoopedOptions, make_device,
};
use crate::model_config::ModelConfig;
use crate::registry::{
    ModelEntry, ModelSpec, SpecSource, admit, estimate_bytes, estimate_loop_bytes,
};
use crate::sampling::SamplingParams;
use crate::server::{AppState, serve};
use crate::testing::byte_tokenizer;
use crate::vision::VisionConfig;
use crate::vocab::Vocab;

/// Everything `load_engine` needs, resolved from the command line.
#[derive(Debug)]
pub struct Plan {
    pub config: ModelConfig,
    pub weights: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub device: DeviceChoice,
    pub dtype: FloatDType,
    /// Context tokens per request.
    pub ctx: usize,
    pub alias: String,
    /// Requests the model is configured for at once (`--parallel`; 1 for a looped model).
    pub slots: usize,
    /// What the launch changed, for the log.
    pub notes: Vec<String>,
}

fn check_arch(
    config: ModelConfig,
    wanted: Option<ArchArg>,
    source: &str,
) -> Result<ModelConfig, String> {
    match wanted {
        Some(arch) if arch != config.arch() => {
            Err(format!("{source} is a {:?} model but --arch is {arch:?}", config.arch()))
        }
        _ => Ok(config),
    }
}

/// The model config: `--config`, else the weight file's header, else `config.toml` beside the
/// weights, else the 250M config of a legacy `--arch`. Otherwise the model is looped, and only
/// random weights have a default for it (`loop-tiny`).
fn resolve_config(cli: &Cli) -> Result<ModelConfig, String> {
    if let Some(path) = &cli.config {
        #[cfg(test)]
        admission_tests::entered(admission_tests::Effect::Config);
        let config = ModelConfig::load(path)?;
        return check_arch(config, cli.arch, &path.display().to_string());
    }
    if let Some(model) = cli.model.as_deref().filter(|_| !cli.random_weights) {
        let shown = model.display().to_string();
        #[cfg(test)]
        admission_tests::entered(admission_tests::Effect::Checkpoint);
        if let Some(config) =
            LoopLm::read_checkpoint_config(model).map_err(|e| format!("{shown}: {e}"))?
        {
            return check_arch(ModelConfig::looped(config), cli.arch, &shown);
        }
        #[cfg(test)]
        admission_tests::entered(admission_tests::Effect::Checkpoint);
        if let Some(config) = weights::read_config(model).map_err(|e| e.to_string())? {
            return check_arch(ModelConfig::Legacy(config), cli.arch, &shown);
        }
        let beside = model.with_file_name("config.toml");
        #[cfg(test)]
        admission_tests::entered(admission_tests::Effect::Config);
        if beside.is_file() {
            #[cfg(test)]
            admission_tests::entered(admission_tests::Effect::Config);
            let config = ModelConfig::load(&beside)?;
            return check_arch(config, cli.arch, &beside.display().to_string());
        }
    }
    match cli.arch {
        Some(ArchArg::Tok) => Ok(ModelConfig::Legacy(Config::Tok(tok_250m()))),
        Some(ArchArg::Ncm) => Ok(ModelConfig::Legacy(Config::Ncm(ncm_250m()))),
        Some(ArchArg::Looped) | None if cli.random_weights => Ok(ModelConfig::loop_tiny()),
        Some(ArchArg::Looped) | None => Err("cannot tell the model's configuration: the weight \
                     file has no looped or legacy config in its header; pass --config, or --arch \
                     legacy-tok|legacy-ncm for a legacy file"
            .into()),
    }
}

/// Applies `--depth` and `--readout` to a looped config, and refuses what a looped model cannot
/// do.
fn check_looped(cli: &Cli, config: &mut ModelConfig) -> Result<(), String> {
    let ModelConfig::Looped { config, schedule } = config else {
        if cli.depth.is_some() || cli.readout.is_some() {
            return Err("--depth and --readout apply to looped models only".into());
        }
        return Ok(());
    };
    if cli.quant != QuantArg::None {
        return Err("--quant is not supported for looped models".into());
    }
    if cli.speculate {
        return Err("--speculate is not supported for looped models".into());
    }
    let executed = cli.depth.unwrap_or(config.middle_passes);
    *schedule = Schedule { readout: cli.readout.unwrap_or(executed), executed };
    config.check_schedule(*schedule).map_err(|e| {
        format!(
            "--depth {executed} with {} middle passes ({:?} weights): {e}",
            config.middle_passes, config.middle_weights
        )
    })
}

fn first_existing(paths: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    paths.into_iter().find(|p| {
        #[cfg(test)]
        admission_tests::entered(admission_tests::Effect::Tokenizer);
        p.is_file()
    })
}

/// Turns the command line into a plan, checking the files it names.
pub fn plan(cli: &Cli) -> Result<Plan, String> {
    plan_with_placement(cli, ServingPlacement::Ordinary)
}

/// Plans a launch after admitting its explicitly requested placement.
pub fn plan_with_placement(cli: &Cli, placement: ServingPlacement) -> Result<Plan, String> {
    check_serving_route(placement).map_err(|e| e.to_string())?;
    if let Some(path) = cli.model.as_ref().filter(|p| {
        if cli.random_weights {
            return false;
        }
        #[cfg(test)]
        admission_tests::entered(admission_tests::Effect::Checkpoint);
        !p.is_file()
    }) {
        return Err(format!("model file {} not found", path.display()));
    }
    let mut config = resolve_config(cli)?;
    check_looped(cli, &mut config)?;
    let weights_path = match (&cli.model, cli.random_weights) {
        (_, true) => None,
        (Some(path), false) => Some(path.clone()),
        (None, false) => return Err("--model is required (or --random-weights)".into()),
    };
    let tokenizer = match (&cli.tokenizer, &weights_path) {
        (Some(path), _) => Some(path.clone()),
        (None, Some(model)) => first_existing([model.with_file_name("tokenizer.json")]),
        (None, None) => None,
    };
    if tokenizer.is_none() && weights_path.is_some() {
        return Err("no tokenizer: pass --tokenizer or put tokenizer.json beside the model".into());
    }
    if cli.parallel == 0 {
        return Err("--parallel must be at least 1".into());
    }
    let mut notes = Vec::new();
    let slots = match config {
        ModelConfig::Legacy(_) => cli.parallel,
        ModelConfig::Looped { .. } => {
            if cli.parallel > 1 {
                notes.push(format!(
                    "--parallel {}: a looped model has one slot; requests run one at a time in \
                     priority order, each with the whole context",
                    cli.parallel
                ));
            }
            1
        }
    };
    let ctx = cli.ctx_size / slots;
    if ctx == 0 {
        return Err("--ctx-size is smaller than --parallel".into());
    }
    let wants_gpu = cli.n_gpu_layers.as_deref().is_none_or(|n| n.trim() != "0");
    let device = match cli.device {
        Some(DeviceArg::Cpu) => DeviceChoice::Cpu,
        Some(DeviceArg::Cuda) => DeviceChoice::Cuda,
        None if cfg!(feature = "cuda") && wants_gpu => DeviceChoice::Cuda,
        None => DeviceChoice::Cpu,
    };
    let dtype = match (cli.dtype, device) {
        (Some(DtypeArg::Bf16), _) | (None, DeviceChoice::Cuda) => FloatDType::BF16,
        _ => FloatDType::F32,
    };
    let alias = cli.alias.clone().unwrap_or_else(|| {
        weights_path
            .as_deref()
            .and_then(Path::file_stem)
            .map_or_else(|| "cursus-random".to_owned(), |s| s.to_string_lossy().into_owned())
    });
    Ok(Plan { config, weights: weights_path, tokenizer, device, dtype, ctx, alias, slots, notes })
}

/// Why a model did not load.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Engine(#[from] EngineError),
    #[error("{0}")]
    Setup(String),
}

/// Checks serving placement before a caller starts any model or runtime work.
pub fn check_serving_route(placement: ServingPlacement) -> Result<(), LoadError> {
    match placement {
        ServingPlacement::SplitVocabulary { .. } => Err(EngineError::Unsupported(
            "unsupported route: split vocabulary serving is unavailable".into(),
        )
        .into()),
        ServingPlacement::Ordinary => Ok(()),
    }
}

/// Loads the tokenizer, builds the model and allocates its caches, with the device checks of
/// `guard`. Slow for big models.
pub fn load_engine(plan: &Plan, cli: &Cli, guard: DeviceGuard) -> Result<Engine, LoadError> {
    load_engine_with_placement(plan, cli, guard, ServingPlacement::Ordinary)
}

/// Admits placement even when the caller supplies a plan created by another entry point.
pub fn load_engine_with_placement(
    plan: &Plan,
    cli: &Cli,
    guard: DeviceGuard,
    placement: ServingPlacement,
) -> Result<Engine, LoadError> {
    #[cfg(test)]
    if admission_tests::allows_effect(admission_tests::Effect::Tokenizer)
        && plan.device == DeviceChoice::Cpu
        && matches!(placement, ServingPlacement::SplitVocabulary { .. })
    {
        load_vocab(plan).expect("the owned tokenizer fixture must be valid");
    }
    check_serving_route(placement)?;
    let quant = cli.quant_spec().map_err(LoadError::Setup)?;
    let vocab = load_vocab(plan)?;
    // Before the device is first used: CubeCL reads its configuration once per process.
    #[cfg(feature = "cuda")]
    if plan.device == DeviceChoice::Cuda && !cli.no_kernel_cache {
        #[cfg(test)]
        admission_tests::entered(admission_tests::Effect::Device);
        match cursus_model::kernels::enable_kernel_cache(cli.kernel_cache_dir.clone()) {
            Some(dir) => eprintln!("cursus-server: kernel cache in {}", dir.display()),
            None => eprintln!("cursus-server: kernel cache not enabled (no cache directory)"),
        }
    }
    // The first use of the device: CubeCL panics where the driver refuses.
    #[cfg(test)]
    admission_tests::entered(admission_tests::Effect::Device);
    let device =
        catch_device_loss(|| make_device(plan.device, plan.dtype)).map_err(EngineError::from)??;
    let device_name = format!("{:?}", plan.device).to_lowercase();
    let config = match &plan.config {
        ModelConfig::Legacy(config) => config.clone(),
        ModelConfig::Looped { config, schedule } => {
            let options = LoopedOptions {
                config: config.clone(),
                schedule: *schedule,
                ctx: plan.ctx,
                device,
                device_name,
                dtype: plan.dtype,
                weights: plan.weights.clone(),
                seed: cli.weights_seed,
                prefix_reuse: !cli.no_prefix_reuse,
            };
            #[cfg(test)]
            admission_tests::entered(admission_tests::Effect::Worker);
            return Ok(Engine::looped(options, Arc::new(vocab), guard)?);
        }
    };
    let prefill_chunk = cli.prefill_chunk.unwrap_or(match config.design() {
        cursus_model::Design::V2 => crate::engine::DEFAULT_PREFILL_CHUNK_V2,
        cursus_model::Design::Fallback => crate::engine::DEFAULT_PREFILL_CHUNK,
    });
    let options = EngineOptions {
        config,
        ctx: plan.ctx,
        device,
        device_name,
        dtype: plan.dtype,
        weights: plan.weights.clone(),
        seed: cli.weights_seed,
        prefill_chunk,
        quant,
        speculate: cli.speculate,
        prefix_reuse: !cli.no_prefix_reuse,
        warmup: !cli.no_warmup,
        slots: plan.slots,
    };
    #[cfg(test)]
    admission_tests::entered(admission_tests::Effect::Worker);
    Ok(Engine::guarded(options, Arc::new(vocab), guard)?)
}

pub(crate) fn load_vocab(plan: &Plan) -> Result<Vocab, EngineError> {
    let vocab_size = plan.config.vocab_size();
    match &plan.tokenizer {
        Some(path) => {
            #[cfg(test)]
            admission_tests::entered(admission_tests::Effect::Tokenizer);
            Vocab::from_file(path, vocab_size)
        }
        None => Vocab::new(byte_tokenizer(), vocab_size),
    }
    .map_err(EngineError::from)
}

/// A server that is listening; the model loads in the background.
pub struct Running {
    pub addr: SocketAddr,
    pub state: Arc<AppState>,
    stop: Arc<Notify>,
    server: JoinHandle<std::io::Result<()>>,
    loader: JoinHandle<()>,
}

impl Running {
    /// Asks the server to stop.
    pub fn stop_signal(&self) -> Arc<Notify> {
        self.stop.clone()
    }

    /// Waits until the server stops: a stop signal, or a model that failed to load (an error).
    pub async fn wait(self) -> Result<(), String> {
        let served = self.server.await.map_err(|e| e.to_string())?;
        self.loader.abort();
        served.map_err(|e| e.to_string())?;
        match self.state.failure() {
            Some(message) => Err(message),
            None => Ok(()),
        }
    }

    /// Resolves [`DEVICE_LOST_GRACE`] after a model lost the device. Until then the server
    /// answers 503 with `reason: device_lost`, so that a supervisor can read why; then the process
    /// must exit without waiting for anything on the device.
    pub fn wait_for_device_loss(
        &self,
    ) -> impl std::future::Future<Output = DeviceLost> + Send + 'static {
        device_loss(self.state.clone(), DEVICE_LOST_GRACE)
    }

    pub async fn stop(self) -> Result<(), String> {
        self.stop.notify_one();
        self.wait().await
    }
}

/// How long the server still answers after it lost the device.
pub const DEVICE_LOST_GRACE: Duration = Duration::from_secs(5);

/// Watches `state` for a lost device, then waits `grace`.
pub async fn device_loss(state: Arc<AppState>, grace: Duration) -> DeviceLost {
    loop {
        if let Some(lost) = state.device_lost() {
            eprintln!("cursus-server: {lost}");
            tokio::time::sleep(grace).await;
            return lost;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The plan of an added model: the command line with the spec's source, alias, slots and context.
fn plan_added(cli: &Cli, spec: &ModelSpec, placement: ServingPlacement) -> Result<Plan, String> {
    #[cfg(test)]
    if admission_tests::allows_effect(admission_tests::Effect::Config)
        && matches!(placement, ServingPlacement::SplitVocabulary { .. })
    {
        let fixture = Cli { config: spec.config.clone(), arch: None, ..cli.clone() };
        resolve_config(&fixture).expect("the owned added-model config must be valid");
    }
    check_serving_route(placement).map_err(|e| e.to_string())?;
    let mut sub = cli.clone();
    sub.config = spec.config.clone();
    sub.tokenizer = None;
    sub.alias = Some(spec.alias.clone());
    sub.parallel = spec.slots.unwrap_or(cli.parallel);
    sub.ctx_size = spec.ctx.unwrap_or(cli.ctx_size);
    match &spec.source {
        SpecSource::File(path) => {
            sub.model = Some(path.clone());
            sub.random_weights = false;
            // The main model's `--arch` says nothing about a file of the other family.
            let unpinned = Cli { arch: None, ..sub.clone() };
            if let Ok(found) = resolve_config(&unpinned)
                && sub.arch.is_some_and(|arch| is_looped(arch) != is_looped(found.arch()))
            {
                sub.arch = None;
            }
        }
        SpecSource::Random(arch) => {
            sub.model = None;
            sub.arch = Some(*arch);
            sub.random_weights = true;
        }
    }
    let failed = |e: String| format!("--add-model {}: {e}", spec.alias);
    // The main command line's flags of the other family are not this model's.
    let mut ignored = Vec::new();
    // A config that does not resolve is reported by `plan`, after its file checks.
    if matches!(resolve_config(&sub), Ok(ModelConfig::Looped { .. })) {
        if std::mem::replace(&mut sub.quant, QuantArg::None) != QuantArg::None {
            ignored.push("--quant");
        }
        if std::mem::take(&mut sub.speculate) {
            ignored.push("--speculate");
        }
    } else {
        if sub.depth.take().is_some() {
            ignored.push("--depth");
        }
        if sub.readout.take().is_some() {
            ignored.push("--readout");
        }
    }
    let mut plan = plan_with_placement(&sub, placement).map_err(failed)?;
    if !ignored.is_empty() {
        plan.notes.push(format!(
            "--add-model {}: {} do not apply to this model and are ignored for it",
            spec.alias,
            ignored.join(", ")
        ));
    }
    Ok(plan)
}

fn is_looped(arch: ArchArg) -> bool {
    arch == ArchArg::Looped
}

/// Every model to serve, main first, each with its estimated device bytes, checked together
/// against `--vram-budget`.
fn plan_all(cli: &Cli, placement: ServingPlacement) -> Result<Vec<(Plan, usize)>, String> {
    let mut plans = vec![plan_with_placement(cli, placement)?];
    for spec in &cli.add_models {
        plans.push(plan_added(cli, spec, placement)?);
    }
    let mut seen = std::collections::HashSet::new();
    if let Some(dup) = plans.iter().find(|p| !seen.insert(p.alias.clone())) {
        return Err(format!("two models are named `{}`", dup.alias));
    }
    #[cfg(test)]
    admission_tests::entered(admission_tests::Effect::Reserve);
    let sized = plans
        .into_iter()
        .map(|p| {
            let bytes = match &p.config {
                ModelConfig::Legacy(config) => estimate_bytes(config, p.ctx, p.slots, p.dtype),
                ModelConfig::Looped { config, schedule } => {
                    estimate_loop_bytes(config, *schedule, p.ctx, p.dtype)
                        .map_err(|e| format!("model `{}`: {e}", p.alias))?
                }
            };
            Ok((p, bytes))
        })
        .collect::<Result<Vec<_>, String>>()?;
    admit(&reservations(&sized), cli.vram_budget_mib.map(|mib| mib << 20))
        .map_err(|e| e.to_string())?;
    Ok(sized)
}

fn reservations(plans: &[(Plan, usize)]) -> Vec<(String, usize)> {
    plans.iter().map(|(p, bytes)| (p.alias.clone(), *bytes)).collect()
}

/// Checks the card before the first model touches it, when any runs on CUDA: its clocks, and
/// that the models fit in the memory other programs leave free.
fn check_gpu(plans: &[(Plan, usize)], cli: &Cli, reader: &dyn GpuReader) -> Result<Start, String> {
    if plans.iter().all(|(p, _)| p.device != DeviceChoice::Cuda) {
        return Ok(Start::default());
    }
    #[cfg(test)]
    admission_tests::entered(admission_tests::Effect::Probe);
    let start = check_start(reader, &cli.gpu, Load::Serving, None)?;
    let cap = start.cap.map(|c| usize::try_from(c).unwrap_or(usize::MAX));
    admit(&reservations(plans), cap)
        .map_err(|e| format!("not enough free memory on the GPU: {e}"))?;
    Ok(start)
}

/// Loads every model in order into its entry; the first failure stops the server.
fn load_all(
    state: &AppState,
    plans: &[(Plan, usize)],
    cli: &Cli,
    guard: &DeviceGuard,
    placement: ServingPlacement,
) -> Result<(), String> {
    for ((plan, _), entry) in plans.iter().zip(state.models()) {
        let started = std::time::Instant::now();
        match load_engine_with_placement(plan, cli, guard.clone(), placement) {
            Ok(engine) => {
                let info = crate::engine::Backend::info(&engine).clone();
                eprintln!(
                    "cursus-server: `{}` ready in {:.1}s: {} model, {:.1}M parameters, {} on {}, context {} tokens, cache {:.1} MiB",
                    plan.alias,
                    started.elapsed().as_secs_f64(),
                    info.arch,
                    info.params as f64 / 1e6,
                    info.dtype,
                    info.device,
                    info.ctx,
                    info.cache_bytes as f64 / (1u64 << 20) as f64,
                );
                entry.set_backend(Arc::new(engine));
            }
            Err(error) => {
                record_load_failure(state, entry, &error);
                return Err(format!("cannot load `{}`: {error}", plan.alias));
            }
        }
    }
    Ok(())
}

pub(crate) fn record_load_failure(state: &AppState, entry: &ModelEntry, error: &LoadError) {
    if let LoadError::Engine(EngineError::DeviceLost(lost)) = error {
        state.set_device_lost(lost.clone());
    }
    entry.set_failure(error.to_string());
}

/// Binds the listener at once and loads the models in the background.
pub async fn start(cli: Cli) -> Result<Running, String> {
    start_with_placement(cli, ServingPlacement::Ordinary).await
}

/// Starts the server after admitting an explicitly selected placement.
pub async fn start_with_placement(
    cli: Cli,
    placement: ServingPlacement,
) -> Result<Running, String> {
    check_serving_route(placement).map_err(|e| e.to_string())?;
    start_on_with_placement(cli, &Machine::real(), placement).await
}

/// The computer as the server sees it: what its cards report, and its device's health.
pub struct Machine {
    pub reader: Box<dyn GpuReader + Send + Sync>,
    pub probe: Arc<dyn DeviceProbe>,
}

impl Machine {
    pub fn real() -> Self {
        Self { reader: system_reader(), probe: Arc::new(BurnProbe) }
    }
}

/// Serves until Ctrl-C, a model that fails to load (exit code 1) or a lost device, which ends the
/// process here with [`DEVICE_LOST_EXIT`].
pub async fn run(cli: Cli, machine: &Machine) -> ExitCode {
    run_with_placement(cli, machine, ServingPlacement::Ordinary).await
}

/// Runs the server with an explicitly selected placement.
pub async fn run_with_placement(
    cli: Cli,
    machine: &Machine,
    placement: ServingPlacement,
) -> ExitCode {
    let failed = |message: String| {
        eprintln!("cursus-server: {message}");
        ExitCode::FAILURE
    };
    let running = match start_on_with_placement(cli, machine, placement).await {
        Ok(running) => running,
        Err(message) => return failed(message),
    };
    let stop = running.stop_signal();
    tokio::spawn(async move {
        tokio::signal::ctrl_c().await.ok();
        stop.notify_one();
    });
    let device_loss = running.wait_for_device_loss();
    tokio::select! {
        ended = running.wait() => ended.map_or_else(failed, |()| ExitCode::SUCCESS),
        // Not a return: ending the runtime waits for its threads, and one may be stuck in a call
        // to the lost device.
        lost = device_loss => exit_after_device_loss(lost),
    }
}

pub(crate) fn exit_after_device_loss(_lost: DeviceLost) -> ! {
    std::process::exit(DEVICE_LOST_EXIT.into());
}

/// [`start`] on `machine`.
pub async fn start_on(cli: Cli, machine: &Machine) -> Result<Running, String> {
    start_on_with_placement(cli, machine, ServingPlacement::Ordinary).await
}

/// Starts on `machine` after refusing unavailable serving placements.
pub async fn start_on_with_placement(
    cli: Cli,
    machine: &Machine,
    placement: ServingPlacement,
) -> Result<Running, String> {
    check_serving_route(placement).map_err(|e| e.to_string())?;
    let vision = VisionConfig::new(
        cli.vision_components,
        cli.vision_expert_url.clone(),
        cli.vision_expert_model.clone(),
    )
    .map_err(|message| format!("invalid vision configuration: {message}"))?;
    let plans = plan_all(&cli, placement)?;
    let Start { cap, warnings } = check_gpu(&plans, &cli, machine.reader.as_ref())?;
    let guard = DeviceGuard { probe: machine.probe.clone(), cap };
    let notes = plans.iter().flat_map(|(p, _)| p.notes.clone());
    for note in cli.warnings().into_iter().chain(warnings).chain(notes) {
        eprintln!("cursus-server: {note}");
    }
    #[cfg(test)]
    admission_tests::entered(admission_tests::Effect::Listener);
    let listener = tokio::net::TcpListener::bind((cli.host.as_str(), cli.port))
        .await
        .map_err(|e| format!("cannot listen on {}:{}: {e}", cli.host, cli.port))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let defaults =
        SamplingParams { temperature: cli.temp, top_k: cli.top_k, top_p: cli.top_p, seed: None };
    let entries = plans
        .iter()
        .map(|(p, bytes)| {
            let path = p.weights.as_ref().map_or_else(String::new, |w| w.display().to_string());
            ModelEntry::new(&p.alias, &path, p.slots, *bytes)
        })
        .collect();
    let budget = cli.vram_budget_mib.map(|mib| mib << 20);
    let state = Arc::new(AppState::loading_many(entries, budget, defaults).with_vision(vision));
    let stop = Arc::new(Notify::new());
    eprintln!("cursus-server: listening on http://{addr}, loading {} model(s)", plans.len());

    let shutdown = {
        let stop = stop.clone();
        async move { stop.notified().await }
    };
    #[cfg(test)]
    admission_tests::entered(admission_tests::Effect::Worker);
    let server = tokio::spawn(serve(listener, state.clone(), shutdown));

    let loader = {
        let (state, stop) = (state.clone(), stop.clone());
        tokio::spawn(async move {
            let loaded = tokio::task::spawn_blocking({
                let state = state.clone();
                move || load_all(&state, &plans, &cli, &guard, placement)
            })
            .await;
            let failed = match loaded {
                Ok(Ok(())) => None,
                Ok(Err(message)) => Some(message),
                Err(join) => Some(format!("loading the models panicked: {join}")),
            };
            if let Some(message) = failed {
                eprintln!("cursus-server: {message}");
                state.set_failure_if_none(message);
                // After a lost device the server answers for a while longer (see
                // `Running::wait_for_device_loss`).
                if state.device_lost().is_none() {
                    stop.notify_one();
                }
            }
        })
    };
    Ok(Running { addr, state, stop, server, loader })
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn added(args: &[&str]) -> Plan {
        let cli = Cli::try_parse_from(["cursus-server"].iter().chain(args)).expect("arguments");
        plan(&cli).expect("the main model");
        plan_added(&cli, &cli.add_models[0], ServingPlacement::Ordinary).expect("the added model")
    }

    #[test]
    fn an_added_model_takes_only_the_flags_of_its_family() {
        let looped = added(&[
            "--random-weights",
            "--arch",
            "legacy-ncm",
            "--quant",
            "q8",
            "--speculate",
            "--add-model",
            "l=random:loop-tiny",
        ]);
        assert!(matches!(looped.config, ModelConfig::Looped { .. }));
        assert!(looped.notes.iter().any(|n| n.contains("--quant, --speculate")));

        let legacy = added(&[
            "--random-weights",
            "--depth",
            "2",
            "--readout",
            "1",
            "--add-model",
            "n=random:ncm",
        ]);
        assert!(matches!(legacy.config, ModelConfig::Legacy(_)));
        assert!(legacy.notes.iter().any(|n| n.contains("--depth, --readout")));

        // A file of the other family keeps its own architecture under the main `--arch`.
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("legacy.safetensors");
        std::fs::write(
            &weights,
            2u64.to_le_bytes().iter().chain(b"{}").copied().collect::<Vec<_>>(),
        )
        .unwrap();
        std::fs::write(dir.path().join("config.toml"), Config::Ncm(ncm_250m()).to_toml()).unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
        let spec = format!("f={}", weights.display());
        let file = added(&["--random-weights", "--arch", "looped", "--add-model", &spec]);
        assert!(matches!(file.config, ModelConfig::Legacy(_)));
    }

    #[tokio::test]
    async fn start_rejects_invalid_vision_options_before_model_planning() {
        const LOCAL_EXPERT: &str = "http://127.0.0.1:9090/v1/chat/completions";
        let cases: &[&[&str]] = &[
            &["--vision-expert-url", LOCAL_EXPERT],
            &["--vision-expert-model", "vision-model"],
            &[
                "--vision-components",
                "--vision-expert-url",
                LOCAL_EXPERT,
                "--vision-expert-model",
                "vision-model",
            ],
        ];
        for flags in cases {
            let cli =
                Cli::try_parse_from(["cursus-server"].into_iter().chain(flags.iter().copied()))
                    .expect("vision arguments parse");
            let error = start(cli).await.err().expect("invalid vision configuration");
            assert!(error.starts_with("invalid vision configuration:"), "{error}");
        }
    }
}

#[cfg(test)]
mod admission_tests;
