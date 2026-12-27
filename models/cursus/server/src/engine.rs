//! The model, its caches and the generation loop for both architectures.
//!
//! One [`Engine`] owns one model and one set of caches allocated at launch for the per-request
//! context size. Requests run one at a time (batch size 1, like the decode-speed gate); each
//! prefills its prompt and decodes until a stop token, the token limit, or the end of the
//! context. A prompt that extends the previous request's prompt, or its prompt and reply,
//! restores the cache as it stood there and prefills only the rest; any other prompt resets the
//! caches. The NCM reads its prompt in k-token concepts from the start of the token stream; a
//! trailing partial concept is forced as the start of the first decoded one. Resets and restores
//! write into the caches' own buffers on CUDA, so the decode graphs are captured once and kept.
//! All GPU work runs on one worker thread ([`Engine`]), as the kept graphs require.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Instant;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
use cursus_guard::loss::DeviceLost;
use cursus_model::cache::LayerSnapshot;
use cursus_model::legacy::hybrid::{FastSession, HybridLm};
use cursus_model::legacy::ncm::NcmSnapshot;
use cursus_model::quant::{self, QuantError, QuantSpec};
use cursus_model::weights::{self, WeightsError};
use cursus_model::{Config, LayerCache, NcmCache, NcmLm, TokenLm, cache_bytes};

use crate::constrain::Constraint;
use crate::sampling::{Sampler, SamplingParams};
use crate::vocab::{Specials, Vocab, VocabError};

/// Prompt tokens fed to the model at once: the fallback design's default.
pub const DEFAULT_PREFILL_CHUNK: usize = 512;
/// The v2 design's default: its fused prefill kernels are fastest on long chunks.
pub const DEFAULT_PREFILL_CHUNK_V2: usize = 8192;
/// Concepts in a row with no output before an NCM reply is cut off.
pub(crate) const MAX_EMPTY_CONCEPTS: usize = 16;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("the prompt has {prompt} tokens but the context holds {ctx}")]
    ContextExceeded { prompt: usize, ctx: usize },
    #[error("the prompt is empty")]
    EmptyPrompt,
    #[error("the context size {ctx} is too small for this model (needs at least {min})")]
    ContextTooSmall { ctx: usize, min: usize },
    #[error("the token table covers {table} ids but the model's vocabulary is {model}")]
    VocabMismatch { table: usize, model: usize },
    #[error(transparent)]
    Vocab(#[from] VocabError),
    #[error(transparent)]
    Weights(#[from] WeightsError),
    #[error(transparent)]
    Quant(#[from] QuantError),
    #[error(transparent)]
    Looped(#[from] cursus_model::looped::LoopError),
    #[error("the weight file is quantised as {file}, but {asked} was asked for")]
    QuantMismatch { file: String, asked: String },
    #[error("device: {0}")]
    Device(String),
    /// The engine stops: nothing touches the device again.
    #[error(transparent)]
    DeviceLost(#[from] DeviceLost),
    /// A NaN in the logits: the tokens picked from them mean nothing.
    #[error("the model's output was not a number (NaN logits); the reply was dropped")]
    NotFinite,
    #[error(
        "the GPU memory pool holds {held:.2} GiB, over its cap of {cap:.2} GiB; use a smaller \
         --ctx-size or fewer slots"
    )]
    PoolFull { held: f64, cap: f64 },
    #[error("{0}")]
    Unsupported(String),
}

/// Why generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop token, or the client went away.
    Stop,
    /// The token limit or the end of the context.
    Length,
}

/// What a generation did and how long it took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenStats {
    /// Prompt tokens as the request sent them (before any NCM alignment padding).
    pub prompt_tokens: usize,
    /// Tokens generated, including the stop token.
    pub completion_tokens: usize,
    pub finish: Finish,
    /// Seconds to process the prompt.
    pub prompt_s: f64,
    /// Seconds spent decoding after the prompt.
    pub decode_s: f64,
    /// Tokens produced in `decode_s` (the token baseline's first token comes from the prompt
    /// pass, so it is not counted here).
    pub decode_tokens: usize,
    /// Prompt tokens served from the previous request's cache instead of being prefilled again
    /// (prompt-prefix reuse); `prompt_s` covers the rest.
    pub cached_tokens: usize,
    /// Seconds spent capturing the decode graph (outside `prompt_s` and `decode_s`; 0 when
    /// none was captured: the engine keeps its graphs across requests).
    pub capture_s: f64,
    /// How the reply was decoded ([`DecodePath`]).
    pub path: DecodePath,
    /// Seconds the request waited for a slot (continuous batching; 0 with one slot).
    pub queue_s: f64,
    /// Mean rows of the batched decode steps the request took part in (1 with one slot).
    pub mean_batch: f64,
    /// The prompt's prefill was another slot's, copied (shared-prefix fork).
    pub forked: bool,
}

/// The decode loop a request took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodePath {
    /// Per-token steps with the host choosing every token: grammar-constrained requests, the
    /// CPU, and CUDA with the fused kernels off.
    Eager,
    /// One captured CUDA graph replay per step (per concept for the NCM), greedy picks on the
    /// device.
    GraphedGreedy,
    /// The same with temperature, top-k and top-p sampling on the device.
    GraphedSampled,
    /// Self-speculative greedy decoding (NCM with a draft head, `--speculate`): draft and
    /// verify passes, each concept appended through a graph.
    Speculative,
    /// Continuous batching (`--parallel` above 1, [`crate::batch`]): batched eager steps over
    /// the decoding slots.
    Batched,
    /// The NCM hybrid's block decode loop (`cursus_model::legacy::hybrid::FastSession`), with what its
    /// blocks did.
    Hybrid(HybridAcceptance),
}

/// What the hybrid's blocks did in one request: acceptance is the draft tokens the first
/// check pass of each block accepted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HybridAcceptance {
    pub blocks: u32,
    /// Draft tokens accepted by first check passes, summed, and the passes counted.
    pub first_accepted: u32,
    pub first_passes: u32,
    pub redecodes: u32,
    /// Tokens written on the autoregressive path one per pass.
    pub ar_tokens: u32,
    /// The block and autoregressive passes replayed captured graphs.
    pub graphed: bool,
}

impl HybridAcceptance {
    pub(crate) fn add(&mut self, stats: &cursus_model::legacy::hybrid::BlockStats) {
        self.blocks += 1;
        if let Some(a) = stats.first_accepted {
            self.first_accepted += a as u32;
            self.first_passes += 1;
        }
        self.redecodes += u32::from(stats.redecoded);
        self.ar_tokens += stats.ar_tokens as u32;
    }

    /// Mean draft tokens accepted per first check pass.
    pub fn mean_first_accepted(&self) -> f64 {
        if self.first_passes == 0 {
            0.0
        } else {
            self.first_accepted as f64 / self.first_passes as f64
        }
    }
}

impl DecodePath {
    pub fn name(self) -> &'static str {
        match self {
            Self::Eager => "eager",
            Self::GraphedGreedy => "graphed-greedy",
            Self::GraphedSampled => "graphed-sampled",
            Self::Speculative => "speculative",
            Self::Batched => "batched",
            Self::Hybrid(_) => "hybrid",
        }
    }
}

pub struct GenRequest {
    pub prompt: Vec<u32>,
    /// Length of a stable, concept-aligned prefix, or zero.
    pub stable_prefix: usize,
    /// Let interactive jobs take precedence while this request is queued.
    pub background: bool,
    /// Most tokens to generate.
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub constraint: Option<Box<dyn Constraint>>,
    /// Set to abandon the request (its client left): generation stops before the next prefill
    /// chunk or decode step. The engine also sets it when `on_token` returns false.
    pub cancel: Arc<AtomicBool>,
}

/// What `/props` and `/v1/models` report about the loaded model.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub arch: &'static str,
    pub params: usize,
    /// Context tokens one request may use.
    pub ctx: usize,
    /// Key/value cache bytes allocated at launch.
    pub cache_bytes: usize,
    pub dtype: String,
    pub device: String,
    pub vocab_size: usize,
    /// Tokens produced per decoder pass (1, or `k` for the NCM).
    pub unit: usize,
}

/// What the HTTP layer needs from a model. [`Engine`] is the real one; tests script others.
pub trait Backend: Send + Sync {
    fn info(&self) -> &ModelInfo;

    fn vocab(&self) -> &Arc<Vocab>;

    /// Generates a reply, calling `on_token` with each token as it is chosen. `on_token`
    /// returns false when nobody is listening any more, which ends the generation.
    fn generate(
        &self,
        request: GenRequest,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenStats, EngineError>;

    /// Rejects a prompt that cannot be served, before any generation starts.
    fn check_prompt(&self, tokens: usize) -> Result<(), EngineError>;

    /// Why the backend can serve no more requests (it panicked; its state may be broken), or
    /// None while it is healthy. The server then reports itself unavailable so that a
    /// supervisor restarts it.
    fn broken(&self) -> Option<String> {
        None
    }

    /// Set once the backend lost its device: the process must end, and nothing may start on the
    /// device by itself.
    fn device_lost(&self) -> Option<DeviceLost> {
        None
    }

    /// The slots and the queue of a continuously batching backend (`--parallel` above 1), or
    /// None.
    fn slots(&self) -> Option<crate::batch::SlotsReport> {
        None
    }
}

/// A request whose listener left during the prefill: nothing generated.
pub(crate) fn aborted(prompt_tokens: usize) -> GenStats {
    GenStats {
        prompt_tokens,
        completion_tokens: 0,
        finish: Finish::Stop,
        prompt_s: 0.0,
        decode_s: 0.0,
        decode_tokens: 0,
        cached_tokens: 0,
        capture_s: 0.0,
        path: DecodePath::Eager,
        queue_s: 0.0,
        mean_batch: 0.0,
        forked: false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChoice {
    Cpu,
    Cuda,
}

/// The compute device, with float dtype `dtype` configured.
pub fn make_device(choice: DeviceChoice, dtype: FloatDType) -> Result<Device, EngineError> {
    #[allow(unused_mut)]
    let mut device = match choice {
        DeviceChoice::Cpu => Device::flex(),
        #[cfg(feature = "cuda")]
        DeviceChoice::Cuda => Device::cuda(0),
        #[cfg(not(feature = "cuda"))]
        DeviceChoice::Cuda => {
            return Err(EngineError::Device(
                "this build has no CUDA support; rebuild with `--features cuda`".into(),
            ));
        }
    };
    // A device's default dtype is fixed process-wide by its first use, so a second engine in
    // one process (tests) can only reuse the dtype that is already set.
    if let Err(e) = device.configure(dtype)
        && device.settings().float_dtype != dtype
    {
        return Err(EngineError::Device(format!("cannot use {dtype:?} on {choice:?}: {e}")));
    }
    Ok(device)
}

pub struct EngineOptions {
    pub config: Config,
    /// Context tokens one request may use; the caches are allocated for it.
    pub ctx: usize,
    pub device: Device,
    pub device_name: String,
    pub dtype: FloatDType,
    /// Weight file, or `None` for random weights.
    pub weights: Option<PathBuf>,
    /// Seed for random weights.
    pub seed: u64,
    pub prefill_chunk: usize,
    /// Quantise the linear layers' weights at load (see `cursus_model::quant`). A quantised weight
    /// file loads as it is; this must then be None or the file's own spec.
    pub quant: Option<QuantSpec>,
    /// Decode greedy, unconstrained NCM requests by self-speculation when the model has a draft
    /// head (CUDA only). The parallel verify pass rounds differently from step-by-step decoding,
    /// so in bf16 a near tie may go the other way: off by default.
    pub speculate: bool,
    /// Keep the previous request's cache and prefill only the new part of a prompt that extends
    /// the previous prompt (see [`Engine`]).
    pub prefix_reuse: bool,
    /// Run a short greedy and a short sampled request at launch (`Engine::new` returns after
    /// them), so that the first real request does not pay for compiling the kernels and
    /// capturing the decode graphs.
    pub warmup: bool,
    /// Requests served at once (continuous batching, [`crate::batch`]); each slot gets caches
    /// for `ctx`. 1: one at a time.
    pub slots: usize,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum State {
    Tok {
        model: TokenLm,
        caches: Vec<LayerCache>,
        kept: Vec<TokKept>,
        graphs: TokGraphs,
    },
    Ncm {
        model: NcmLm,
        cache: NcmCache,
        kept: Vec<NcmKept>,
        graphs: NcmGraphs,
    },
    Looped(Box<Looped>),
    /// Moved into the continuous batcher ([`crate::batch::Batcher`]).
    Empty,
}

/// A cache state kept from the previous request: the tokens the cache held, a snapshot to
/// restore it, and the output at that point (the next token's logits, or the NCM's next
/// condition) when known. A later prompt that extends `tokens` restores the snapshot and
/// prefills only its new tokens. The engine keeps two: right after the prompt's prefill, and
/// at the end of the reply (whose fed-back tokens a next turn's prompt usually repeats).
pub(crate) struct Kept<S, O> {
    pub(crate) tokens: Vec<i32>,
    pub(crate) snapshot: S,
    pub(crate) out: Option<O>,
}

type TokKept = Kept<Vec<LayerSnapshot>, Tensor<3>>;
type NcmKept = Kept<NcmSnapshot, Tensor<3>>;

/// The token baseline's decode graphs, kept across requests (their caches keep their buffers).
#[derive(Default)]
pub(crate) struct TokGraphs {
    #[cfg(feature = "cuda")]
    greedy: cursus_model::legacy::tok::GraphedTok,
    #[cfg(feature = "cuda")]
    sampled: Option<cursus_model::legacy::tok::GraphedTok>,
}

/// The NCM's decode graphs, kept across requests.
pub(crate) struct NcmGraphs {
    #[cfg(feature = "cuda")]
    greedy: cursus_model::legacy::ncm::GraphedStep,
    #[cfg(feature = "cuda")]
    sampled: Option<cursus_model::legacy::ncm::GraphedStep>,
    #[cfg(feature = "cuda")]
    append: cursus_model::legacy::ncm::GraphedAppend,
    #[cfg(feature = "cuda")]
    speculator: cursus_model::Speculator,
}

// Derivable only without CUDA, where the struct is empty.
#[cfg_attr(not(feature = "cuda"), allow(clippy::derivable_impls))]
impl Default for NcmGraphs {
    fn default() -> Self {
        Self {
            #[cfg(feature = "cuda")]
            greedy: Default::default(),
            #[cfg(feature = "cuda")]
            sampled: None,
            #[cfg(feature = "cuda")]
            append: Default::default(),
            #[cfg(feature = "cuda")]
            speculator: cursus_model::Speculator::new(cursus_model::Acceptance::Verify),
        }
    }
}

/// The model and its caches, on the engine's worker thread ([`Engine`]).
pub(crate) struct Core {
    info: ModelInfo,
    pub(crate) vocab: Arc<Vocab>,
    pub(crate) device: Device,
    pub(crate) chunk: usize,
    /// Tokens the caches hold.
    pub(crate) capacity: usize,
    pub(crate) prefix_reuse: bool,
    /// Read by the graphed paths and the batcher's speculative NCM step.
    pub(crate) speculate: bool,
    pub(crate) state: Mutex<State>,
    /// The NCM hybrid and its decode session (then `state` is empty).
    hybrid: Option<Mutex<HybridState>>,
    guard: DeviceGuard,
}

/// The hybrid's decode options for a request: its sampling settings (seeded), verified mode
/// for constrained requests, the stop tokens, and `<tool_call>` / `</tool_call>` as the
/// mixed-block switch. Scoring needs the autoregressive row for every token.
pub(crate) fn hybrid_options(
    params: SamplingParams,
    constraint: Option<&dyn Constraint>,
    ids: Specials,
) -> cursus_model::legacy::hybrid::DecodeOptions {
    // CPU device sampling would fall back to a probability floor in the reference decoder.
    // Scored rows use the fast copy head and the host hook draws with the original params.
    let ar_only = constraint.is_some_and(Constraint::needs_logits);
    let device_draw = !ar_only && !params.is_greedy();
    cursus_model::legacy::hybrid::DecodeOptions {
        temperature: if device_draw { f64::from(params.temperature) } else { 0.0 },
        top_p: f64::from(params.top_p),
        top_k: params.top_k,
        seed: params.seed.unwrap_or_else(crate::sampling::entropy),
        verified: constraint.is_some(),
        ar_only,
        stop: [ids.im_end, ids.end_of_text, ids.im_start].iter().map(|&t| t as i32).collect(),
        switch_on: vec![ids.tool_call as i32],
        switch_off: vec![ids.tool_call_end as i32],
        ..Default::default()
    }
}

impl Core {
    /// The hybrid model and its first session, for the continuous batcher.
    pub(crate) fn take_hybrid(&mut self) -> Option<(HybridLm, FastSession)> {
        self.hybrid.take().map(|h| {
            let h = h.into_inner().unwrap_or_else(|p| p.into_inner());
            (h.model, h.session)
        })
    }
}

/// The NCM hybrid on the sequential engine: the model and one fast decode session, reset per
/// request (its buffers, and the graphs captured against them, are kept).
struct HybridState {
    model: HybridLm,
    session: FastSession,
    /// Kept points of the session (prefix reuse): after the last prompt, and at the end of
    /// its reply; a prompt that extends one restores it and prefills only the rest.
    kept: Vec<cursus_model::legacy::hybrid::HybridSnapshot>,
}

/// Burn initialises parameters when first used, drawing from the device's generator then.
/// Touching them all right after construction makes random weights depend on the seed alone.
struct Materialise;

impl ModuleMapper for Materialise {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|tensor| tensor)
    }
}

/// Builds a model with `build` and fills it: random weights (quantised per `quant`), a dense
/// weight file (quantised after loading per `quant`), or a quantised weight file.
fn load_model<M: Module>(
    weights: Option<&Path>,
    dtype: FloatDType,
    quant: Option<QuantSpec>,
    device: &Device,
    build: impl Fn() -> M,
) -> Result<M, EngineError> {
    let Some(path) = weights else {
        return Ok(quant::build(quant, &build).map(&mut Materialise));
    };
    if let Some(file) = quant::read_spec(path)? {
        if let Some(asked) = quant.filter(|q| *q != file) {
            return Err(EngineError::QuantMismatch { file: file.name(), asked: asked.name() });
        }
        return Ok(quant::load_quantized(path, dtype, &build)?.0);
    }
    let model = weights::load_weights(build(), path, dtype)?;
    match quant {
        Some(spec) => Ok(quant::quantize_model(&model, spec, device, &build)?),
        None => Ok(model),
    }
}

/// Tokens one slot's caches hold for a requested context `ctx`: whole concepts only, as the NCM
/// reads and writes `unit` tokens at a time.
pub fn planned_capacity(config: &Config, ctx: usize) -> usize {
    let unit = config.unit();
    ctx - ctx % unit
}

/// Key/value cache bytes the engine allocates for `slots` slots of `capacity` tokens each. The
/// one figure both [`Engine::new`] (reported as `cache_bytes`) and the device-memory budget
/// reserve, so a change to how many caches the engine holds changes both.
pub fn planned_cache_bytes(
    config: &Config,
    capacity: usize,
    slots: usize,
    dtype: FloatDType,
) -> usize {
    let one = match config {
        Config::Ncm(c) if c.hybrid.is_some() => {
            cursus_model::legacy::hybrid::hybrid_cache_bytes(c, capacity, itemsize(dtype), 1)
        }
        _ => cache_bytes(config, capacity, itemsize(dtype), 1),
    };
    slots.max(1) * one
}

/// Bytes of one float of `dtype`.
pub fn itemsize(dtype: FloatDType) -> usize {
    match dtype {
        FloatDType::F64 => 8,
        FloatDType::F32 | FloatDType::Flex32 => 4,
        _ => 2,
    }
}

impl Core {
    /// Builds the model (loading `options.weights` or initialising random weights) and
    /// allocates the caches for `options.ctx` tokens.
    /// Loads the model and allocates its runtime state on the caller's device thread.
    pub(crate) fn build(
        options: EngineOptions,
        vocab: Arc<Vocab>,
        guard: DeviceGuard,
    ) -> Result<Self, EngineError> {
        let EngineOptions {
            config,
            ctx,
            device,
            device_name,
            dtype,
            weights,
            seed,
            prefill_chunk,
            quant,
            speculate,
            prefix_reuse,
            warmup,
            slots,
        } = options;
        if vocab.len() != config.vocab_size() {
            return Err(EngineError::VocabMismatch {
                table: vocab.len(),
                model: config.vocab_size(),
            });
        }
        let unit = config.unit();
        let min = 2 * unit;
        if ctx < min {
            return Err(EngineError::ContextTooSmall { ctx, min });
        }
        // Whole concepts only: the NCM reads and writes `k` tokens at a time.
        let capacity = planned_capacity(&config, ctx);
        device.seed(seed);
        let mut hybrid = None;
        let (state, params, arch) = match &config {
            Config::Tok(cfg) => {
                let build = || TokenLm::new(cfg, &device);
                let model = load_model(weights.as_deref(), dtype, quant, &device, build)?;
                let caches = model.make_cache(capacity, 1, &device);
                // Counted on a dense model that is never initialised: a quantised one holds codes.
                let params = TokenLm::new(cfg, &device).parts().total();
                let state =
                    State::Tok { model, caches, kept: Vec::new(), graphs: TokGraphs::default() };
                (state, params, "tok")
            }
            Config::Ncm(cfg) if cfg.hybrid.is_some() => {
                let build = || HybridLm::new(cfg, &device);
                let model = load_model(weights.as_deref(), dtype, quant, &device, build)?;
                let session = FastSession::new(&model, capacity, &device);
                let params = HybridLm::new(cfg, &device).parts().inference();
                hybrid = Some(Mutex::new(HybridState { model, session, kept: Vec::new() }));
                (State::Empty, params, "hybrid")
            }
            Config::Ncm(cfg) => {
                let build = || NcmLm::new(cfg, &device);
                let model = load_model(weights.as_deref(), dtype, quant, &device, build)?;
                let cache = model.make_cache(capacity, 1, &device);
                let params = NcmLm::new(cfg, &device).parts().total();
                let state =
                    State::Ncm { model, cache, kept: Vec::new(), graphs: NcmGraphs::default() };
                (state, params, "legacy-ncm")
            }
        };
        let info = ModelInfo {
            arch,
            params,
            ctx: capacity,
            cache_bytes: planned_cache_bytes(&config, capacity, slots, dtype),
            dtype: format!("{dtype:?}").to_lowercase(),
            device: device_name,
            vocab_size: config.vocab_size(),
            unit,
        };
        let core = Self {
            info,
            vocab,
            device,
            chunk: prefill_chunk.max(unit),
            capacity,
            prefix_reuse,
            speculate,
            state: Mutex::new(state),
            hybrid,
            guard,
        };
        if warmup {
            core.warm_up()?;
        }
        core.check_pool(|| core.forget_kept())?;
        Ok(core)
    }

    /// Compiles the prefill kernels for a full prefill chunk (on a throwaway cache:
    /// [`NcmLm::warm_up`], or the token baseline's equivalent), then serves two throwaway
    /// requests (greedy, then sampled) long enough for the decode graphs to be captured (past
    /// the NCM's cross-attention ring), compiling every decode kernel on the way, and forgets
    /// them. Only a lost device is an error here: a real request would meet any other again.
    fn warm_up(&self) -> Result<(), EngineError> {
        let ids = self.vocab.ids;
        let unit = self.info.unit;
        let shapes = self.chunk.min(self.capacity.saturating_sub(2 * unit)).max(unit);
        {
            let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            match &*state {
                State::Ncm { model, .. } => model.warm_up(shapes, self.chunk, &self.device),
                State::Empty | State::Looped(_) => {}
                State::Tok { model, .. } => {
                    // A throwaway cache: a prefill of `shapes` tokens, then one step.
                    let mut caches = model.make_cache(shapes + 1, 1, &self.device);
                    let prompt = self.int_tensor(&vec![ids.pad as i32; shapes]);
                    model.prefill(prompt, &mut caches, self.chunk);
                    let logits = model.step(self.int_tensor(&[ids.pad as i32]), &mut caches);
                    drop(logits.into_data());
                }
            }
        }
        let len = (self.capacity / 2).clamp(unit, 1024);
        let never = AtomicBool::new(false);
        for sampling in [
            SamplingParams::GREEDY,
            SamplingParams { temperature: 0.8, top_k: 40, top_p: 0.95, seed: Some(0) },
        ] {
            let request = GenRequest {
                stable_prefix: 0,
                background: false,
                prompt: vec![ids.pad; len],
                max_tokens: 4 * unit,
                sampling,
                constraint: None,
                cancel: Default::default(),
            };
            if let Err(lost @ EngineError::DeviceLost(_)) =
                self.generate(request, &never, &mut |_| true)
            {
                return Err(lost);
            }
        }
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match &mut *state {
            State::Tok { caches, kept, .. } => {
                caches.iter_mut().for_each(LayerCache::reset);
                kept.clear();
            }
            State::Ncm { cache, kept, .. } => {
                cache.reset();
                kept.clear();
            }
            State::Empty | State::Looped(_) => {}
        }
        Ok(())
    }

    fn int_tensor(&self, ids: &[i32]) -> Tensor<2, Int> {
        Tensor::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), &self.device)
    }

    /// Whether requests may take the graphed device paths: CUDA with the fused kernels and
    /// graphs on.
    #[cfg(feature = "cuda")]
    fn graphs(&self) -> bool {
        cursus_model::fused::graphs_active(&self.device)
    }
}

/// The device sampler's settings for a sampled request.
#[cfg(feature = "cuda")]
pub(crate) fn device_sampling(params: SamplingParams) -> cursus_model::sample::SampleSettings {
    cursus_model::sample::SampleSettings {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        seed: params.seed.unwrap_or_else(crate::sampling::entropy),
        counter: 0,
    }
}

pub(crate) fn read_logits(logits: &Tensor<3>) -> Vec<f32> {
    let values = logits.to_data_as::<f32>().try_into_vec::<f32>().expect("logits are floats");
    cursus_model::nan_picks::note_host(&values);
    values
}

pub(crate) fn read_ids(tokens: &Tensor<2, Int>) -> Vec<u32> {
    tokens
        .to_data_as::<i32>()
        .try_into_vec::<i32>()
        .expect("tokens are integers")
        .into_iter()
        .map(|id| id.max(0) as u32)
        .collect()
}

/// Mutable state of one generation, shared by both architectures.
struct Run<'a> {
    stable_prefix: usize,
    sampler: Sampler,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    params: SamplingParams,
    constraint: Option<Box<dyn Constraint>>,
    ids: Specials,
    on_token: &'a mut dyn FnMut(u32) -> bool,
    /// Set when the listener left: the decode loops check it before each step.
    cancel: &'a AtomicBool,
    max_tokens: usize,
    emitted: usize,
}

impl Run<'_> {
    /// Chooses a token from `logits`; with nothing allowed, ends the reply.
    fn choose(&mut self, logits: &[f32], concept_end: Option<u32>) -> u32 {
        self.sampler.pick_next(logits, self.constraint.as_deref(), self.ids, concept_end)
    }

    fn advance(&mut self, token: u32) {
        if let Some(constraint) = &mut self.constraint {
            constraint.advance(token);
        }
    }

    /// Hands a token to the listener and says whether to go on: stop for a stop token or when
    /// nobody is listening, limit when the token limit is reached.
    fn emit(&mut self, token: u32) -> Emit {
        self.emitted += 1;
        if !(self.on_token)(token) {
            return Emit::Stop;
        }
        if self.ids.is_stop(token) {
            return Emit::Stop;
        }
        if self.emitted >= self.max_tokens { Emit::Limit } else { Emit::Go }
    }
}

enum Emit {
    Go,
    Stop,
    Limit,
}

mod guard;
mod hook;
mod inference;
mod looped;
mod worker;

pub use guard::DeviceGuard;
pub(crate) use guard::Stopped;
pub(crate) use hook::with_hooks;
use looped::Looped;
pub use looped::{LoopedOptions, loop_ledger};
pub use worker::Engine;
pub(crate) use worker::{Event, Job, NAN_CHECK_TOKENS};
