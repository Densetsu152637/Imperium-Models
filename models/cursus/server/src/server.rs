//! The HTTP server: llama-server's endpoints, as far as Imperium and OpenAI clients use them.
//!
//! | Route | Purpose |
//! |---|---|
//! | `GET /health` | 200 `{"status":"ok"}` when the model is loaded, 503 while it loads (Imperium polls this) or, with `error.reason` `device_lost`, after the GPU was lost |
//! | `GET /v1/models` | the one loaded model |
//! | `GET /props` | `default_generation_settings.n_ctx` (the context one request gets), slots and their state, the queue, cache size |
//! | `POST /v1/chat/completions` | chat completion, optionally streamed as server-sent events |
//! | `POST /v1/images/labels` | region labels for one inline image, when vision is configured |
//! | `POST /tokenize`, `POST /detokenize` | the model's own tokenizer (Imperium counts context with it) |
//! | `POST /apply-template` | the rendered prompt for `messages` and `tools` |

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{StatusCode, header};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use cursus_guard::loss::DeviceLost;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;

use crate::api::{
    self, ApiError, ChatRequest, chunk_json, completion_json, parse_chat_request, tool_call_id,
    tool_call_json, usage_chunk_json,
};
use crate::chat::{self, Event, OutputParser, Reply};
use crate::constrain::{Constraint, SchemaGuard, ToolCallGuard};
use crate::engine::{Backend, EngineError, Finish, GenRequest, GenStats, Stopped};
use crate::registry::{ActiveGuard, ModelEntry};
use crate::sampling::SamplingParams;
use crate::scoring::{self, Trace};
use crate::vision::VisionConfig;
use crate::vocab::Vocab;

mod vision;

/// Largest request body: long contexts are sent whole.
const MAX_BODY_BYTES: usize = 1 << 30;

/// Shared by every handler.
pub struct AppState {
    /// The served models; the first is the default for requests that name none.
    models: Vec<Arc<ModelEntry>>,
    /// Why the server broke, if generation panicked on the caller's thread.
    broken: Arc<OnceLock<Stopped>>,
    /// Set when a model lost the device while loading.
    lost: OnceLock<DeviceLost>,
    /// The main model's name, path and slots (also `models[0]`).
    pub alias: String,
    pub model_path: String,
    pub slots: usize,
    /// Device bytes the models may reserve together, if limited.
    pub vram_budget: Option<usize>,
    pub defaults: SamplingParams,
    vision: VisionConfig,
    image_requests: Arc<Semaphore>,
    counter: AtomicU64,
    /// Requests that named a model this single-model server does not serve.
    mismatches: AtomicU64,
}

impl AppState {
    /// A server whose model is still loading; `set_backend` finishes it.
    pub fn loading(alias: &str, model_path: &str, slots: usize, defaults: SamplingParams) -> Self {
        Self::loading_many(vec![ModelEntry::new(alias, model_path, slots, 0)], None, defaults)
    }

    /// A server for several models, the first being the default. `entries` must not be empty.
    pub fn loading_many(
        entries: Vec<ModelEntry>,
        vram_budget: Option<usize>,
        defaults: SamplingParams,
    ) -> Self {
        let models: Vec<Arc<ModelEntry>> = entries.into_iter().map(Arc::new).collect();
        let main = &models[0];
        Self {
            alias: main.alias.clone(),
            model_path: main.path.clone(),
            slots: main.slots,
            models,
            broken: Arc::new(OnceLock::new()),
            lost: OnceLock::new(),
            vram_budget,
            defaults,
            vision: VisionConfig::default(),
            image_requests: Arc::new(Semaphore::new(vision::MAX_CONCURRENT_REQUESTS)),
            counter: AtomicU64::new(0),
            mismatches: AtomicU64::new(0),
        }
    }

    pub fn ready(backend: Arc<dyn Backend>, alias: &str, defaults: SamplingParams) -> Self {
        let state = Self::loading(alias, "", 1, defaults);
        state.set_backend(backend);
        state
    }

    /// Sets the image observation mode before serving requests.
    pub fn with_vision(mut self, vision: VisionConfig) -> Self {
        self.vision = vision;
        self
    }

    /// Finishes the main model's load.
    pub fn set_backend(&self, backend: Arc<dyn Backend>) {
        self.models[0].set_backend(backend);
    }

    /// Records that the main model failed to load.
    pub fn set_failure(&self, message: String) {
        self.models[0].set_failure(message);
    }

    /// Records a load failure that no model has recorded (a panic while loading).
    pub fn set_failure_if_none(&self, message: String) {
        if self.failure().is_none() {
            self.models[0].set_failure(message);
        }
    }

    /// Records that a model lost the device while loading.
    pub fn set_device_lost(&self, lost: DeviceLost) {
        self.lost.set(lost).ok();
    }

    /// The loss of the device, once any model met it. The process must then end.
    pub fn device_lost(&self) -> Option<DeviceLost> {
        let here = self.lost.get().or_else(|| self.broken.get()?.lost());
        here.cloned().or_else(|| self.models.iter().find_map(|m| m.backend().ok()?.device_lost()))
    }

    /// The served models, main first.
    pub fn models(&self) -> &[Arc<ModelEntry>] {
        &self.models
    }

    /// Why a model failed to load, if one did.
    pub fn failure(&self) -> Option<String> {
        self.models.iter().find_map(|m| m.failure().cloned())
    }

    /// The model a request names, without side effects: by alias, the main model when it names
    /// none, and (as before with one model) the main model for an unknown name unless several
    /// are served. The bool says the name was unknown and the main model stands in.
    fn resolve(&self, name: Option<&str>) -> Result<(&Arc<ModelEntry>, bool), ApiError> {
        let Some(name) = name.filter(|n| !n.is_empty()) else {
            return Ok((&self.models[0], false));
        };
        match self.models.iter().find(|m| m.alias == name) {
            Some(model) => Ok((model, false)),
            None if self.models.len() == 1 => Ok((&self.models[0], true)),
            None => Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                format!("the model `{name}` is not served here"),
            )),
        }
    }

    /// The model a chat request names (see [`Self::resolve`]); call once per request: every
    /// stand-in is counted, and the first is logged.
    pub fn model(&self, name: Option<&str>) -> Result<&Arc<ModelEntry>, ApiError> {
        let (model, stood_in) = self.resolve(name)?;
        // Generic OpenAI clients send their own model name: serve it, but say so once.
        if stood_in && self.mismatches.fetch_add(1, Ordering::Relaxed) == 0 {
            eprintln!(
                "cursus-server: model `{}` asked for, serving `{}` (one model is loaded: any name is served)",
                name.unwrap_or_default(),
                model.alias
            );
        }
        Ok(model)
    }

    /// Requests so far that named a model this single-model server does not serve.
    pub fn model_mismatches(&self) -> u64 {
        self.mismatches.load(Ordering::Relaxed)
    }

    /// The backend of the model a request names; 503 until every model is loaded.
    fn backend_of(&self, name: Option<&str>) -> Result<&Arc<dyn Backend>, ApiError> {
        if let Some(lost) = self.device_lost() {
            return Err(ApiError::device_lost(&lost));
        }
        if let Some(failed) = self.models.iter().find(|m| m.failure().is_some()) {
            failed.backend()?;
        }
        if let Some(loading) = self.models.iter().find(|m| !m.is_loaded()) {
            loading.backend()?;
        }
        let backend = self.resolve(name)?.0.backend()?;
        // A panic in any model breaks the whole server: every request, `/health` included,
        // answers 503 so that Imperium's supervisor restarts it.
        let broken = self
            .broken
            .get()
            .map(Stopped::message)
            .or_else(|| self.models.iter().find_map(|m| m.backend().ok()?.broken()));
        match broken {
            Some(message) => Err(ApiError::unavailable(format!(
                "the model stopped after an internal error: {message}"
            ))),
            None => Ok(backend),
        }
    }

    /// The loaded backend, or why there is none to serve with: still loading, failed to load,
    /// or broken by a panic (then every request, `/health` included, answers 503, so that
    /// Imperium's supervisor restarts the server).
    fn backend(&self) -> Result<&Arc<dyn Backend>, ApiError> {
        self.backend_of(None)
    }

    fn next_id(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        format!("{:x}{n:04x}", now & 0xFFFF_FFFF_FFFF)
    }

    /// Every model's state, slots, reservation and load, for `/health`, `/props` and `/v1/models`.
    fn status_json(&self) -> Vec<Value> {
        self.models
            .iter()
            .map(|m| {
                let ctx = m.backend().ok().map(|b| b.info().ctx);
                json!({
                    "id": m.alias,
                    "state": m.state_name(),
                    "slots": m.slots,
                    "slots_processing": m.processing(), // requests admitted and not finished, queued ones included
                    "requests_served": m.served(),
                    "n_ctx": ctx,
                    "reserved_bytes": m.reserved_bytes,
                })
            })
            .collect()
    }

    fn reserved_bytes(&self) -> usize {
        self.models.iter().map(|m| m.reserved_bytes).sum()
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    let chat_limit =
        if state.vision.enabled() { vision::MAX_REQUEST_BYTES } else { MAX_BODY_BYTES };
    let chat_routes = Router::new()
        .route("/apply-template", post(vision::apply_template))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .layer(DefaultBodyLimit::max(chat_limit));
    Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/props", get(props))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .merge(chat_routes)
        .merge(vision::routes())
        .with_state(state)
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    match state.backend() {
        Ok(_) => Json(json!({"status": "ok"})).into_response(),
        Err(error) => error.into_response(),
    }
}

fn unix_time() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

async fn models(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    state.backend()?;
    let data: Vec<Value> = state
        .models()
        .iter()
        .filter_map(|m| {
            let info = m.backend().ok()?.info();
            Some(json!({
                "id": m.alias,
                "object": "model",
                "created": unix_time(),
                "owned_by": "cursus-server",
                "meta": {
                    "arch": info.arch,
                    "n_params": info.params,
                    "n_ctx": info.ctx,
                    "n_vocab": info.vocab_size,
                    "n_slots": m.slots,
                },
            }))
        })
        .collect();
    Ok(Json(json!({ "object": "list", "data": data })))
}

async fn props(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let backend = state.backend()?;
    let info = backend.info();
    let slots = backend.slots();
    let batching = slots.as_ref().map(|r| {
        let mean =
            if r.decode_steps == 0 { 0.0 } else { r.decode_rows as f64 / r.decode_steps as f64 };
        json!({
            "slots": r.slots.iter().map(|s| json!({
                "id": s.id,
                "state": s.state,
                "is_processing": s.state != "idle",
                "n_tokens": s.tokens,
                "n_prompt_tokens": s.prompt_tokens,
                "n_decoded": s.generated,
            })).collect::<Vec<_>>(),
            "queued": r.queued,
            "served": r.served,
            "forks": r.forks,
            "decode_steps": r.decode_steps,
            "mean_batch": mean,
        })
    });
    let processing = slots.as_ref().map(|r| r.slots.iter().filter(|s| s.state != "idle").count());
    Ok(Json(json!({
        "capabilities": {
            "logprobs": true,
            "n_probs": true,
            "forced_continuation": true,
            "json_schema": true,
            "tool_choice_required": true,
            "images": state.vision.enabled(),
        },
        "default_generation_settings": {
            "n_ctx": info.ctx,
            "params": {
                "n_ctx": info.ctx,
                "temperature": f64::from((state.defaults.temperature * 1e4).round()) / 1e4,
                "top_k": state.defaults.top_k,
                "top_p": f64::from((state.defaults.top_p * 1e4).round()) / 1e4,
            },
        },
        "total_slots": state.slots,
        "is_processing": processing.map(|n| n > 0),
        "n_processing": processing,
        "batching": batching,
        "models": state.status_json(),
        "vram_budget_bytes": state.vram_budget,
        "vram_reserved_bytes": state.reserved_bytes(),
        "model_path": state.model_path,
        "model_alias": state.alias,
        "chat_template": "",
        "ncm": {
            "arch": info.arch,
            "n_params": info.params,
            "dtype": info.dtype,
            "device": info.device,
            "cache_bytes": info.cache_bytes,
            "tokens_per_pass": info.unit,
        },
    })))
}

fn engine_error(error: EngineError) -> ApiError {
    match error {
        EngineError::ContextExceeded { prompt, ctx: n_ctx } => {
            let mut api = ApiError::invalid(format!(
                "the request has {prompt} tokens but the context is {n_ctx}"
            ));
            api.kind = "exceed_context_size_error";
            api.extra = Some(json!({"n_prompt_tokens": prompt, "n_ctx": n_ctx}));
            api
        }
        EngineError::EmptyPrompt => ApiError::invalid("the prompt is empty"),
        EngineError::DeviceLost(lost) => ApiError::device_lost(&lost),
        other => {
            ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", other.to_string())
        }
    }
}

// ----------------------------------------------------------------------- tokenizer endpoints

async fn tokenize(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let backend = state.backend_of(body.get("model").and_then(Value::as_str))?;
    let content = match body.get("content") {
        Some(Value::String(text)) => text.clone(),
        _ => return Err(ApiError::invalid("`content` must be a string")),
    };
    let parse_special = body.get("parse_special").and_then(Value::as_bool).unwrap_or(true);
    // The tokenizer always reads special tokens written in text; without `parse_special` they
    // are defused so they come out as ordinary text.
    let text = if parse_special { content } else { chat::defuse(&content) };
    let tokens = backend.vocab().encode(&text).map_err(|e| ApiError::invalid(e.to_string()))?;
    Ok(Json(json!({ "tokens": tokens })))
}

async fn detokenize(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let backend = state.backend_of(body.get("model").and_then(Value::as_str))?;
    let tokens: Vec<u32> = body
        .get("tokens")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::invalid("`tokens` must be a list of ids"))?
        .iter()
        .filter_map(|t| t.as_u64().map(|t| t as u32))
        .collect();
    Ok(Json(json!({ "content": backend.vocab().decode(&tokens) })))
}

// ------------------------------------------------------------------------- chat completions

/// What the generation thread sends back.
enum Message {
    Token(u32),
    Done(Result<GenStats, EngineError>),
}

/// Starts generation on a blocking thread and returns the channel its tokens arrive on. The
/// thread stops by itself when the receiver is dropped (the client left). A panic in the backend
/// fails the request and marks the server broken (`broken`); `running` counts the request as
/// running until the thread ends.
fn start_generation(
    backend: Arc<dyn Backend>,
    broken: Arc<OnceLock<Stopped>>,
    request: GenRequest,
    running: ActiveGuard,
) -> mpsc::Receiver<Message> {
    let (tx, rx) = mpsc::channel(256);
    // A client that leaves drops the receiver: abandon the request then, even mid-prefill,
    // before any token would have noticed.
    let (watch, cancel) = (tx.clone(), request.cancel.clone());
    #[cfg(test)]
    let close_observer = running.take_close_observer();
    tokio::spawn(async move {
        watch.closed().await;
        #[cfg(test)]
        let cancel_on_close = close_observer.as_ref().is_none_or(|observer| !observer.omit_cancel);
        #[cfg(not(test))]
        let cancel_on_close = true;
        if cancel_on_close {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(test)]
        if let Some(observer) = close_observer {
            (observer.closed)(cancel.load(std::sync::atomic::Ordering::Acquire));
        }
    });
    tokio::task::spawn_blocking(move || {
        let _running = running;
        let sender = tx.clone();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend
                .generate(request, &mut |token| sender.blocking_send(Message::Token(token)).is_ok())
        }));
        let result = result.unwrap_or_else(|panic| {
            let stopped = Stopped::from_panic(panic.as_ref());
            broken.set(stopped.clone()).ok();
            Err(stopped.error())
        });
        tx.blocking_send(Message::Done(result)).ok();
    });
    rx
}

struct Prepared {
    entry: Arc<ModelEntry>,
    request: ChatRequest,
    generation: GenRequest,
    check: ReplyCheck,
}

enum ReplyCheck {
    Ordinary,
    Strict(SchemaGuard),
    Scores { trace: Trace, emitted: Vec<u32>, forced: Vec<u32> },
}

fn output_check(
    request: &ChatRequest,
    vocab: &Arc<Vocab>,
    generation: &mut GenRequest,
    remaining: usize,
) -> Result<ReplyCheck, ApiError> {
    let guard = match &request.output {
        api::Output::Ordinary => {
            if !request.tools.is_empty() {
                generation.constraint = Some(Box::new(ToolCallGuard::new(vocab.clone())));
            }
            return Ok(ReplyCheck::Ordinary);
        }
        api::Output::Json(schema) => SchemaGuard::json(vocab.clone(), schema),
        api::Output::Required => SchemaGuard::required(vocab.clone(), &request.tools),
        api::Output::Scores { count, forced } => {
            let forced = match forced {
                None => Vec::new(),
                Some(text) => {
                    let tokens = chat::continuation(vocab, text).map_err(ApiError::invalid)?;
                    if tokens.len() > remaining.min(generation.max_tokens) {
                        return Err(ApiError::invalid("forced_continuation exceeds token budget"));
                    }
                    generation.max_tokens = tokens.len();
                    tokens
                }
            };
            let (constraint, trace) = scoring::track(None, *count, forced.clone());
            generation.constraint = Some(constraint);
            return Ok(ReplyCheck::Scores { trace, emitted: Vec::new(), forced });
        }
    }
    .map_err(ApiError::invalid)?;
    generation.constraint = Some(Box::new(guard.clone()));
    Ok(ReplyCheck::Strict(guard))
}

fn invalid_reply(message: impl Into<String>) -> ApiError {
    ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_output_error", message)
}

impl ReplyCheck {
    fn observe(&mut self, token: u32, vocab: &Vocab) -> Result<(), ApiError> {
        match self {
            Self::Strict(guard) => {
                // Replay before the parser can normalise a missing arguments field into {}.
                if !guard.allows(token) {
                    return Err(invalid_reply("token violates the requested schema"));
                }
                guard.advance(token);
            }
            Self::Scores { emitted, .. } if !vocab.ids.is_stop(token) => emitted.push(token),
            _ => {}
        }
        Ok(())
    }

    fn finish(
        self,
        reply: &mut Reply,
        finish: Finish,
        vocab: &Vocab,
    ) -> Result<Option<Value>, ApiError> {
        match self {
            Self::Ordinary => Ok(None),
            Self::Strict(guard) => {
                if finish == Finish::Length || !guard.allows(vocab.ids.im_end) {
                    return Err(invalid_reply("incomplete constrained response"));
                }
                guard.validate(reply).map_err(invalid_reply)?;
                Ok(None)
            }
            Self::Scores { trace, emitted, forced } => {
                if !forced.is_empty() {
                    if emitted != forced {
                        return Err(invalid_reply("incomplete forced continuation"));
                    }
                    // The ordinary chat parser trims leading and trailing whitespace.
                    reply.content = vocab.decode(&forced);
                }
                let scores = trace.finish().map_err(invalid_reply)?;
                let rows =
                    scores["content"].as_array().ok_or_else(|| invalid_reply("no scores"))?;
                if !rows
                    .iter()
                    .map(|row| row["token_id"].as_u64())
                    .eq(emitted.iter().map(|&id| Some(u64::from(id))))
                {
                    return Err(invalid_reply("scores do not match emitted tokens"));
                }
                Ok(Some(scores))
            }
        }
    }
}

fn prepare(state: &AppState, body: &Value) -> Result<(Arc<dyn Backend>, Prepared), ApiError> {
    let name = body.get("model").and_then(Value::as_str);
    let backend = state.backend_of(name)?.clone();
    let entry = state.model(name)?.clone();
    let prepared = prepare_for(body, &state.defaults, backend.as_ref(), entry)?;
    Ok((backend, prepared))
}

fn prepare_for(
    body: &Value,
    defaults: &SamplingParams,
    backend: &dyn Backend,
    entry: Arc<ModelEntry>,
) -> Result<Prepared, ApiError> {
    check_slot(body, entry.slots)?;
    let request = parse_chat_request(body, defaults)?;
    let align = match body.get("align_prefix") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(value)) => *value,
        Some(_) => return Err(ApiError::invalid("align_prefix must be a boolean")),
    };
    let info = backend.info();
    let (prompt, stable_prefix) = if align && info.arch == "legacy-ncm" {
        chat::encode_aligned_prefix(backend.vocab(), &request.messages, &request.tools, info.unit)
    } else {
        let text = chat::render(&request.messages, &request.tools, true);
        backend.vocab().encode(&text).map(|tokens| (tokens, 0))
    }
    .map_err(|e| ApiError::invalid(e.to_string()))?;
    backend.check_prompt(prompt.len()).map_err(engine_error)?;
    let remaining = info.ctx.saturating_sub(prompt.len());
    let mut generation = GenRequest {
        prompt,
        stable_prefix,
        background: match body.get("priority") {
            None | Some(Value::Null) => false,
            Some(Value::String(value)) if value == "interactive" => false,
            Some(Value::String(value)) if value == "background" => true,
            Some(_) => return Err(ApiError::invalid("priority must be interactive or background")),
        },
        max_tokens: request.max_tokens.unwrap_or(usize::MAX),
        sampling: request.sampling,
        constraint: None,
        cancel: Default::default(),
    };
    let check = output_check(&request, backend.vocab(), &mut generation, remaining)?;
    Ok(Prepared { entry, request, generation, check })
}

/// Rejects an `id_slot` outside the model's slots (`-1` and `null` mean any slot, as in
/// llama-server). The request is not yet pinned to the slot.
fn check_slot(body: &Value, slots: usize) -> Result<(), ApiError> {
    let raw = body.get("id_slot").filter(|v| !v.is_null());
    if raw.is_some_and(|v| v.as_i64().is_none()) {
        return Err(ApiError::invalid("`id_slot` must be an integer"));
    }
    match raw.and_then(Value::as_i64) {
        Some(id) if id >= slots as i64 || id < -1 => Err(ApiError::invalid(format!(
            "`id_slot` {id} is outside this model's {slots} slot(s)"
        ))),
        _ => Ok(()),
    }
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let (backend, prepared) = vision::prepare_chat(&state, request).await?;
    let id = format!("chatcmpl-{}", state.next_id());
    let created = unix_time();
    let Prepared { entry, request, generation, check } = prepared;
    let parse_tools = !request.tools.is_empty();
    let model = entry.alias.clone();
    let cache_bytes = backend.info().cache_bytes;
    let rx = start_generation(backend.clone(), state.broken.clone(), generation, entry.begin());
    if request.stream {
        Ok(stream_response(backend, rx, request, parse_tools, id, model, created, cache_bytes))
    } else {
        let meta = Completion { id, model, created, cache_bytes };
        collect_response(backend, rx, parse_tools, check, meta).await
    }
}

struct Completion {
    id: String,
    model: String,
    created: u64,
    cache_bytes: usize,
}

async fn collect_response(
    backend: Arc<dyn Backend>,
    mut rx: mpsc::Receiver<Message>,
    parse_tools: bool,
    mut check: ReplyCheck,
    meta: Completion,
) -> Result<Response, ApiError> {
    let vocab = backend.vocab().clone();
    let mut parser = OutputParser::new(&vocab, parse_tools);
    let mut reply = Reply::default();
    let mut stats = None;
    while let Some(message) = rx.recv().await {
        match message {
            Message::Token(token) => {
                check.observe(token, &vocab)?;
                parser.push(token).into_iter().for_each(|e| reply.apply(e));
            }
            // Stop here: the cancel watcher holds a sender until `rx` drops, so the channel
            // never closes while we read it (`Done` is the last message).
            Message::Done(result) => {
                stats = Some(result.map_err(engine_error)?);
                break;
            }
        }
    }
    parser.finish().into_iter().for_each(|e| reply.apply(e));
    let stats = stats.ok_or_else(|| {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "generation stopped early")
    })?;
    let scores = check.finish(&mut reply, stats.finish, &vocab)?;
    let Completion { id, model, created, cache_bytes } = meta;
    let mut body = completion_json(&id, created, &model, &reply, &stats, cache_bytes);
    if let Some(scores) = scores {
        body["choices"][0]["logprobs"] = scores;
    }
    Ok(Json(body).into_response())
}

fn sse(value: &Value) -> SseEvent {
    SseEvent::default().data(value.to_string())
}

/// Streams the reply as server-sent events: a role chunk, content / reasoning / tool-call
/// deltas as the parser finds them, a chunk with the finish reason and timings, an optional
/// usage chunk, and `[DONE]`.
#[allow(clippy::too_many_arguments)]
fn stream_response(
    backend: Arc<dyn Backend>,
    mut rx: mpsc::Receiver<Message>,
    request: ChatRequest,
    parse_tools: bool,
    id: String,
    model: String,
    created: u64,
    cache_bytes: usize,
) -> Response {
    let (out, out_rx) = mpsc::channel::<Result<SseEvent, Infallible>>(64);
    tokio::spawn(async move {
        let vocab = backend.vocab().clone();
        let mut parser = OutputParser::new(&vocab, parse_tools);
        let chunk =
            |delta: Value, finish: Option<&str>| chunk_json(&id, created, &model, delta, finish);
        let role = chunk(json!({"role": "assistant", "content": ""}), None);
        if out.send(Ok(sse(&role))).await.is_err() {
            return;
        }
        let mut calls = 0usize;
        let mut stats = None;
        let mut failure = None;
        loop {
            // A client that leaves during the prefill sends no token to fail on: watch for it,
            // and drop `rx` below to stop the generation.
            let message = tokio::select! {
                message = rx.recv() => message,
                () = out.closed() => return,
            };
            let Some(message) = message else { break };
            let events = match message {
                Message::Token(token) => parser.push(token),
                Message::Done(result) => {
                    match result {
                        Ok(done) => stats = Some(done),
                        Err(error) => failure = Some(error),
                    }
                    break;
                }
            };
            for event in events {
                let delta = match event {
                    Event::Content(text) => json!({"content": text}),
                    Event::Reasoning(text) => json!({"reasoning_content": text}),
                    Event::ToolCall { name, arguments } => {
                        let call = tool_call_json(
                            calls,
                            &tool_call_id(&id, calls),
                            &name,
                            &arguments,
                            true,
                        );
                        calls += 1;
                        json!({"tool_calls": [call]})
                    }
                };
                if out.send(Ok(sse(&chunk(delta, None)))).await.is_err() {
                    // The client left: dropping `rx` below stops the generation.
                    return;
                }
            }
        }
        for event in parser.finish() {
            let delta = match event {
                Event::Content(text) => json!({"content": text}),
                Event::Reasoning(text) => json!({"reasoning_content": text}),
                Event::ToolCall { .. } => continue,
            };
            out.send(Ok(sse(&chunk(delta, None)))).await.ok();
        }
        if let Some(error) = failure {
            let body = engine_error(error).body();
            out.send(Ok(SseEvent::default().data(body.to_string()))).await.ok();
        } else if let Some(stats) = stats {
            let reason = api::finish_reason(stats.finish, calls > 0);
            let mut last = chunk(json!({}), Some(reason));
            last["timings"] = api::timings_json(&stats, cache_bytes);
            out.send(Ok(sse(&last))).await.ok();
            if request.include_usage {
                let usage = usage_chunk_json(&id, created, &model, &stats, cache_bytes);
                out.send(Ok(sse(&usage))).await.ok();
            }
        }
        out.send(Ok(SseEvent::default().data("[DONE]"))).await.ok();
    });
    let stream = ReceiverStream::new(out_rx).map(|event| event);
    let mut response = Sse::new(stream).into_response();
    response.headers_mut().insert(header::CACHE_CONTROL, "no-cache".parse().expect("header"));
    response
}

/// Binds the server's routes to `listener` and serves until `shutdown` resolves.
pub async fn serve(
    listener: tokio::net::TcpListener,
    state: Arc<AppState>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, router(state)).with_graceful_shutdown(shutdown).await
}
