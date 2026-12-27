//! Continuous batching (`--parallel N`, N > 1): up to N requests decode together, one batched
//! model step per iteration, on the engine's single worker thread.
//!
//! Each slot owns its caches (sized for the per-request context) and its kept prompt prefixes
//! ([`Kept`]). Every iteration of [`Batcher::serve`]:
//!
//! 1. takes new requests into a FIFO queue, and drops requests whose listener left;
//! 2. starts queued requests on free slots, withholding background requests while any
//!    interactive request waits. It picks the slot whose kept prefix the prompt extends
//!    furthest (restored, then only the rest prefilled), else the least recently used one. A
//!    request whose prompt equals one a slot is prefilling right now waits instead, and is
//!    **forked** from that slot when its prefill ends: the caches are copied into the waiting
//!    request's slot ([`cursus_model::NcmCache::copy_from`]), so identical prompts (the samples of
//!    a self-consistency call) are prefilled once;
//! 3. runs one prefill chunk of every prefilling slot (round robin from the next one, up to
//!    [`PREFILL_BUDGET`] tokens in all): each slot's chunk as long as its prompt has left, up
//!    to the chunk size, all packed into one varlen forward ([`TokenLm::prefill_packed`],
//!    [`NcmLm::append_packed`], [`HybridSession::prefill_packed`]: one row, each slot's segment
//!    at its own position, nothing padded), so that long prompts interleave with the others'
//!    decoding;
//! 4. runs one decode step over every decoding slot: one token per slot for the token baseline,
//!    one concept for the NCM. The batched step ([`TokenLm::step_slots`],
//!    [`NcmLm::append_slots`] / [`NcmLm::decode_slots`]) runs the norms, input projections and
//!    MLPs over all rows at once and each slot's attention against its own caches.
//!
//! Tokens are chosen per slot with each request's own settings. On CUDA with graphs on, the
//! token baseline's unconstrained rows replay one captured graph per set of decoding slots
//! ([`cursus_model::legacy::tok::GraphedTokSlots`]: batched step and the device sampler with one settings
//! set and counter per row), the rest step eagerly with host samplers; the NCM steps eagerly,
//! greedy unconstrained tokens picked on the device (TODO: NCM graphs per slot set); with
//! `--speculate` and a draft head, all-greedy slot sets write their concepts by batched
//! self-speculation instead ([`cursus_model::speculate_slots`]). With one
//! slot the engine runs [`crate::engine`]'s sequential loop.
//!
//! The NCM hybrid batches at block granularity: each decoding slot has an open block
//! ([`cursus_model::legacy::hybrid::BlockRun`]); per iteration one batched block pass per pass mode runs
//! over the slots due one (first pass, re-decode or recheck: rows = slots × block, per-slot
//! memory rings and known prefixes, acceptance per row on the device), then one batched fill
//! pass over the slots on their autoregressive fill, both replayed from graphs per slot set on
//! CUDA ([`cursus_model::legacy::hybrid::PassGraphs`]); prefill chunks batch through one encoder pass
//! ([`cursus_model::legacy::hybrid::HybridSession::prefill_packed`]), and identical prompts fork.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Instant;

use burn::tensor::{Device, Int, Tensor, TensorData};
use cursus_model::legacy::hybrid::{
    BlockPhase, BlockRun, DecodeOptions, DrawSettings, FastSession, HybridLm, HybridSession,
    HybridSnapshot, PassGraphs, PassMode, ar_pass_slots, block_pass_slots,
};
use cursus_model::{LayerCache, NcmCache, NcmLm, TokenLm};

use crate::constrain::Constraint;
use crate::engine::{
    Core, DecodePath, EngineError, Event, Finish, GenStats, HybridAcceptance, Job, Kept,
    MAX_EMPTY_CONCEPTS, NAN_CHECK_TOKENS, State, Stopped, read_ids, read_logits,
};
use crate::sampling::{Sampler, argmax};
use crate::vocab::Specials;

/// What `/props` reports about the slots and the queue ([`crate::engine::Backend::slots`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotsReport {
    pub slots: Vec<SlotView>,
    /// Requests waiting for a slot (or for the prefill they will be forked from).
    pub queued: usize,
    /// Requests finished since launch.
    pub served: u64,
    /// Batched decode steps run, and the rows they decoded (their mean is the mean batch).
    pub decode_steps: u64,
    pub decode_rows: u64,
    /// Requests started by forking another slot's prefill.
    pub forks: u64,
}

/// One slot in [`SlotsReport`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotView {
    pub id: usize,
    /// `idle`, `prefill` or `decode`.
    pub state: &'static str,
    /// Tokens the slot's caches hold.
    pub tokens: usize,
    pub prompt_tokens: usize,
    pub generated: usize,
}

/// One slot's caches.
enum Caches {
    Tok(Vec<LayerCache>),
    Ncm(NcmCache),
    Hybrid(Box<FastSession>),
}

/// A kept prefix of one slot (see [`crate::engine`]): its snapshot restores only that slot.
enum SlotKept {
    Tok(Kept<Vec<cursus_model::cache::LayerSnapshot>, Tensor<3>>),
    Ncm(Kept<cursus_model::legacy::ncm::NcmSnapshot, Tensor<3>>),
    /// The hybrid's points need no output: decoding starts from the session.
    Hybrid(Box<HybridSnapshot>),
}

impl SlotKept {
    fn tokens(&self) -> &[i32] {
        match self {
            Self::Tok(k) => &k.tokens,
            Self::Ncm(k) => &k.tokens,
            Self::Hybrid(k) => k.tokens(),
        }
    }

    fn has_out(&self) -> bool {
        match self {
            Self::Tok(k) => k.out.is_some(),
            Self::Ncm(k) => k.out.is_some(),
            Self::Hybrid(_) => true,
        }
    }
}

/// A hybrid request's block state: its options, the open block's decode, what its blocks did.
struct HybridRequest {
    opts: DecodeOptions,
    run: Option<BlockRun>,
    acceptance: HybridAcceptance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
}

/// A request on a slot.
struct Active {
    events: mpsc::SyncSender<Event>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    sampler: Sampler,
    constraint: Option<Box<dyn Constraint>>,
    max_tokens: usize,
    emitted: usize,
    prompt_tokens: usize,
    /// What the caches must hold before decoding: the prompt (for the NCM its whole concepts,
    /// after any left padding), of which `prefilled` are in.
    stream: Vec<i32>,
    prefilled: usize,
    /// The NCM's trailing partial concept, forced as the start of the first decoded one, and
    /// the left padding of a prompt shorter than one concept.
    pending: Vec<i32>,
    pad: usize,
    phase: Phase,
    /// The next token's logits (token baseline) or the next concept's condition (NCM), each
    /// `[1, 1, ..]`, once the prompt is in.
    out: Option<Tensor<3>>,
    /// The tokens in the caches: the stream, then every token fed back.
    history: Vec<i32>,
    /// The prompt's kept state, waiting to replace the slot's list when the request ends.
    prompt_kept: Option<SlotKept>,
    stable_boundary: usize,
    stable_kept: Option<SlotKept>,
    cached: usize,
    queued_s: f64,
    started: Instant,
    prompt_s: f64,
    decode_started: Option<Instant>,
    /// Decode steps taken and the batch rows they had in total.
    steps: usize,
    rows: usize,
    empty_concepts: usize,
    forked: bool,
    /// The next token, already drawn on the device by a batched graph replay.
    next: Option<u32>,
    /// NCM: the concept just written, appended at the start of the next step (with the next
    /// concept's decoder pass in one graph replay when the slot set has one).
    unappended: Option<Vec<i32>>,
    /// The device sampler's settings (greedy: top-k 1), counter advanced per draw.
    #[cfg(feature = "cuda")]
    device: cursus_model::sample::SampleSettings,
    /// The hybrid's block decode (None for the other models).
    hybrid: Option<HybridRequest>,
}

struct Slot {
    caches: Caches,
    kept: Vec<SlotKept>,
    last_used: u64,
    active: Option<Active>,
}

/// Most prompt tokens one prefill step packs over all prefilling slots: it bounds how long a
/// prefill step holds up the decoding slots.
const PREFILL_BUDGET: usize = 8192;

/// A queued request.
struct Waiting {
    job: Job,
    queued: Instant,
}

/// The model, its slots and the queue; owns the worker thread's state.
pub(crate) struct Batcher {
    core: Core,
    model: Model,
    slots: Vec<Slot>,
    queue: VecDeque<Waiting>,
    report: Arc<Mutex<SlotsReport>>,
    clock: u64,
    /// The next prefilling slot to serve (round robin).
    next_prefill: usize,
    /// The token baseline's batched step graphs, per slot set.
    #[cfg(feature = "cuda")]
    tok_graphs: cursus_model::legacy::tok::GraphedTokSlots,
    /// The NCM's batched concept-step graphs, per slot set.
    #[cfg(feature = "cuda")]
    ncm_graphs: cursus_model::legacy::ncm::GraphedNcmSlots,
    /// The hybrid's batched block and fill passes' graphs, per slot set and mode.
    hybrid_graphs: PassGraphs,
    /// A token of this iteration was picked from NaN logits. The batch shares the note, so
    /// every request on a slot fails.
    nan: bool,
    /// Iterations run, for the check of long replies.
    iterations: usize,
}

#[allow(clippy::large_enum_variant)]
enum Model {
    Tok(TokenLm),
    Ncm(NcmLm),
    Hybrid(HybridLm),
}

impl Slot {
    fn restore_prompt(
        &mut self,
        model: &Model,
        stream: &[i32],
        reuse: bool,
    ) -> (usize, Option<Tensor<3>>) {
        let hit = if reuse { kept_match(&self.kept, stream) } else { None };
        match hit {
            Some((k, _)) => {
                let out = match (&self.kept[k], &mut self.caches) {
                    (SlotKept::Tok(kept), Caches::Tok(c)) => {
                        c.iter_mut().zip(&kept.snapshot).for_each(|(c, s)| c.restore(s));
                        kept.out.clone()
                    }
                    (SlotKept::Ncm(kept), Caches::Ncm(c)) => {
                        c.restore(&kept.snapshot);
                        kept.out.clone()
                    }
                    (SlotKept::Hybrid(kept), Caches::Hybrid(c)) => {
                        c.restore(kept);
                        None
                    }
                    _ => unreachable!("a slot keeps states of its own caches"),
                };
                let n = self.kept[k].tokens().len();
                (n, if n == stream.len() { out } else { None })
            }
            None => {
                match (&mut self.caches, model) {
                    (Caches::Tok(c), _) => c.iter_mut().for_each(LayerCache::reset),
                    (Caches::Ncm(c), _) => c.reset(),
                    (Caches::Hybrid(c), Model::Hybrid(m)) => c.reset(m),
                    _ => unreachable!("slots hold caches of the model"),
                }
                (0, None)
            }
        }
    }
}

impl Batcher {
    /// `count` slots over `core`'s model: the core's own caches become slot 0, the rest are
    /// allocated for the same context.
    pub(crate) fn new(mut core: Core, count: usize, report: Arc<Mutex<SlotsReport>>) -> Self {
        // The hybrid: one fast decode session per slot (the core's is the first).
        if let Some((model, first)) = core.take_hybrid() {
            let device = core.device.clone();
            let capacity = core.capacity;
            // One pool of device buffers (rows per slot) and pooled backbone caches.
            let sessions = if count <= 1 {
                vec![first]
            } else {
                drop(first);
                FastSession::pooled(&model, count, capacity, &device)
            };
            let slots = sessions
                .into_iter()
                .map(|session| Slot {
                    caches: Caches::Hybrid(Box::new(session)),
                    kept: Vec::new(),
                    last_used: 0,
                    active: None,
                })
                .collect();
            return Self {
                core,
                model: Model::Hybrid(model),
                slots,
                queue: VecDeque::new(),
                report,
                clock: 0,
                next_prefill: 0,
                #[cfg(feature = "cuda")]
                tok_graphs: Default::default(),
                #[cfg(feature = "cuda")]
                ncm_graphs: Default::default(),
                hybrid_graphs: PassGraphs::default(),
                nan: false,
                iterations: 0,
            };
        }
        let state = std::mem::replace(
            &mut *core.state.lock().unwrap_or_else(|p| p.into_inner()),
            State::Empty,
        );
        let device = core.device.clone();
        let capacity = core.capacity;
        let (model, first) = match state {
            State::Tok { model, caches, .. } => (Model::Tok(model), Caches::Tok(caches)),
            State::Ncm { model, cache, .. } => (Model::Ncm(model), Caches::Ncm(cache)),
            State::Looped(_) => unreachable!("a looped model has one slot"),
            State::Empty => unreachable!("a built core has a model"),
        };
        let hybrid_graphs = PassGraphs::default();
        // With several slots, all of them get caches allocated together (on CUDA the retrieval
        // layers' rows of shared buffers, so a batched step decodes them in one set of
        // launches); one slot keeps the core's.
        let slot = |caches| Slot { caches, kept: Vec::new(), last_used: 0, active: None };
        let slots: Vec<Slot> = if count <= 1 {
            vec![slot(first)]
        } else {
            drop(first);
            match &model {
                Model::Tok(m) => m
                    .make_slot_caches(count, capacity, &device)
                    .into_iter()
                    .map(|c| slot(Caches::Tok(c)))
                    .collect(),
                Model::Ncm(m) => m
                    .make_slot_caches(count, capacity, &device)
                    .into_iter()
                    .map(|c| slot(Caches::Ncm(c)))
                    .collect(),
                Model::Hybrid(_) => unreachable!("the hybrid's slots are built above"),
            }
        };
        Self {
            core,
            model,
            slots,
            queue: VecDeque::new(),
            report,
            clock: 0,
            next_prefill: 0,
            #[cfg(feature = "cuda")]
            tok_graphs: Default::default(),
            #[cfg(feature = "cuda")]
            ncm_graphs: Default::default(),
            hybrid_graphs,
            nan: false,
            iterations: 0,
        }
    }

    /// Serves `jobs` until the engine is dropped, a panic or a lost device (recorded in `dead`;
    /// every request in flight or queued then fails).
    pub(crate) fn serve(mut self, jobs: mpsc::Receiver<Job>, dead: Arc<OnceLock<Stopped>>) {
        loop {
            let idle = self.queue.is_empty() && self.slots.iter().all(|s| s.active.is_none());
            if idle {
                match jobs.recv() {
                    Ok(job) => self.queue.push_back(Waiting { job, queued: Instant::now() }),
                    Err(_) => return,
                }
            }
            while let Ok(job) = jobs.try_recv() {
                self.queue.push_back(Waiting { job, queued: Instant::now() });
            }
            let step = catch_unwind(AssertUnwindSafe(|| self.iterate()));
            let stopped = match step {
                Ok(Ok(())) => continue,
                Ok(Err(EngineError::DeviceLost(lost))) => Stopped::Lost(lost),
                Ok(Err(error)) => Stopped::Panicked(error.to_string()),
                Err(panic) => Stopped::from_panic(panic.as_ref()),
            };
            dead.set(stopped.clone()).ok();
            let mut listeners: Vec<_> =
                self.queue.drain(..).map(|waiting| waiting.job.events).collect();
            if stopped.lost().is_some() {
                // Dropping a request or the model would free buffers on the lost device.
                listeners.extend(
                    self.slots.iter().filter_map(|s| Some(s.active.as_ref()?.events.clone())),
                );
                std::mem::forget(self);
            } else {
                listeners
                    .extend(self.slots.iter_mut().filter_map(|s| Some(s.active.take()?.events)));
            }
            for events in listeners {
                events.send(Event::Done(Err(stopped.error()))).ok();
            }
            return;
        }
    }

    /// One scheduling iteration (module docs).
    fn iterate(&mut self) -> Result<(), EngineError> {
        self.drop_cancelled();
        let free_slot = self.slots.iter().any(|s| s.active.is_none());
        if !self.queue.is_empty() && free_slot && self.room_in_pool()? {
            self.start_queued()?;
        }
        self.prefill_step()?;
        self.decode_step();
        self.fail_after_nan();
        self.publish(0);
        Ok(())
    }

    /// Whether the memory pool is under its cap; if not, the queued requests fail.
    fn room_in_pool(&mut self) -> Result<bool, EngineError> {
        // The states of running requests too: the requests go on without them.
        let slots = &mut self.slots;
        let drop_kept = || {
            for slot in slots {
                slot.kept.clear();
                if let Some(active) = &mut slot.active {
                    active.prompt_kept = None;
                    active.stable_kept = None;
                }
            }
        };
        match self.core.check_pool(drop_kept) {
            Ok(()) => Ok(true),
            Err(EngineError::PoolFull { held, cap }) => {
                for waiting in self.queue.drain(..) {
                    let error = EngineError::PoolFull { held, cap };
                    waiting.job.events.send(Event::Done(Err(error))).ok();
                }
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }

    /// Fails every request on a slot when a token was picked from NaN logits, and drops the kept
    /// states, which may hold NaN too.
    fn fail_after_nan(&mut self) {
        if self.iterations.is_multiple_of(NAN_CHECK_TOKENS) {
            self.nan |= self.core.picked_from_nan();
        }
        self.iterations += 1;
        if !std::mem::take(&mut self.nan) {
            return;
        }
        for slot in &mut self.slots {
            slot.kept.clear();
            if let Some(active) = slot.active.take() {
                active.events.send(Event::Done(Err(EngineError::NotFinite))).ok();
            }
        }
    }

    fn ids(&self) -> Specials {
        self.core.vocab.ids
    }

    fn device(&self) -> &Device {
        &self.core.device
    }

    fn int_tensor(&self, ids: &[i32], rows: usize) -> Tensor<2, Int> {
        let cols = ids.len() / rows.max(1);
        Tensor::from_data(TensorData::new(ids.to_vec(), [rows, cols]), self.device())
    }

    // ------------------------------------------------------------------ queue and slots

    /// Requests whose listener left: queued ones are answered at once, active ones end.
    fn drop_cancelled(&mut self) {
        let mut kept = VecDeque::new();
        let mut aborted = Vec::new();
        for waiting in self.queue.drain(..) {
            if waiting.job.cancel.load(Ordering::Relaxed) {
                aborted.push((waiting.job.events, waiting.job.request.prompt.len()));
            } else {
                kept.push_back(waiting);
            }
        }
        self.queue = kept;
        if !aborted.is_empty() {
            // Queued cancellations leave the queue without consuming a slot or counting as served.
            self.publish(0);
            for (events, prompt_tokens) in aborted {
                let stats = crate::engine::aborted(prompt_tokens);
                events.send(Event::Done(Ok(stats))).ok();
            }
        }
        for i in 0..self.slots.len() {
            let cancelled =
                self.slots[i].active.as_ref().is_some_and(|a| a.cancel.load(Ordering::Relaxed));
            if cancelled {
                self.finish(i, Finish::Stop);
            }
        }
    }

    /// The stream a prompt needs in the caches, its pending tokens and its padding.
    fn stream_of(&self, prompt: &[u32]) -> (Vec<i32>, Vec<i32>, usize) {
        let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        match &self.model {
            Model::Tok(_) | Model::Hybrid(_) => (ids, Vec::new(), 0),
            Model::Ncm(m) => {
                let k = m.concept_size();
                let pad = k.saturating_sub(ids.len());
                let mut stream = vec![self.ids().pad as i32; pad];
                stream.extend(ids);
                let whole = stream.len() - stream.len() % k;
                let pending = stream.split_off(whole);
                (stream, pending, pad)
            }
        }
    }

    /// Starts queued requests on free slots, in order; a request whose prompt a slot is
    /// prefilling waits to be forked from it.
    fn start_queued(&mut self) -> Result<(), EngineError> {
        let interactive_waiting = self.queue.iter().any(|w| !w.job.request.background);
        let mut waiting = VecDeque::new();
        while let Some(w) = self.queue.pop_front() {
            if interactive_waiting && w.job.request.background {
                waiting.push_back(w);
                continue;
            }
            let (stream, pending, _) = self.stream_of(&w.job.request.prompt);
            let leader = self.slots.iter().any(|s| {
                s.active.as_ref().is_some_and(|a| {
                    a.phase == Phase::Prefill && a.stream == stream && a.pending == pending
                })
            });
            if leader {
                waiting.push_back(w);
                continue;
            }
            match self.pick_slot(&stream) {
                Some(i) => self.start(i, w)?,
                None => waiting.push_back(w),
            }
        }
        self.queue = waiting;
        Ok(())
    }

    /// The free slot for `stream`: the one whose kept prefix covers the most of it, else the
    /// least recently used.
    fn pick_slot(&self, stream: &[i32]) -> Option<usize> {
        let reuse = self.core.prefix_reuse;
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.active.is_none())
            .map(|(i, s)| {
                let hit =
                    if reuse { kept_match(&s.kept, stream).map_or(0, |(_, n)| n + 1) } else { 0 };
                (i, hit, s.last_used)
            })
            .max_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(&a.2)))
            .map(|(i, _, _)| i)
    }

    /// Puts request `w` on slot `i`: restores its best kept prefix (or resets the caches) and
    /// leaves the rest of the prompt to prefill.
    fn start(&mut self, i: usize, w: Waiting) -> Result<(), EngineError> {
        let Waiting { job, queued } = w;
        let Job { request, events, cancel } = job;
        let (stream, pending, pad) = self.stream_of(&request.prompt);
        let reuse = self.core.prefix_reuse;
        let slot = &mut self.slots[i];
        let (prefilled, out) = slot.restore_prompt(&self.model, &stream, reuse);
        // The hybrid decodes from its session: a whole hit needs no stored output.
        let is_hybrid = matches!(self.model, Model::Hybrid(_));
        let whole = prefilled >= stream.len();
        let phase =
            if out.is_some() || (is_hybrid && whole) { Phase::Decode } else { Phase::Prefill };
        let hybrid = is_hybrid.then(|| HybridRequest {
            opts: crate::engine::hybrid_options(
                request.sampling,
                request.constraint.as_deref(),
                self.core.vocab.ids,
            ),
            run: None,
            acceptance: HybridAcceptance::default(),
        });
        if let (Some(h), Caches::Hybrid(c)) = (&hybrid, &mut slot.caches) {
            c.begin_request(h.opts.seed);
        }
        #[cfg(feature = "cuda")]
        let device = if request.sampling.is_greedy() {
            cursus_model::sample::SampleSettings::GREEDY
        } else {
            crate::engine::device_sampling(request.sampling)
        };
        let cached = prefilled.saturating_sub(pad);
        let history = stream.clone();
        let stable_boundary = match &self.model {
            Model::Ncm(m) if reuse => {
                crate::chat::stable_boundary(request.stable_prefix, stream.len(), m.concept_size())
            }
            _ => 0,
        };
        let stable_kept = (stable_boundary > 0)
            .then(|| slot.kept.iter().position(|k| k.tokens() == &stream[..stable_boundary]))
            .flatten()
            .map(|index| slot.kept.swap_remove(index));
        slot.active = Some(Active {
            events,
            cancel,
            sampler: Sampler::new(request.sampling),
            constraint: request.constraint,
            max_tokens: request.max_tokens.max(1),
            emitted: 0,
            prompt_tokens: request.prompt.len(),
            stream,
            prefilled,
            pending,
            pad,
            phase,
            out,
            history,
            prompt_kept: None,
            stable_boundary,
            stable_kept,
            cached,
            queued_s: queued.elapsed().as_secs_f64(),
            started: Instant::now(),
            prompt_s: 0.0,
            decode_started: None,
            steps: 0,
            rows: 0,
            empty_concepts: 0,
            forked: false,
            next: None,
            unappended: None,
            #[cfg(feature = "cuda")]
            device,
            hybrid,
        });
        if phase == Phase::Decode {
            self.prompt_done(i)?;
        }
        Ok(())
    }

    /// Ends the request on slot `i`: its stats go back, and the slot keeps the prompt's state
    /// and the state at the end of the reply for the next requests.
    fn finish(&mut self, i: usize, finish: Finish) {
        self.clock += 1;
        let reuse = self.core.prefix_reuse;
        let slot = &mut self.slots[i];
        slot.last_used = self.clock;
        let Some(a) = slot.active.take() else { return };
        self.nan |= self.core.picked_from_nan();
        if self.nan {
            // The rest of the batch fails at the end of the iteration (`fail_after_nan`).
            slot.kept.clear();
            a.events.send(Event::Done(Err(EngineError::NotFinite))).ok();
            return;
        }
        let mut next = Vec::new();
        if let (Some(_), Caches::Hybrid(c)) = (&a.prompt_kept, &slot.caches) {
            // The hybrid keeps the point after the prompt and the end of the reply (an open
            // block's tokens included).
            if reuse && c.tokens().len() > a.stream.len() {
                next.push(SlotKept::Hybrid(Box::new(c.snapshot())));
            }
        }
        let hybrid_path = a.hybrid.as_ref().map(|h| DecodePath::Hybrid(h.acceptance));
        if let Some(prompt) = a.prompt_kept {
            if reuse && hybrid_path.is_none() && a.history.len() > a.stream.len() {
                let tokens = a.history.clone();
                // A copy: the condition may be a view of a step graph's output buffer.
                let out = a.out.clone().map(|o| o.mul_scalar(1.0));
                next.push(match &slot.caches {
                    Caches::Tok(c) => SlotKept::Tok(Kept {
                        tokens,
                        snapshot: c.iter().map(LayerCache::snapshot).collect(),
                        out,
                    }),
                    Caches::Ncm(c) => SlotKept::Ncm(Kept { tokens, snapshot: c.snapshot(), out }),
                    Caches::Hybrid(_) => unreachable!("the hybrid keeps its reply above"),
                });
            }
            next.insert(0, prompt);
            if let Some(stable) = a.stable_kept {
                next.push(stable);
            }
        }
        // A request that ended during its prefill leaves part of a prompt: keep nothing.
        slot.kept = next;
        let decode_s = a.decode_started.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let stats = GenStats {
            prompt_tokens: a.prompt_tokens,
            completion_tokens: a.emitted,
            finish,
            prompt_s: a.prompt_s,
            decode_s,
            decode_tokens: a.emitted,
            cached_tokens: a.cached,
            capture_s: 0.0,
            path: hybrid_path.unwrap_or(DecodePath::Batched),
            queue_s: a.queued_s,
            mean_batch: if a.steps == 0 { 0.0 } else { a.rows as f64 / a.steps as f64 },
            forked: a.forked,
        };
        // A caller can read the slot report as soon as it receives Done.
        self.publish(1);
        a.events.send(Event::Done(Ok(stats))).ok();
    }

    /// Copies the slots' state into the shared report.
    fn publish(&self, finished: u64) {
        let views = self
            .slots
            .iter()
            .enumerate()
            .map(|(id, s)| {
                let tokens = match &s.caches {
                    Caches::Tok(c) => c.first().map_or(0, LayerCache::len),
                    Caches::Ncm(c) => c.tokens,
                    Caches::Hybrid(c) => c.tokens().len(),
                };
                match &s.active {
                    None => SlotView { id, state: "idle", tokens, ..SlotView::default() },
                    Some(a) => SlotView {
                        id,
                        state: if a.phase == Phase::Prefill { "prefill" } else { "decode" },
                        tokens,
                        prompt_tokens: a.prompt_tokens,
                        generated: a.emitted,
                    },
                }
            })
            .collect();
        let mut report = self.report.lock().unwrap_or_else(|p| p.into_inner());
        report.served += finished;
        report.slots = views;
        report.queued = self.queue.len();
    }
}

/// The longest kept prefix `stream` extends (with its output when `stream` is exactly it):
/// (index, its length).
fn kept_match(kept: &[SlotKept], stream: &[i32]) -> Option<(usize, usize)> {
    kept.iter()
        .enumerate()
        .filter(|(_, k)| stream.starts_with(k.tokens()))
        .filter(|(_, k)| stream.len() > k.tokens().len() || k.has_out())
        .max_by_key(|(_, k)| k.tokens().len())
        .map(|(i, k)| (i, k.tokens().len()))
}

mod decode;
mod prefill;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{DeviceChoice, DeviceGuard, EngineOptions, GenRequest, make_device};
    use crate::sampling::SamplingParams;
    use crate::testing::{BYTE_TOKENIZER_SIZE, byte_tokenizer};
    use crate::vocab::Vocab;
    use burn::tensor::FloatDType;
    use cursus_model::{Config, TokConfig, tiny_tok};

    fn waiting(prompt: Vec<u32>, background: bool) -> (Waiting, mpsc::Receiver<Event>) {
        let (events, receiver) = mpsc::sync_channel(8);
        let request = GenRequest {
            prompt,
            stable_prefix: 0,
            background,
            max_tokens: 1,
            sampling: SamplingParams::GREEDY,
            constraint: None,
            cancel: Default::default(),
        };
        let cancel = Arc::clone(&request.cancel);
        (Waiting { job: Job { request, events, cancel }, queued: Instant::now() }, receiver)
    }

    fn two_slot_batch(vocab: Arc<Vocab>) -> Batcher {
        guarded_two_slot_batch(vocab, DeviceGuard::default())
    }

    fn guarded_two_slot_batch(vocab: Arc<Vocab>, guard: DeviceGuard) -> Batcher {
        let options = EngineOptions {
            config: Config::Tok(TokConfig { vocab_size: BYTE_TOKENIZER_SIZE, ..tiny_tok(8) }),
            ctx: 64,
            device: make_device(DeviceChoice::Cpu, FloatDType::F32).unwrap(),
            device_name: "cpu".into(),
            dtype: FloatDType::F32,
            weights: None,
            seed: 3,
            prefill_chunk: 16,
            speculate: false,
            prefix_reuse: true,
            warmup: false,
            slots: 2,
            quant: None,
        };
        let core = Core::build(options, vocab, guard).unwrap();
        Batcher::new(core, 2, Arc::new(Mutex::new(SlotsReport::default())))
    }

    /// A device whose pool holds what it is told.
    #[derive(Default)]
    struct Pool(std::sync::atomic::AtomicU64);

    impl cursus_guard::probe::DeviceProbe for Pool {
        fn sync(&self, _: &Device) -> Result<(), cursus_guard::loss::DeviceLost> {
            Ok(())
        }

        fn reserved(&self, _: &Device) -> Option<u64> {
            Some(self.0.load(Ordering::SeqCst))
        }

        fn release_unused(&self, _: &Device) {}
    }

    #[test]
    fn the_pool_is_checked_only_when_a_slot_is_free() {
        let vocab = Arc::new(Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap());
        let pool = Arc::new(Pool::default());
        let guard = DeviceGuard { probe: pool.clone(), cap: Some(100) };
        let mut batch = guarded_two_slot_batch(Arc::clone(&vocab), guard);
        let requests = ["left", "right", "next"].map(|p| waiting(vocab.encode(p).unwrap(), false));
        let [(left, _left), (right, _right), (next, next_events)] = requests;
        batch.start(0, left).unwrap();
        batch.start(1, right).unwrap();
        batch.queue.push_back(next);
        pool.0.store(101, Ordering::SeqCst);
        batch.iterate().unwrap();
        assert_eq!(batch.queue.len(), 1, "both slots are taken: the request waits");
        while batch.slots.iter().all(|s| s.active.is_some()) {
            batch.iterate().unwrap();
        }
        batch.iterate().unwrap();
        let Ok(Event::Done(Err(error))) = next_events.try_recv() else { panic!("refused") };
        assert!(matches!(error, EngineError::PoolFull { .. }), "{error}");
    }

    #[test]
    fn queued_cancellations_publish_the_retained_queue_before_notifying_callers() {
        let vocab = Arc::new(Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap());
        let mut batch = two_slot_batch(Arc::clone(&vocab));
        let (left, _left_events) = waiting(vocab.encode("left").unwrap(), false);
        let (right, _right_events) = waiting(vocab.encode("right").unwrap(), false);
        batch.start(0, left).unwrap();
        batch.start(1, right).unwrap();

        let (mut first, _) = waiting(vocab.encode("a").unwrap(), false);
        let (kept, kept_events) = waiting(vocab.encode("keep").unwrap(), false);
        let (mut last, _) = waiting(vocab.encode("bc").unwrap(), false);
        first.job.cancel.store(true, Ordering::Relaxed);
        last.job.cancel.store(true, Ordering::Relaxed);
        // The second send cannot complete until the observer has checked the first notification.
        let (events, receiver) = mpsc::sync_channel(0);
        first.job.events = events.clone();
        last.job.events = events;
        batch.queue.extend([first, kept, last]);
        batch.publish(0);

        let report = Arc::clone(&batch.report);
        let observer = std::thread::spawn(move || {
            let timeout = std::time::Duration::from_secs(5);
            for expected in [1, 2] {
                let Ok(Event::Done(Ok(stats))) = receiver.recv_timeout(timeout) else {
                    panic!("expected queued cancellation");
                };
                assert_eq!(stats.prompt_tokens, expected);
                assert_eq!(stats.completion_tokens, 0);
                assert_eq!(stats.finish, Finish::Stop);
                let snapshot = report.try_lock().unwrap();
                assert_eq!(snapshot.queued, 1);
                assert_eq!(snapshot.served, 0);
                assert_eq!(snapshot.slots.len(), 2);
                assert!(snapshot.slots.iter().all(|slot| slot.state == "prefill"));
            }
        });
        batch.drop_cancelled();
        observer.join().unwrap();
        assert_eq!(batch.queue.len(), 1);
        assert!(matches!(kept_events.try_recv(), Err(mpsc::TryRecvError::Empty)));
    }

    #[test]
    fn a_background_fork_cannot_take_the_slot_of_waiting_interactive_work() {
        let vocab = Arc::new(Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap());
        let leader = vocab.encode("same").unwrap();
        let foreground = vocab.encode("next").unwrap();
        let mut batch = two_slot_batch(vocab);
        let (lead, lead_events) = waiting(leader.clone(), false);
        let (background, _background_events) = waiting(leader, true);
        let (interactive, _interactive_events) = waiting(foreground.clone(), false);
        batch.start(0, lead).unwrap();
        batch.queue.extend([background, interactive]);

        batch.prefill_step().unwrap();
        assert_eq!(batch.slots[0].active.as_ref().unwrap().phase, Phase::Decode);
        assert!(batch.slots[1].active.is_none(), "background request must not fork");

        batch.start_queued().unwrap();
        let active = batch.slots[1].active.as_ref().expect("interactive job starts");
        assert_eq!(active.stream, foreground.into_iter().map(|id| id as i32).collect::<Vec<_>>());
        assert_eq!(batch.queue.len(), 1);
        assert!(batch.queue[0].job.request.background);

        // The leader can finish while the interactive slot and background queue remain busy.
        batch.finish(0, Finish::Stop);
        assert!(matches!(lead_events.try_recv(), Ok(Event::Done(Ok(_)))));
        let report = batch.report.lock().unwrap();
        assert_eq!(report.served, 1);
        assert_eq!(report.slots[0].state, "idle");
        assert_eq!(report.slots[1].state, "prefill");
        assert_eq!(report.queued, 1);
    }
}
