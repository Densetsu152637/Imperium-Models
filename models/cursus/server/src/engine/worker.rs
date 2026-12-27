use super::*;

/// Rejects a prompt of `tokens` that a model of `info` cannot serve.
fn check_prompt(info: &ModelInfo, tokens: usize) -> Result<(), EngineError> {
    if tokens == 0 {
        return Err(EngineError::EmptyPrompt);
    }
    if tokens.next_multiple_of(info.unit) > info.ctx {
        return Err(EngineError::ContextExceeded { prompt: tokens, ctx: info.ctx });
    }
    Ok(())
}

/// The model, its caches and the generation loop, served from one long-lived worker thread.
///
/// cubecl gives every OS thread its own stream, and a captured CUDA graph replays in order only
/// with work on its capture stream. The engine keeps its decode graphs across requests, so every
/// request's GPU work (building the model, staging inputs, replays, reading tokens back) must run
/// on the same thread: [`Engine::new`] starts that thread and builds the model there, and
/// [`Backend::generate`] hands it each request and relays its tokens, from whichever thread the
/// caller runs on.
pub struct Engine {
    info: ModelInfo,
    vocab: Arc<Vocab>,
    jobs: Mutex<mpsc::Sender<Job>>,
    /// Set when a request panicked on the worker thread or the device was lost; the thread then
    /// stops.
    dead: Arc<OnceLock<Stopped>>,
    /// The batcher's slots and queue (more than one slot), for `/props`.
    report: Option<Arc<Mutex<crate::batch::SlotsReport>>>,
    /// Events a request may have in flight: [`EVENTS_IN_FLIGHT`] with one slot; with more, the
    /// whole reply, so that a slow listener never stalls the batch.
    in_flight: usize,
    /// Debug builds only: the next request panics on the worker after this delay (ms; 0 off).
    #[cfg(debug_assertions)]
    panic_after: Arc<std::sync::atomic::AtomicU64>,
}

/// Events in flight between the worker and a request's caller: about two NCM concepts'
/// tokens, so the worker cannot run far ahead of a slow listener.
const EVENTS_IN_FLIGHT: usize = 8;

/// A request for the worker thread, the channel its events go back on, and the flag the caller
/// sets when its listener left.
pub(crate) struct Job {
    pub(crate) request: GenRequest,
    pub(crate) events: mpsc::SyncSender<Event>,
    pub(crate) cancel: Arc<AtomicBool>,
}

pub(crate) enum Event {
    Token(u32),
    Done(Result<GenStats, EngineError>),
}

impl Engine {
    /// Builds the model (loading `options.weights` or initialising random weights) and
    /// allocates the caches for `options.ctx` tokens, on a new worker thread that then serves
    /// every request.
    pub fn new(options: EngineOptions, vocab: Arc<Vocab>) -> Result<Self, EngineError> {
        Self::guarded(options, vocab, DeviceGuard::default())
    }

    /// [`Self::new`] with the device checks of `guard`.
    pub fn guarded(
        options: EngineOptions,
        vocab: Arc<Vocab>,
        guard: DeviceGuard,
    ) -> Result<Self, EngineError> {
        let slots = options.slots.max(1);
        Self::spawn(slots, vocab, move |vocab| Core::build(options, vocab, guard))
    }

    /// Starts the worker thread and builds the model there with `build`.
    pub(super) fn spawn(
        slots: usize,
        vocab: Arc<Vocab>,
        build: impl FnOnce(Arc<Vocab>) -> Result<Core, EngineError> + Send + 'static,
    ) -> Result<Self, EngineError> {
        let report =
            (slots > 1).then(|| Arc::new(Mutex::new(crate::batch::SlotsReport::default())));
        let worker_report = report.clone();
        let (ready, built) = mpsc::channel();
        let (jobs, queue) = mpsc::channel::<Job>();
        let worker_vocab = vocab.clone();
        let dead = Arc::new(OnceLock::new());
        let worker_dead = dead.clone();
        #[cfg(debug_assertions)]
        let panic_after = Arc::new(std::sync::atomic::AtomicU64::new(0));
        #[cfg(debug_assertions)]
        let worker_panic_after = panic_after.clone();
        std::thread::Builder::new()
            .name("cursus-engine".into())
            .spawn(move || {
                let built = catch_unwind(AssertUnwindSafe(|| build(worker_vocab)));
                let core = match built {
                    Ok(Ok(core)) => {
                        ready.send(Ok(core.info.clone())).ok();
                        core
                    }
                    Ok(Err(e)) => {
                        ready.send(Err(e)).ok();
                        return;
                    }
                    Err(panic) => {
                        let error = match Stopped::from_panic(panic.as_ref()) {
                            Stopped::Panicked(message) => {
                                EngineError::Device(format!("loading panicked: {message}"))
                            }
                            Stopped::Lost(lost) => lost.into(),
                        };
                        ready.send(Err(error)).ok();
                        return;
                    }
                };
                if let Some(report) = worker_report {
                    crate::batch::Batcher::new(core, slots, report).serve(queue, worker_dead);
                    return;
                }
                // Ends when the engine (its sender) is dropped, or after a panic.
                let mut waiting = std::collections::VecDeque::new();
                while let Some(Job { request, events, cancel }) = next_job(&queue, &mut waiting) {
                    let mut on_token = |token| {
                        !cancel.load(Ordering::Relaxed) && events.send(Event::Token(token)).is_ok()
                    };
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        #[cfg(debug_assertions)]
                        {
                            let ms = worker_panic_after.swap(0, Ordering::Relaxed);
                            if ms > 0 {
                                std::thread::sleep(std::time::Duration::from_millis(ms));
                                panic!("the test hook's panic");
                            }
                        }
                        core.generate(request, &cancel, &mut on_token)
                    }));
                    let stopped = match result {
                        Ok(Err(EngineError::DeviceLost(lost))) => Stopped::Lost(lost),
                        Ok(result) => {
                            events.send(Event::Done(result)).ok();
                            continue;
                        }
                        Err(panic) => Stopped::from_panic(panic.as_ref()),
                    };
                    worker_dead.set(stopped.clone()).ok();
                    if stopped.lost().is_some() {
                        // Dropping the model would free its buffers on the lost device.
                        std::mem::forget(core);
                    }
                    events.send(Event::Done(Err(stopped.error()))).ok();
                    return;
                }
            })
            .map_err(|e| EngineError::Device(format!("cannot start the engine thread: {e}")))?;
        let info = built
            .recv()
            .map_err(|_| EngineError::Device("the engine thread stopped while loading".into()))??;
        Ok(Self {
            info,
            vocab,
            jobs: Mutex::new(jobs),
            dead,
            report,
            in_flight: if slots > 1 { usize::MAX } else { EVENTS_IN_FLIGHT },
            #[cfg(debug_assertions)]
            panic_after,
        })
    }

    /// Test hook, debug builds only: the next request panics on the worker thread after
    /// `delay` (as a bug in generation would), so tests can check that the engine reports
    /// itself broken and fails the requests queued behind it.
    #[cfg(debug_assertions)]
    pub fn panic_next_request_after(&self, delay: std::time::Duration) {
        self.panic_after.store(delay.as_millis().max(1) as u64, Ordering::Relaxed);
    }
}

impl Backend for Engine {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    fn check_prompt(&self, tokens: usize) -> Result<(), EngineError> {
        check_prompt(&self.info, tokens)
    }

    fn broken(&self) -> Option<String> {
        self.dead.get().map(Stopped::message)
    }

    fn device_lost(&self) -> Option<DeviceLost> {
        self.dead.get().and_then(Stopped::lost).cloned()
    }

    fn slots(&self) -> Option<crate::batch::SlotsReport> {
        self.report.as_ref().map(|r| r.lock().unwrap_or_else(|p| p.into_inner()).clone())
    }

    fn generate(
        &self,
        request: GenRequest,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenStats, EngineError> {
        check_prompt(&self.info, request.prompt.len())?;
        if let Some(stopped) = self.dead.get() {
            return Err(stopped.later_error());
        }
        // With batching, room for the whole reply: the worker never waits on one listener.
        let room = self.in_flight.min(request.max_tokens.saturating_add(self.info.unit + 2));
        let (events, received) = mpsc::sync_channel(room);
        let cancel = request.cancel.clone();
        let job = Job { request, events, cancel: cancel.clone() };
        // A worker that stopped drops the queued jobs: say why.
        let gone = || match self.dead.get() {
            Some(stopped) => stopped.later_error(),
            None => EngineError::Device("the engine thread stopped".into()),
        };
        self.jobs.lock().unwrap_or_else(|p| p.into_inner()).send(job).map_err(|_| gone())?;
        let mut listening = true;
        loop {
            match received.recv().map_err(|_| gone())? {
                // Tokens the worker sent before it saw the cancel are dropped.
                Event::Token(token) if listening => {
                    if !on_token(token) {
                        listening = false;
                        cancel.store(true, Ordering::Relaxed);
                    }
                }
                Event::Token(_) => {}
                Event::Done(result) => return result,
            }
        }
    }
}

/// Tokens between two checks for NaN logits in a running reply.
pub(crate) const NAN_CHECK_TOKENS: usize = 64;

fn next_job(
    incoming: &mpsc::Receiver<Job>,
    waiting: &mut std::collections::VecDeque<Job>,
) -> Option<Job> {
    if waiting.is_empty() {
        waiting.push_back(incoming.recv().ok()?);
    }
    waiting.extend(incoming.try_iter());
    let next = waiting.iter().position(|job| !job.request.background).unwrap_or(0);
    waiting.remove(next)
}

impl Core {
    pub(super) fn generate(
        &self,
        request: GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenStats, EngineError> {
        check_prompt(&self.info, request.prompt.len())?;
        self.check_pool(|| self.forget_kept())?;
        self.picked_from_nan(); // a note left by an earlier, abandoned request
        // The check reads the device once: before the first token leaves, then now and then.
        let (mut sent, mut nan) = (0usize, false);
        let mut checked = |token| {
            nan = nan || (sent.is_multiple_of(NAN_CHECK_TOKENS) && self.picked_from_nan());
            sent += 1;
            !nan && on_token(token)
        };
        let result = self.run_request(request, cancel, &mut checked);
        if result.is_ok() && (nan || self.picked_from_nan()) {
            self.forget_kept();
            return Err(EngineError::NotFinite);
        }
        result
    }

    fn run_request(
        &self,
        request: GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenStats, EngineError> {
        let mut run = Run {
            stable_prefix: request.stable_prefix,
            sampler: Sampler::new(request.sampling),
            params: request.sampling,
            constraint: request.constraint,
            ids: self.vocab.ids,
            on_token,
            cancel,
            max_tokens: request.max_tokens.max(1),
            emitted: 0,
        };
        if let Some(hybrid) = &self.hybrid {
            let mut hybrid = hybrid.lock().unwrap_or_else(|p| p.into_inner());
            return self.generate_hybrid(&mut hybrid, &request.prompt, &mut run);
        }
        let mut state = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        match &mut *state {
            State::Tok { model, caches, kept, graphs } => {
                self.generate_tok(model, caches, kept, graphs, &request.prompt, &mut run)
            }
            State::Looped(looped) => self.generate_looped(looped, &request.prompt, &mut run),
            State::Ncm { model, cache, kept, graphs } => {
                self.generate_ncm(model, cache, kept, graphs, &request.prompt, &mut run)
            }
            State::Empty => unreachable!("the sequential loop keeps its model"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_interactive_work_runs_before_background_work() {
        let (sender, incoming) = mpsc::channel();
        for (id, background) in [(1, true), (2, false), (3, false), (4, true)] {
            let (events, _) = mpsc::sync_channel(1);
            let cancel = Arc::new(AtomicBool::new(false));
            let request = GenRequest {
                prompt: vec![id],
                stable_prefix: 0,
                background,
                max_tokens: 1,
                sampling: SamplingParams::GREEDY,
                constraint: None,
                cancel: Arc::clone(&cancel),
            };
            sender.send(Job { request, events, cancel }).unwrap();
        }
        drop(sender);
        let mut waiting = std::collections::VecDeque::new();
        for expected in [2, 3, 1, 4] {
            assert_eq!(next_job(&incoming, &mut waiting).unwrap().request.prompt, [expected]);
        }
        assert!(next_job(&incoming, &mut waiting).is_none());
    }
}
