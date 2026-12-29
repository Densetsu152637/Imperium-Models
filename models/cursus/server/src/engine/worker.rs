use super::*;

#[cfg(test)]
use super::lifecycle_control::active as lifecycle_fault;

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
    jobs: JobSender,
    admission: Arc<Mutex<()>>,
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
pub(super) const EVENTS_IN_FLIGHT: usize = 8;

/// A request for the worker thread, the channel its events go back on, and the flag the caller
/// sets when its listener left.
pub(crate) struct Job {
    pub(crate) request: GenRequest,
    pub(crate) events: mpsc::SyncSender<Event>,
    pub(crate) cancel: Arc<AtomicBool>,
    #[cfg(test)]
    pending: Option<QueueCharge>,
    #[cfg(test)]
    sender_permit: Option<SenderPermit>,
}

impl Job {
    pub(crate) fn new(request: GenRequest, events: mpsc::SyncSender<Event>) -> Self {
        let cancel = request.cancel.clone();
        Self {
            request,
            events,
            cancel,
            #[cfg(test)]
            pending: None,
            #[cfg(test)]
            sender_permit: None,
        }
    }
}

#[cfg(test)]
struct QueueCharge(Arc<std::sync::atomic::AtomicUsize>);

#[cfg(test)]
impl Drop for QueueCharge {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
pub(super) const BOUNDED_CHANNEL_LIMIT: usize = 3;

#[cfg(test)]
#[derive(Default)]
struct ChannelBudget {
    live: std::sync::atomic::AtomicUsize,
    allocated: std::sync::atomic::AtomicUsize,
    departed_senders: std::sync::atomic::AtomicUsize,
    quota_attempts: std::sync::atomic::AtomicUsize,
    locked_refusals: std::sync::atomic::AtomicUsize,
    enqueued: std::sync::atomic::AtomicUsize,
    send_observers: Mutex<Option<SendObservers>>,
}

#[cfg(test)]
struct SendObservers {
    before: Box<dyn FnOnce() + Send>,
    committed: Box<dyn FnOnce() + Send>,
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ChannelStats {
    pub live: usize,
    pub allocated: usize,
    pub departed_senders: usize,
    pub quota_attempts: usize,
    pub locked_refusals: usize,
    pub enqueued: usize,
}

#[cfg(test)]
impl ChannelBudget {
    fn charge(self: &Arc<Self>) -> Result<Arc<ChannelPermit>, EngineError> {
        self.live
            .try_update(Ordering::AcqRel, Ordering::Acquire, |live| {
                (live < BOUNDED_CHANNEL_LIMIT).then(|| live + 1)
            })
            .map_err(|_| EngineError::Device("the engine event-channel quota is full".into()))?;
        Ok(Arc::new(ChannelPermit { budget: self.clone() }))
    }

    fn stats(&self) -> ChannelStats {
        ChannelStats {
            live: self.live.load(Ordering::Acquire),
            allocated: self.allocated.load(Ordering::Acquire),
            departed_senders: self.departed_senders.load(Ordering::Acquire),
            quota_attempts: self.quota_attempts.load(Ordering::Acquire),
            locked_refusals: self.locked_refusals.load(Ordering::Acquire),
            enqueued: self.enqueued.load(Ordering::Acquire),
        }
    }
}

#[cfg(test)]
pub(super) struct ChannelPermit {
    budget: Arc<ChannelBudget>,
}

#[cfg(test)]
impl Drop for ChannelPermit {
    fn drop(&mut self) {
        self.budget.live.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
struct SenderPermit(Arc<ChannelPermit>);

#[cfg(test)]
impl Drop for SenderPermit {
    fn drop(&mut self) {
        self.0.budget.departed_senders.fetch_add(1, Ordering::Release);
    }
}

pub(super) struct EventReceiver {
    // Drop the receive half before releasing its share of the quota.
    inner: mpsc::Receiver<Event>,
    #[cfg(test)]
    _permit: Option<Arc<ChannelPermit>>,
}

impl EventReceiver {
    #[cfg(test)]
    pub(super) fn try_recv(&self) -> Result<Event, mpsc::TryRecvError> {
        self.inner.try_recv()
    }

    #[cfg(test)]
    pub(super) fn recv_timeout(
        &self,
        timeout: std::time::Duration,
    ) -> Result<Event, mpsc::RecvTimeoutError> {
        self.inner.recv_timeout(timeout)
    }
}

pub(super) struct Submission(GenRequest);

pub(crate) enum Event {
    Token(u32),
    Done(Result<GenStats, EngineError>),
}

enum JobSender {
    Ordinary(mpsc::Sender<Job>),
    #[cfg(test)]
    Bounded {
        sender: mpsc::SyncSender<Job>,
        pending: Arc<std::sync::atomic::AtomicUsize>,
        limit: usize,
        channels: Arc<ChannelBudget>,
    },
}

pub(super) enum WorkError {
    Retry(EngineError),
    Stop(Stopped),
}

impl From<EngineError> for WorkError {
    fn from(error: EngineError) -> Self {
        match error {
            EngineError::DeviceLost(lost) => Self::Stop(Stopped::Lost(lost)),
            other => Self::Retry(other),
        }
    }
}

// The owner never crosses threads. Only its factory and host-side request/result channels do.
pub(super) trait WorkerOwner {
    // Ordinary owners must reach their existing guard and cache cancellation handling.
    #[cfg(test)]
    const SKIP_CANCELLED_AT_DEQUEUE: bool = false;

    fn info(&self) -> &ModelInfo;

    fn generate(
        &mut self,
        request: GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenStats, WorkError>;

    fn serve_batch(
        self,
        _slots: usize,
        _report: Arc<Mutex<crate::batch::SlotsReport>>,
        _queue: mpsc::Receiver<Job>,
        _dead: Arc<OnceLock<Stopped>>,
    ) where
        Self: Sized,
    {
        unreachable!("this model has only one slot");
    }

    fn quarantine(self)
    where
        Self: Sized,
    {
        // Dropping a model can free its buffers on the lost device.
        std::mem::forget(self);
    }
}

impl WorkerOwner for Core {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn generate(
        &mut self,
        request: GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenStats, WorkError> {
        Core::generate(self, request, cancel, on_token).map_err(WorkError::from)
    }

    fn serve_batch(
        self,
        slots: usize,
        report: Arc<Mutex<crate::batch::SlotsReport>>,
        queue: mpsc::Receiver<Job>,
        dead: Arc<OnceLock<Stopped>>,
    ) {
        crate::batch::Batcher::new(self, slots, report).serve(queue, dead);
    }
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
        Self::spawn_worker(
            slots,
            vocab,
            #[cfg(test)]
            None,
            build,
        )
    }

    pub(super) fn spawn_worker<W: WorkerOwner>(
        slots: usize,
        vocab: Arc<Vocab>,
        #[cfg(test)] queue_limit: Option<usize>,
        build: impl FnOnce(Arc<Vocab>) -> Result<W, EngineError> + Send + 'static,
    ) -> Result<Self, EngineError> {
        #[cfg(test)]
        if queue_limit.is_some() && slots != 1 {
            return Err(EngineError::Unsupported(
                "bounded validation requires a single owner".into(),
            ));
        }
        let report =
            (slots > 1).then(|| Arc::new(Mutex::new(crate::batch::SlotsReport::default())));
        let worker_report = report.clone();
        let (ready, built) = mpsc::channel();
        #[cfg(test)]
        let (jobs, queue) = if let Some(limit) = queue_limit {
            let (jobs, queue) = mpsc::sync_channel(limit);
            (
                JobSender::Bounded {
                    sender: jobs,
                    pending: Default::default(),
                    limit,
                    channels: Default::default(),
                },
                queue,
            )
        } else {
            let (jobs, queue) = mpsc::channel();
            (JobSender::Ordinary(jobs), queue)
        };
        #[cfg(not(test))]
        let (jobs, queue) = {
            let (jobs, queue) = mpsc::channel();
            (JobSender::Ordinary(jobs), queue)
        };
        let worker_vocab = vocab.clone();
        let dead = Arc::new(OnceLock::new());
        let worker_dead = dead.clone();
        let admission = Arc::new(Mutex::new(()));
        let worker_admission = admission.clone();
        #[cfg(debug_assertions)]
        let panic_after = Arc::new(std::sync::atomic::AtomicU64::new(0));
        #[cfg(debug_assertions)]
        let worker_panic_after = panic_after.clone();
        std::thread::Builder::new()
            .name("cursus-engine".into())
            .spawn(move || {
                let built = catch_unwind(AssertUnwindSafe(|| build(worker_vocab)));
                let owner = match built {
                    Ok(Ok(owner)) => {
                        ready.send(Ok(owner.info().clone())).ok();
                        owner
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
                            other => other.error(),
                        };
                        ready.send(Err(error)).ok();
                        return;
                    }
                };
                if let Some(report) = worker_report {
                    owner.serve_batch(slots, report, queue, worker_dead);
                    return;
                }
                serve_sequential(
                    owner,
                    queue,
                    worker_dead,
                    worker_admission,
                    #[cfg(debug_assertions)]
                    worker_panic_after,
                );
            })
            .map_err(|e| EngineError::Device(format!("cannot start the engine thread: {e}")))?;
        let info = built
            .recv()
            .map_err(|_| EngineError::Device("the engine thread stopped while loading".into()))??;
        Ok(Self {
            info,
            vocab,
            jobs,
            admission,
            dead,
            report,
            in_flight: if slots > 1 { usize::MAX } else { EVENTS_IN_FLIGHT },
            #[cfg(debug_assertions)]
            panic_after,
        })
    }

    pub(super) fn submit(&self, request: GenRequest) -> Result<EventReceiver, EngineError> {
        self.enqueue(self.prepare(request)?)
    }

    pub(super) fn prepare(&self, request: GenRequest) -> Result<Submission, EngineError> {
        check_prompt(&self.info, request.prompt.len())?;
        if let Some(stopped) = self.dead.get() {
            return Err(stopped.later_error());
        }
        Ok(Submission(request))
    }

    fn job_channel(&self, request: GenRequest) -> (Job, EventReceiver) {
        // With batching, room for the whole reply: the worker never waits on one listener.
        let room = self.in_flight.min(request.max_tokens.saturating_add(self.info.unit + 2));
        let (events, received) = mpsc::sync_channel(room);
        let received = EventReceiver {
            inner: received,
            #[cfg(test)]
            _permit: None,
        };
        (Job::new(request, events), received)
    }

    pub(super) fn enqueue(&self, submission: Submission) -> Result<EventReceiver, EngineError> {
        let _admission = self.admission.lock().unwrap_or_else(|p| p.into_inner());
        let stopped = self.dead.get();
        #[cfg(test)]
        let stopped = stopped.filter(|_| {
            !matches!(&self.jobs, JobSender::Bounded { .. })
                || !lifecycle_fault("skip-locked-refusal")
        });
        if let Some(stopped) = stopped {
            #[cfg(test)]
            if let JobSender::Bounded { channels, .. } = &self.jobs {
                channels.locked_refusals.fetch_add(1, Ordering::Release);
                if lifecycle_fault("ack-refused-contender") {
                    channels.enqueued.fetch_add(1, Ordering::Release);
                }
            }
            return Err(stopped.later_error());
        }
        let Submission(request) = submission;
        match &self.jobs {
            JobSender::Ordinary(sender) => {
                let (job, received) = self.job_channel(request);
                sender.send(job).map_err(|_| self.stopped_error())?;
                Ok(received)
            }
            #[cfg(test)]
            JobSender::Bounded { sender, pending, limit, channels } => {
                if request.constraint.is_some() {
                    return Err(EngineError::Unsupported(
                        "split validation accepts plain chat only".into(),
                    ));
                }
                channels.quota_attempts.fetch_add(1, Ordering::Release);
                pending
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                        (count < *limit).then(|| count + 1)
                    })
                    .map_err(|_| queue_full())?;
                let charge = QueueCharge(pending.clone());
                let permit = channels.charge()?;
                // An externally supplied Vec can have capacity far above its admitted length.
                let mut request = request;
                request.prompt = request.prompt.into_boxed_slice().into_vec();
                channels.allocated.fetch_add(1, Ordering::Release);
                let (mut job, mut received) = self.job_channel(request);
                job.pending = Some(charge);
                job.sender_permit = Some(SenderPermit(permit.clone()));
                received._permit = Some(permit);
                // Park the submitter after both charges and allocation, just before the send.
                // The observer mutex is released before calling the one-shot observer.
                let observers =
                    channels.send_observers.lock().unwrap_or_else(|p| p.into_inner()).take();
                let acknowledge_early = observers.is_some() && lifecycle_fault("early-stream-ack");
                let omit_ack = observers.is_some() && lifecycle_fault("omit-stream-ack");
                if acknowledge_early {
                    channels.enqueued.fetch_add(1, Ordering::Release);
                }
                let committed = observers.map(|observers| {
                    (observers.before)();
                    observers.committed
                });
                sender.try_send(job).map_err(|error| match error {
                    mpsc::TrySendError::Full(_) => queue_full(),
                    mpsc::TrySendError::Disconnected(_) => self.stopped_error(),
                })?;
                if !acknowledge_early && !omit_ack {
                    channels.enqueued.fetch_add(1, Ordering::Release);
                }
                if let Some(committed) = committed {
                    committed();
                }
                Ok(received)
            }
        }
    }

    #[cfg(test)]
    /// Counts waiting charges, including reservations whose jobs have not yet been sent.
    pub(super) fn waiting_charges(&self) -> usize {
        match &self.jobs {
            JobSender::Bounded { pending, .. } => pending.load(Ordering::Acquire),
            JobSender::Ordinary(_) => unreachable!("only bounded jobs have a queue charge"),
        }
    }

    #[cfg(test)]
    pub(super) fn observe_next_send(
        &self,
        before: impl FnOnce() + Send + 'static,
        committed: impl FnOnce() + Send + 'static,
    ) {
        let JobSender::Bounded { channels, .. } = &self.jobs else {
            unreachable!("only bounded sends have enqueue observations");
        };
        let mut slot = channels.send_observers.lock().unwrap_or_else(|p| p.into_inner());
        let observers = SendObservers { before: Box::new(before), committed: Box::new(committed) };
        assert!(slot.replace(observers).is_none(), "enqueue observation already armed");
    }

    #[cfg(test)]
    pub(super) fn channel_stats(&self) -> ChannelStats {
        match &self.jobs {
            JobSender::Bounded { channels, .. } => channels.stats(),
            JobSender::Ordinary(_) => unreachable!("only bounded channels have these counters"),
        }
    }

    pub(super) fn relay(
        &self,
        received: EventReceiver,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenStats, EngineError> {
        let gone = || self.stopped_error();
        let mut listening = true;
        loop {
            match received.inner.recv().map_err(|_| gone())? {
                // Tokens the worker sent before it saw the cancel are dropped.
                Event::Token(token) if listening && !cancel.load(Ordering::Acquire) => {
                    if !on_token(token) {
                        listening = false;
                        cancel.store(true, Ordering::Release);
                    }
                }
                Event::Token(_) => {}
                Event::Done(result) => return result,
            }
        }
    }

    fn stopped_error(&self) -> EngineError {
        match self.dead.get() {
            Some(stopped) => stopped.later_error(),
            None => EngineError::Device("the engine thread stopped".into()),
        }
    }

    /// Test hook, debug builds only: the next request panics on the worker thread after
    /// `delay` (as a bug in generation would), so tests can check that the engine reports
    /// itself broken and fails the requests queued behind it.
    #[cfg(debug_assertions)]
    pub fn panic_next_request_after(&self, delay: std::time::Duration) {
        self.panic_after.store(delay.as_millis().max(1) as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
fn queue_full() -> EngineError {
    EngineError::Device("the engine request queue is full".into())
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
        let cancel = request.cancel.clone();
        let received = self.submit(request)?;
        self.relay(received, &cancel, on_token)
    }
}

pub(super) fn make_run<'a>(
    request: GenRequest,
    ids: Specials,
    cancel: &'a AtomicBool,
    on_token: &'a mut dyn FnMut(u32) -> bool,
) -> (Vec<u32>, Run<'a>) {
    let run = Run {
        stable_prefix: request.stable_prefix,
        sampler: Sampler::new(request.sampling),
        params: request.sampling,
        constraint: request.constraint,
        ids,
        on_token,
        cancel,
        max_tokens: request.max_tokens.max(1),
        emitted: 0,
    };
    (request.prompt, run)
}

/// Tokens between two checks for NaN logits in a running reply.
pub(crate) const NAN_CHECK_TOKENS: usize = 64;

fn serve_sequential<W: WorkerOwner>(
    mut owner: W,
    queue: mpsc::Receiver<Job>,
    dead: Arc<OnceLock<Stopped>>,
    admission: Arc<Mutex<()>>,
    #[cfg(debug_assertions)] panic_after: Arc<std::sync::atomic::AtomicU64>,
) {
    // Ends when the engine (its sender) is dropped, or after a panic.
    let mut waiting = std::collections::VecDeque::new();
    while let Some(job) = next_job(&queue, &mut waiting) {
        #[cfg(test)]
        drop(job.pending);
        // Bound the channel until after the raw Sender has gone out of scope.
        #[cfg(test)]
        let _sender_permit = job.sender_permit;
        let Job { request, events, cancel, .. } = job;
        #[cfg(test)]
        if W::SKIP_CANCELLED_AT_DEQUEUE
            && cancel.load(Ordering::Acquire)
            && !lifecycle_fault("cancelled-queued-guard")
        {
            events.send(Event::Done(Ok(aborted(request.prompt.len())))).ok();
            continue;
        }
        let mut on_token = |token| {
            if cancel.load(Ordering::Acquire) {
                return false;
            }
            if events.send(Event::Token(token)).is_ok() {
                return true;
            }
            cancel.store(true, Ordering::Release);
            false
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            #[cfg(debug_assertions)]
            {
                let ms = panic_after.swap(0, Ordering::Relaxed);
                if ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                    panic!("the test hook's panic");
                }
            }
            owner.generate(request, &cancel, &mut on_token)
        }));
        let stopped = match result {
            Ok(Err(WorkError::Stop(stopped))) => stopped,
            Ok(Err(WorkError::Retry(error))) => {
                events.send(Event::Done(Err(error))).ok();
                continue;
            }
            Ok(Ok(stats)) => {
                events.send(Event::Done(Ok(stats))).ok();
                continue;
            }
            Err(panic) => {
                let stopped = Stopped::from_panic(panic.as_ref());
                #[cfg(test)]
                if W::SKIP_CANCELLED_AT_DEQUEUE
                    && lifecycle_fault("panic-retry")
                    && matches!(&stopped, Stopped::Panicked(reason) if reason == "scripted owner panic")
                {
                    events.send(Event::Done(Err(stopped.error()))).ok();
                    continue;
                }
                stopped
            }
        };
        {
            let _admission = admission.lock().unwrap_or_else(|p| p.into_inner());
            // Earlier prepared submissions must recheck this latch under the same lock.
            dead.set(stopped.clone()).ok();
        }
        drop(waiting);
        drop(queue);
        if stopped.lost().is_some() {
            owner.quarantine();
        }
        events.send(Event::Done(Err(stopped.error()))).ok();
        return;
    }
}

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
        let (prompt, mut run) = make_run(request, self.vocab.ids, cancel, on_token);
        if let Some(hybrid) = &self.hybrid {
            let mut hybrid = hybrid.lock().unwrap_or_else(|p| p.into_inner());
            return self.generate_hybrid(&mut hybrid, &prompt, &mut run);
        }
        let mut state = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        match &mut *state {
            State::Tok { model, caches, kept, graphs } => {
                self.generate_tok(model, caches, kept, graphs, &prompt, &mut run)
            }
            State::Looped(looped) => self.generate_looped(looped, &prompt, &mut run),
            State::Ncm { model, cache, kept, graphs } => {
                self.generate_ncm(model, cache, kept, graphs, &prompt, &mut run)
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
            sender.send(Job::new(request, events)).unwrap();
        }
        drop(sender);
        let mut waiting = std::collections::VecDeque::new();
        for expected in [2, 3, 1, 4] {
            assert_eq!(next_job(&incoming, &mut waiting).unwrap().request.prompt, [expected]);
        }
        assert!(next_job(&incoming, &mut waiting).is_none());
    }
}
