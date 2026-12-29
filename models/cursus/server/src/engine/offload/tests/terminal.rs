use std::io::Write;
use std::process::{Child, Command};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use cursus_guard::loss::{DEVICE_LOST_EXIT, DeviceLost};
use cursus_guard::probe::DeviceProbe;
use cursus_model::looped::offload::SplitExecution;
use serde_json::Value;

use super::super::*;
use super::fixture::*;
use crate::app::{device_loss, exit_after_device_loss, record_load_failure};
use crate::engine::Backend;
use crate::engine::lifecycle_control::{CHILD_ENV, FAULT_ENV};
use crate::engine::worker::{ChannelStats, EventReceiver};
use crate::server::AppState;

const LOSS_MESSAGE: &str = "scripted guard loss";

#[tokio::test]
async fn stopped_worker_and_panicking_owner_retire_channel_priority_and_parked_calls() {
    let fixture = Fixture::new();
    for (outcome, reason) in [
        (Outcome::WorkerStopped, "CPU projection worker stopped"),
        (Outcome::Panic, "scripted owner panic"),
    ] {
        let trace = Arc::new(Trace::default());
        let (engine, reservation) = fixture.engine(
            split(SplitExecution::Concurrent),
            CacheScope::Trusted { reuse: true },
            &trace,
            &Probe::new(&trace),
        );
        let http = Http::ready(engine.clone(), reservation).await;

        let hold_first = trace.arm_at(Phase::Prefill, Some(1));
        let first = engine.submit(request(&engine, "BCAA")).unwrap();
        assert_eq!(hold_first.pending().0.attempt, 1);
        let hold_second = trace.arm_at(Phase::Prefill, Some(2));
        let mut background = request(&engine, "background");
        background.background = true;
        let priority = engine.submit(background).unwrap();
        let active = engine.submit(request(&engine, "CABC")).unwrap();
        hold_first.release(Outcome::Success);
        assert!(finish(&first).1.is_ok());
        drop(first);
        let (step, _) = hold_second.pending();
        assert_eq!(step.attempt, 2);
        assert_eq!(engine.waiting_charges(), 1, "background job waits in the priority deque");

        let channel = engine.submit(request(&engine, "channel")).unwrap();
        assert_eq!(engine.waiting_charges(), 2, "the second job remains in the channel");
        let parked = park_caller(&engine);
        assert_waiting(&priority);
        assert_waiting(&channel);
        hold_second.release(outcome);
        assert!(finish(&active).1.unwrap_err().to_string().contains(reason));
        assert_eq!(
            engine.broken().as_deref(),
            Some(reason),
            "owner failure was routed to retry: {reason}"
        );
        drop(active);
        for queued in [priority, channel] {
            assert_disconnected(&queued);
            assert!(
                engine
                    .relay(queued, &AtomicBool::new(false), &mut |_| true)
                    .unwrap_err()
                    .to_string()
                    .contains(reason)
            );
        }
        assert_eq!(engine.waiting_charges(), 0);
        await_channels(&engine, |stats| stats.live == 0);
        let before = engine.channel_stats();
        parked.release();
        assert!(parked.acknowledge().unwrap_err().to_string().contains(reason));
        assert_refused_under_lock(&engine, before);
        assert_eq!(engine.device_lost(), None);
        assert!(trace.await_note(TIMEOUT, |n| matches!(n, Note::Retired(Disposition::Dropped))));
        let notes = trace.notes();
        assert!(notes.iter().any(|n| matches!(n, Note::RuntimeDropped)));
        assert!(!notes.iter().any(|n| matches!(n, Note::Published(2))));
        let submitted =
            notes.iter().position(|n| matches!(n, Note::Submitted(s) if *s == step)).unwrap();
        assert!(!notes[submitted + 1..].iter().any(|n| matches!(n, Note::ProbeEntered(..))));
        for response in [http.health().await, http.chat(false).await] {
            assert_eq!(response.status(), 503);
            let body: Value = response.json().await.unwrap();
            assert!(body["error"]["message"].as_str().unwrap().contains(reason));
        }
        http.close().await;
    }
}

const CHILD_FIXTURE: &str = "CURSUS_SERVER_TEST_CHILD_FIXTURE";

fn child_fixture() -> Fixture {
    let directory =
        std::env::var_os(CHILD_FIXTURE).expect("test parent supplied a fixture directory");
    Fixture::at(std::path::Path::new(&directory), 5)
}

#[test]
fn startup_guard_stream_guard_and_typed_model_loss_exit_88() {
    let (_, module) = module_path!().split_once("::").unwrap();
    let selected = std::env::var(CHILD_ENV).ok();
    let scratch = tempfile::tempdir().unwrap();
    for name in ["child_startup_guard_loss", "child_stream_guard_loss", "child_typed_model_loss"] {
        let fixture = tempfile::tempdir_in(scratch.path()).unwrap();
        let fixture_path = fixture.path().to_owned();
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .arg("--ignored")
            .arg("--exact")
            .arg(format!("{module}::{name}"))
            .arg("--nocapture")
            .env(CHILD_FIXTURE, &fixture_path)
            .env_remove(CHILD_ENV);
        if selected.as_deref() != Some(name) {
            command.env_remove(FAULT_ENV);
        }
        let mut child = ExitingChild(command.spawn().unwrap());
        let deadline = Instant::now() + 2 * TIMEOUT;
        let status = loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                break status;
            }
            assert!(Instant::now() < deadline, "{name} failed to acknowledge process exit");
            thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(status.code(), Some(i32::from(DEVICE_LOST_EXIT)), "{name} did not exit 88");
        assert!(fixture_path.join("weights.safetensors").is_file());
        assert!(fixture_path.join("tokenizer.json").is_file());
        if name == "child_startup_guard_loss" && lifecycle_fault("omit-child-cleanup") {
            let _ = fixture.keep();
        } else {
            fixture.close().unwrap();
        }
        assert!(!fixture_path.exists(), "{name} left its fixture behind");
        println!("lifecycle child cleaned: {name} exit=88");
    }
}

struct ExitingChild(Child);

impl Drop for ExitingChild {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "launched in a subprocess by startup_guard_stream_guard_and_typed_model_loss_exit_88"]
async fn child_startup_guard_loss() {
    println!("lifecycle child started: child_startup_guard_loss");
    let fixture = child_fixture();
    let trace = Arc::new(Trace::default());
    let probe = Probe::new(&trace);
    let hold = probe.arm(0);
    let state = Arc::new(AppState::loading("tiny", "", 1, SAMPLING));
    let http = Http::new(state.clone()).await;
    let build = tokio::task::spawn_blocking({
        let plan = fixture.plan();
        let observe = trace.clone();
        let guard = probe.guard();
        move || {
            load_flex(
                plan,
                split(SplitExecution::Concurrent),
                LIMITS,
                CacheScope::Untrusted,
                guard,
                observe,
            )
        }
    });
    let startup = hold.pending();
    assert!(trace.notes().iter().any(|n| matches!(n, Note::Placed(_))));
    assert!(!build.is_finished(), "the guard has a pending startup ticket");
    hold.release(Outcome::Lost);

    let error = tokio::time::timeout(TIMEOUT, build)
        .await
        .unwrap()
        .unwrap()
        .err()
        .expect("typed startup loss");
    assert!(
        matches!(&error, LoadError::Engine(EngineError::DeviceLost(lost)) if lost.reason == LOSS_MESSAGE)
    );
    record_load_failure(&state, &state.models()[0], &error);
    assert_503(http.health().await).await;
    assert_503(http.chat(false).await).await;
    // The completed startup result already followed the real quarantine operation.
    if lifecycle_fault("late-probe") {
        let _ = probe.reserved(&Device::flex());
    }
    assert_eq!(check_guard_loss(&trace.notes()), Ok(startup), "startup guard quarantine trace");
    let _ = probe.reserved(&Device::flex());
    assert_eq!(check_guard_loss(&trace.notes()), Err("late probe entry"));
    finish_process(state, LOSS_MESSAGE).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "launched in a subprocess by startup_guard_stream_guard_and_typed_model_loss_exit_88"]
async fn child_stream_guard_loss() {
    println!("lifecycle child started: child_stream_guard_loss");
    let fixture = child_fixture();
    let trace = Arc::new(Trace::default());
    let probe = Probe::new(&trace);
    let (engine, reservation) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Trusted { reuse: true },
        &trace,
        &probe,
    );
    let http = Http::ready(engine.clone(), reservation).await;
    recoverable_stream_then_retry(&http, &trace).await;

    // Stage an interactive SSE request and a background request behind a real call.
    // The SSE request takes the next slot, leaving the background job in the priority deque.
    let lead = trace.arm_at(Phase::Prefill, Some(3));
    let lead_request = engine.submit(request(&engine, "lead")).unwrap();
    assert_eq!(lead.pending().0.attempt, 3);
    let mut background = request(&engine, "queued background");
    background.background = true;
    let first = engine.submit(background).unwrap();
    // The two completed HTTP calls, lead, and background have each sent a job.
    // The stream below is the sole additional submitter while the lead is parked.
    let before_stream = engine.channel_stats();
    assert_eq!(before_stream.enqueued, 4);
    let stream_enqueued = |stats: &ChannelStats| stats.enqueued == before_stream.enqueued + 1;

    let (pause, reserved) = handshake();
    let (sent, committed) = mpsc::sync_channel(1);
    engine.observe_next_send(
        move || assert!(matches!(reserved.enter(()), Outcome::Success)),
        move || sent.try_send(()).unwrap(),
    );
    let response = http.chat(true).await.error_for_status().unwrap();
    pause.pending();
    assert_eq!(committed.try_recv(), Err(mpsc::TryRecvError::Empty));
    assert_eq!(engine.waiting_charges(), 2);
    let before_send = engine.channel_stats();
    assert_eq!(before_send.live, before_stream.live + 1);
    assert_eq!(before_send.quota_attempts, before_stream.quota_attempts + 1);
    assert_eq!(before_send.allocated, before_stream.allocated + 1);
    assert!(
        !stream_enqueued(&before_send),
        "reservation and allocation must not acknowledge stream enqueue"
    );
    pause.release(Outcome::Success);
    committed.recv_timeout(TIMEOUT).expect("raw stream send must commit");
    assert!(
        stream_enqueued(&engine.channel_stats()),
        "committed stream send omitted its acknowledgement"
    );

    // The leading call's final check and the SSE call's entry check succeed.
    // The next ticket belongs to the server after model work and before publication.
    let hold = probe.arm(2);
    lead.release(Outcome::Success);
    assert!(finish(&lead_request).1.is_ok());
    drop(lead_request);
    let guard_ticket = hold.pending();
    assert_eq!(engine.waiting_charges(), 1);
    let second = engine.submit(request(&engine, "queued in channel")).unwrap();
    assert_waiting(&first);
    assert_waiting(&second);
    assert!(
        engine
            .submit(request(&engine, "queue full"))
            .err()
            .unwrap()
            .to_string()
            .contains("queue is full")
    );

    let parked = park_caller(&engine);
    assert!(!trace.await_note(Duration::ZERO, |n| matches!(n, Note::Retired(_))));
    hold.release(Outcome::Lost);
    assert!(trace.await_note(TIMEOUT, |n| matches!(n, Note::Retired(Disposition::Quarantined))));

    let text = response.text().await.unwrap();
    let stream = sse(&text);
    assert!(!contents(&stream).is_empty());
    assert!(stream.iter().any(|chunk| chunk["error"]["reason"] == "device_lost"));
    assert!(stream.iter().all(|chunk| chunk["choices"][0]["finish_reason"].is_null()));

    // Keep both queued receivers held. Only the stream permit must retire before the
    // contender can reach the disconnected send when the locked refusal is omitted.
    await_channels(&engine, |stats| stats.live == 2);
    let before = engine.channel_stats();
    parked.release();
    assert_lost(parked.acknowledge());
    assert_refused_under_lock(&engine, before);
    for queued in [first, second] {
        assert_disconnected(&queued);
        assert_lost(engine.relay(queued, &AtomicBool::new(false), &mut |_| true));
    }
    assert_eq!(engine.waiting_charges(), 0);
    await_channels(&engine, |stats| stats.live == 0);
    assert_503(http.health().await).await;
    assert_503(http.chat(false).await).await;
    http.idle(3).await;

    let notes = trace.notes();
    assert!(!notes.iter().any(|n| matches!(n, Note::Published(4))));
    assert_eq!(check_guard_loss(&notes), Ok(guard_ticket));
    let _ = probe.reserved(&Device::flex());
    assert_eq!(check_guard_loss(&trace.notes()), Err("late probe entry"));
    let mut planted = notes;
    planted.retain(|note| !matches!(note, Note::Retired(_)));
    assert_eq!(check_guard_loss(&planted), Err("retirement acknowledgement missing"));
    finish_process(http.state.clone(), LOSS_MESSAGE).await;
}

async fn recoverable_stream_then_retry(http: &Http, trace: &Trace) {
    let first = trace.arm(Phase::Prefill);
    let response = http.chat(true).await.error_for_status().unwrap();
    let (step, _) = first.pending();
    first.release(Outcome::Recoverable);
    let chunks = sse(&response.text().await.unwrap());
    assert!(
        chunks
            .iter()
            .any(|c| c["error"]["message"].as_str().is_some_and(|m| m.contains("scripted retry")))
    );
    assert!(trace.await_note(TIMEOUT, |n| matches!(n, Note::Completed(s, None, _) if *s == step)));
    assert!(!trace.notes().iter().any(|n| matches!(n, Note::Published(1))));
    let body = http.chat(true).await.error_for_status().unwrap().text().await.unwrap();
    let chunks = sse(&body);
    assert_eq!(contents(&chunks).chars().count(), 4);
    assert!(chunks.iter().any(|c| c["choices"][0]["finish_reason"] == "length"));
    assert!(trace.await_note(TIMEOUT, |n| matches!(n, Note::Published(2))));
    http.idle(2).await;
}

struct Parked {
    caller: thread::JoinHandle<()>,
    release: mpsc::SyncSender<()>,
    acknowledged: mpsc::Receiver<Result<GenStats, EngineError>>,
    settled: mpsc::Receiver<()>,
}

impl Parked {
    fn release(&self) {
        self.release.try_send(()).unwrap();
    }

    fn acknowledge(self) -> Result<GenStats, EngineError> {
        self.settled.recv_timeout(TIMEOUT).expect("released contender must finish enqueue");
        self.caller.join().unwrap();
        self.acknowledged.try_recv().expect("released contender omitted its acknowledgement")
    }
}

fn park_caller(engine: &Arc<Engine>) -> Parked {
    let (entered, at_boundary) = mpsc::sync_channel(1);
    let (release, released) = mpsc::sync_channel(1);
    let (ack, acknowledged) = mpsc::sync_channel(1);
    let (settle, settled) = mpsc::sync_channel(1);
    let engine = engine.clone();
    let caller = thread::spawn(move || {
        let submission = engine.prepare(request(&engine, "later")).unwrap();
        entered.try_send(()).unwrap();
        released.recv_timeout(TIMEOUT).expect("released contender");
        let outcome = engine.enqueue(submission).and_then(|events| {
            engine.relay(events, &AtomicBool::new(false), &mut |_| {
                panic!("a refused caller received a token")
            })
        });
        if !lifecycle_fault("omit-contender-ack") {
            ack.try_send(outcome).unwrap();
        }
        settle.try_send(()).unwrap();
    });
    at_boundary.recv_timeout(TIMEOUT).expect("contender must be parked");
    Parked { caller, release, acknowledged, settled }
}

fn assert_refused_under_lock(engine: &Engine, before: ChannelStats) {
    let after = engine.channel_stats();
    assert_eq!(
        after.locked_refusals,
        before.locked_refusals + 1,
        "prepared contender missed the locked terminal refusal"
    );
    assert_eq!(after.quota_attempts, before.quota_attempts);
    assert_eq!(after.allocated, before.allocated);
    assert_eq!(after.enqueued, before.enqueued, "refused contender was acknowledged as sent");
}

fn assert_waiting(events: &EventReceiver) {
    assert_eq!(events.try_recv().err(), Some(mpsc::TryRecvError::Empty));
}

fn assert_disconnected(events: &EventReceiver) {
    assert!(matches!(events.recv_timeout(TIMEOUT), Err(mpsc::RecvTimeoutError::Disconnected)));
}

fn check_guard_loss(notes: &[Note]) -> Result<usize, &'static str> {
    let (at, id) = notes
        .iter()
        .enumerate()
        .find_map(|(at, note)| match note {
            Note::ReportedLoss(id) => Some((at, *id)),
            _ => None,
        })
        .ok_or("loss acknowledgement missing")?;
    let before = &notes[..at];
    for (entry, op) in before.iter().filter_map(|n| match n {
        Note::ProbeEntered(entry, op) => Some((*entry, *op)),
        _ => None,
    }) {
        if !before.iter().any(|n| matches!(n, Note::ProbeCompleted(done, operation) if (*done, *operation) == (entry, op))) {
            return Err("probe completion acknowledgement missing");
        }
    }
    if !before.last().is_some_and(
        |note| matches!(note, Note::ProbeCompleted(done, ProbeOp::Sync) if *done == id),
    ) {
        return Err("fatal sync completion acknowledgement missing");
    }
    let after = &notes[at + 1..];
    if after.iter().any(|note| matches!(note, Note::ProbeEntered(..) | Note::Submitted(_))) {
        return Err("late probe entry");
    }
    if notes.iter().any(|note| matches!(note, Note::RuntimeDropped)) {
        return Err("primary runtime was actually dropped after loss");
    }
    if !after.iter().any(|note| matches!(note, Note::Retired(Disposition::Quarantined)))
        || after.iter().any(|note| matches!(note, Note::Retired(Disposition::Dropped)))
    {
        return Err("retirement acknowledgement missing");
    }
    Ok(id)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "launched in a subprocess by startup_guard_stream_guard_and_typed_model_loss_exit_88"]
async fn child_typed_model_loss() {
    println!("lifecycle child started: child_typed_model_loss");
    let fixture = child_fixture();
    let trace = Arc::new(Trace::default());
    let probe = Probe::new(&trace);
    let (engine, reservation) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Trusted { reuse: true },
        &trace,
        &probe,
    );
    let http = Http::ready(engine.clone(), reservation).await;
    let hold = trace.arm(Phase::Decode);
    let response = http.chat(true).await.error_for_status().unwrap();
    let (step, _) = hold.pending();
    hold.release(Outcome::Lost);
    let chunks = sse(&response.text().await.unwrap());
    assert!(chunks.iter().any(|c| c["error"]["reason"] == "device_lost"));
    assert!(trace.await_note(TIMEOUT, |n| matches!(n, Note::Retired(Disposition::Quarantined))));
    assert_503(http.health().await).await;
    assert_503(http.chat(false).await).await;
    http.idle(1).await;
    await_channels(&engine, |stats| stats.live == 0);
    assert!(matches!(
        engine.generate(request(&engine, "late"), &mut |_| true),
        Err(EngineError::DeviceLost(_))
    ));
    assert!(clean_after_typed_loss(&trace.notes(), step), "typed loss dropped the actual runtime");
    let _ = probe.reserved(&Device::flex());
    assert!(!clean_after_typed_loss(&trace.notes(), step));
    finish_process(http.state.clone(), "scripted stale context").await;
}

fn clean_after_typed_loss(notes: &[Note], step: Step) -> bool {
    let complete = notes
        .iter()
        .position(|n| matches!(n, Note::Completed(s, None, _) if *s == step))
        .expect("typed loss completed at the service boundary");
    let after = &notes[complete + 1..];
    after.iter().any(|n| matches!(n, Note::Retired(Disposition::Quarantined)))
        && !after.iter().any(|n| {
            matches!(
                n,
                Note::Published(_)
                    | Note::ProbeEntered(..)
                    | Note::Submitted(_)
                    | Note::RuntimeDropped
            )
        })
}

async fn finish_process(state: Arc<AppState>, reason: &str) -> ! {
    let lost: DeviceLost =
        tokio::time::timeout(TIMEOUT, device_loss(state, Duration::ZERO)).await.unwrap();
    assert_eq!(lost.reason, reason);
    println!("lifecycle terminal dispatcher: {}", i32::from(DEVICE_LOST_EXIT));
    std::io::stdout().flush().unwrap();
    exit_after_device_loss(lost)
}

async fn assert_503(response: reqwest::Response) {
    assert_eq!(response.status(), 503);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"]["reason"], "device_lost");
}

fn assert_lost(result: Result<GenStats, EngineError>) {
    assert!(matches!(result, Err(EngineError::DeviceLost(lost)) if lost.reason == LOSS_MESSAGE));
}
