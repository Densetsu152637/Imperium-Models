use std::process::{Child, Command};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use cursus_guard::loss::{DEVICE_LOST_EXIT, DeviceLost};
use cursus_model::looped::offload::SplitExecution;
use serde_json::Value;

use super::super::*;
use super::fixture::*;
use crate::app::{device_loss, exit_after_device_loss, record_load_failure};
use crate::engine::{Backend, worker::Event};
use crate::server::AppState;

const LOSS_MESSAGE: &str = "scripted guard loss";

#[test]
fn stopped_worker_and_panicking_owner_retire_active_queued_and_later_calls() {
    let fixture = Fixture::new();
    for (outcome, reason) in [
        (Outcome::WorkerStopped, "CPU projection worker stopped"),
        (Outcome::Panic, "scripted owner panic"),
    ] {
        let trace = Arc::new(Trace::default());
        let (engine, _) = fixture.engine(
            split(SplitExecution::Concurrent),
            CacheScope::Trusted { reuse: true },
            &trace,
            &Probe::new(&trace),
        );
        let hold = trace.arm(Phase::Prefill);
        let active = engine.submit(request(&engine, "BCAA")).unwrap();
        let (step, _) = hold.pending();
        let queued = engine.submit(request(&engine, "BCAAD")).unwrap();
        assert_eq!(queued.try_recv().err(), Some(mpsc::TryRecvError::Empty));
        hold.release(outcome);
        assert!(finish(&active).1.unwrap_err().to_string().contains(reason));
        assert_disconnected(&queued);
        assert!(
            engine
                .relay(queued, &AtomicBool::new(false), &mut |_| true)
                .unwrap_err()
                .to_string()
                .contains(reason)
        );
        assert!(
            engine
                .generate(request(&engine, "BCAA"), &mut |_| true)
                .unwrap_err()
                .to_string()
                .contains(reason)
        );
        assert_eq!(engine.device_lost(), None);
        assert!(trace.await_note(TIMEOUT, |n| matches!(n, Note::Retired(Disposition::Dropped))));
        let notes = trace.notes();
        assert!(!notes.iter().any(|n| matches!(n, Note::Published(_))));
        assert_eq!(notes.iter().filter(|n| matches!(n, Note::Submitted(_))).count(), 1);
        let submitted =
            notes.iter().position(|n| matches!(n, Note::Submitted(s) if *s == step)).unwrap();
        assert!(!notes[submitted + 1..].iter().any(|n| matches!(n, Note::ProbeEntered(..))));
    }
}

#[test]
fn startup_guard_stream_guard_and_typed_model_loss_exit_88() {
    let (_, module) = module_path!().split_once("::").unwrap();
    for name in ["child_startup_guard_loss", "child_stream_guard_loss", "child_typed_model_loss"] {
        let mut child = ExitingChild(
            Command::new(std::env::current_exe().unwrap())
                .arg("--ignored")
                .arg("--exact")
                .arg(format!("{module}::{name}"))
                .arg("--nocapture")
                .spawn()
                .unwrap(),
        );
        let deadline = Instant::now() + 2 * TIMEOUT;
        let status = loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                break status;
            }
            assert!(Instant::now() < deadline, "{name} failed to acknowledge process exit");
            thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(status.code(), Some(i32::from(DEVICE_LOST_EXIT)), "{name}");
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
    let fixture = Fixture::new();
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
    assert!(trace.await_note(TIMEOUT, |n| matches!(n, Note::Retired(Disposition::Quarantined))));
    assert_eq!(check_guard_loss(&trace.notes()), Ok(startup));
    finish_process(state, LOSS_MESSAGE).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "launched in a subprocess by startup_guard_stream_guard_and_typed_model_loss_exit_88"]
async fn child_stream_guard_loss() {
    let fixture = Fixture::new();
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

    // One already successful check precedes the final guard, after the actual split steps
    // and before cache publication. This pending ticket belongs to the server's guard.
    let hold = probe.arm(1);
    let response = http.chat(true).await.error_for_status().unwrap();
    let guard_ticket = hold.pending();
    let first = engine.submit(request(&engine, "queued one")).unwrap();
    let second = engine.submit(request(&engine, "queued two")).unwrap();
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

    let (parked, release, acknowledged) = park_caller(&engine);
    assert!(!trace.await_note(Duration::ZERO, |n| matches!(n, Note::Retired(_))));
    hold.release(Outcome::Lost);
    assert!(trace.await_note(TIMEOUT, |n| matches!(n, Note::Retired(Disposition::Quarantined))));
    release.try_send(()).unwrap();

    let text = response.text().await.unwrap();
    let stream = sse(&text);
    assert!(!contents(&stream).is_empty());
    assert!(stream.iter().any(|chunk| chunk["error"]["reason"] == "device_lost"));
    assert!(stream.iter().all(|chunk| chunk["choices"][0]["finish_reason"].is_null()));
    for queued in [first, second] {
        assert_disconnected(&queued);
        assert_lost(engine.relay(queued, &AtomicBool::new(false), &mut |_| true));
    }
    assert_lost(acknowledged.recv_timeout(TIMEOUT).expect("late caller must acknowledge refusal"));
    parked.join().unwrap();
    assert_503(http.health().await).await;
    assert_503(http.chat(false).await).await;
    http.idle().await;
    assert_eq!(http.state.models()[0].served(), 3);

    let notes = trace.notes();
    assert!(!notes.iter().any(|n| matches!(n, Note::Published(3))));
    assert_eq!(check_guard_loss(&notes), Ok(guard_ticket));
    let mut planted = notes.clone();
    planted.push(Note::ProbeEntered(guard_ticket + 1, ProbeOp::Release));
    assert_eq!(check_guard_loss(&planted), Err("late probe entry"));
    planted = notes;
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
    http.idle().await;
    assert_eq!(http.state.models()[0].served(), 2);
}

type Parked =
    (thread::JoinHandle<()>, mpsc::SyncSender<()>, mpsc::Receiver<Result<GenStats, EngineError>>);

fn park_caller(engine: &Arc<Engine>) -> Parked {
    let (entered, at_boundary) = mpsc::sync_channel(1);
    let (release, released) = mpsc::sync_channel(1);
    let (ack, acknowledged) = mpsc::sync_channel(1);
    let engine = engine.clone();
    let caller = thread::spawn(move || {
        let request = request(&engine, "later");
        entered.try_send(()).unwrap();
        released.recv_timeout(TIMEOUT).expect("released contender");
        let outcome =
            engine.generate(request, &mut |_| panic!("a refused caller received a token"));
        ack.try_send(outcome).unwrap();
    });
    at_boundary.recv_timeout(TIMEOUT).expect("contender must be parked");
    (caller, release, acknowledged)
}

fn assert_waiting(events: &mpsc::Receiver<Event>) {
    assert_eq!(events.try_recv().err(), Some(mpsc::TryRecvError::Empty));
}

fn assert_disconnected(events: &mpsc::Receiver<Event>) {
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
    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let (engine, reservation) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Trusted { reuse: true },
        &trace,
        &Probe::new(&trace),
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
    let notes = trace.notes();
    let complete = notes
        .iter()
        .position(|n| matches!(n, Note::Completed(s, None, _) if *s == step))
        .expect("typed loss completed at the service boundary");
    assert!(
        !notes[complete + 1..]
            .iter()
            .any(|n| matches!(n, Note::Published(_) | Note::ProbeEntered(..)))
    );
    finish_process(http.state.clone(), "scripted stale context").await;
}

async fn finish_process(state: Arc<AppState>, reason: &str) -> ! {
    let lost: DeviceLost =
        tokio::time::timeout(TIMEOUT, device_loss(state, Duration::ZERO)).await.unwrap();
    assert_eq!(lost.reason, reason);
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
