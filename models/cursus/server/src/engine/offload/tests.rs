mod fixture;
mod terminal;

use burn::tensor::FloatDType;
use cursus_model::looped::offload::SplitExecution;
use serde_json::Value;

use super::*;
use crate::engine::{Backend, Finish};
use crate::testing::BYTE_TOKENIZER_SIZE;
use fixture::*;

type ProjectedRows = Vec<(Step, Vec<f32>)>;

fn calls(notes: &[Note]) -> (ProjectedRows, OffloadStats) {
    let mut rows = Vec::new();
    let mut stats = None;
    let mut pending = None;
    for entry in notes {
        match entry {
            Note::Submitted(step) => assert!(pending.replace(*step).is_none()),
            Note::Completed(step, row, cumulative) => {
                assert_eq!(pending.take(), Some(*step));
                if let Some(row) = row {
                    rows.push((*step, row.clone()));
                }
                stats = Some(*cumulative);
            }
            _ => {}
        }
    }
    assert_eq!(pending, None);
    (rows, stats.unwrap())
}

#[test]
fn invalid_flex_capacity_refuses_before_tokenizer_or_worker() {
    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let probe = Probe::new(&trace);
    let placement = split(SplitExecution::Concurrent);
    let mut plan = fixture.plan();
    let (need, _) = Reservation::admit(&plan, placement, LIMITS, true).unwrap();
    let exact =
        Limits { host_load: need.host_load, host_live: need.host_live, primary: need.primary };
    assert_eq!(Reservation::admit(&plan, placement, exact, true).unwrap().0, need);
    let fresh = Reservation::admit(&plan, placement, exact, false).unwrap().0;
    assert!(fresh.primary < need.primary && fresh.host_live < need.host_live);

    plan.tokenizer = Some(plan.tokenizer.unwrap().with_file_name("missing.json"));
    let denied = |plan, placement, limits, message: &str| {
        let error = load_flex(
            plan,
            placement,
            limits,
            CacheScope::Trusted { reuse: true },
            probe.guard(),
            trace.clone(),
        )
        .err()
        .expect("invalid capacity must fail");
        assert!(error.to_string().contains(message), "{error}");
        assert!(trace.notes().is_empty(), "invalid admission started the model or probe");
    };
    denied(plan, placement, Limits { host_load: need.host_load - 1, ..exact }, "host load limit");
    denied(
        fixture.plan(),
        placement,
        Limits { host_live: need.host_live - 1, ..exact },
        "host runtime limit",
    );
    denied(
        fixture.plan(),
        placement,
        Limits { primary: need.primary - 1, ..exact },
        "primary limit",
    );
    let mut wide = fixture.plan();
    wide.ctx = usize::MAX;
    denied(wide, placement, exact, "fit i32");
    let mut multi = fixture.plan();
    multi.slots = 2;
    denied(multi, placement, exact, "one slot");
    let mut fp = fixture.plan();
    fp.dtype = FloatDType::BF16;
    denied(fp, placement, exact, "F32 Flex precision");
    let all_cpu = VocabularyPlacement::Split {
        cpu_suffix: BYTE_TOKENIZER_SIZE,
        execution: SplitExecution::Concurrent,
    };
    denied(fixture.plan(), all_cpu, exact, "shards must be nonempty");
    let oversized = Fixture::new();
    let oversized_plan = oversized.plan();
    std::fs::File::options()
        .write(true)
        .open(oversized_plan.weights.as_ref().unwrap())
        .unwrap()
        .set_len(LIMITS.host_load as u64 + 1)
        .unwrap();
    denied(oversized_plan, placement, LIMITS, "mapping and staging");
}

#[tokio::test]
async fn seeded_chat_and_stream_match_across_projection_modes() {
    let fixture = Fixture::new();
    let mut baseline: Option<(String, ProjectedRows)> = None;
    for placement in [
        VocabularyPlacement::Primary,
        split(SplitExecution::Serial),
        split(SplitExecution::Concurrent),
    ] {
        let trace = Arc::new(Trace::default());
        let probe = Probe::new(&trace);
        let (engine, reservation) =
            fixture.engine(placement, CacheScope::Untrusted, &trace, &probe);
        let http = Http::ready(engine, reservation).await;
        let props = http.props().await;
        assert_eq!(props["total_slots"], 1);
        assert_eq!(props["vram_reserved_bytes"], reservation.primary);
        let output: Value =
            http.chat(false).await.error_for_status().unwrap().json().await.unwrap();
        let text = output["choices"][0]["message"]["content"].as_str().unwrap();
        assert_eq!(text.chars().count(), 4);
        assert_eq!(output["choices"][0]["finish_reason"], "length");
        assert_eq!(output["timings"]["decode_path"], "eager");
        assert_eq!(output["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

        let body = http.chat(true).await.error_for_status().unwrap().text().await.unwrap();
        let chunks = sse(&body);
        assert_eq!(contents(&chunks), text);
        assert!(chunks.iter().any(|chunk| chunk["choices"][0]["finish_reason"] == "length"));
        assert_eq!(chunks.last().unwrap()["usage"], output["usage"]);
        http.idle(2).await;
        assert_eq!(http.state.models()[0].served(), 2);
        http.close().await;
        assert!(
            trace.await_note(TIMEOUT, |note| matches!(note, Note::Retired(Disposition::Dropped)))
        );

        let notes = trace.notes();
        assert!(notes.iter().any(|n| matches!(n, Note::RuntimeDropped)));
        let (rows, stats) = calls(&notes);
        assert_eq!(rows.len(), 8, "only selected readout rows may be projected");
        for (a, b) in rows[..4].iter().zip(&rows[4..]) {
            assert_eq!(a.0.position, b.0.position);
            assert_eq!(a.1, b.1);
        }
        let footprint = notes
            .iter()
            .find_map(|note| match note {
                Note::Placed(footprint) => Some(*footprint),
                _ => None,
            })
            .unwrap();
        check_call_counts(placement, &notes, stats, footprint, reservation);
        if let Some((reference, reference_rows)) = &baseline {
            assert_eq!(text, reference);
            for ((actual_step, actual), (expected_step, expected)) in
                rows.iter().zip(reference_rows)
            {
                assert_eq!(actual_step, expected_step);
                assert_eq!(actual.len(), expected.len());
                for (&actual, &expected) in actual.iter().zip(expected) {
                    assert!((actual - expected).abs() <= 2e-5, "{actual} vs {expected}");
                }
            }
        } else {
            baseline = Some((text.to_string(), rows));
        }
    }
}

fn check_call_counts(
    placement: VocabularyPlacement,
    notes: &[Note],
    stats: OffloadStats,
    footprint: OffloadFootprint,
    reservation: Reservation,
) {
    let steps: Vec<_> = notes
        .iter()
        .filter_map(|note| match note {
            Note::Submitted(step) => Some(*step),
            _ => None,
        })
        .collect();
    assert_eq!(stats.committed_tokens, steps.len() as u64);
    assert_eq!(stats.primary_projections, 8);
    assert_eq!(stats.logit_downloads, 8);
    assert!(stats.committed_tokens > stats.primary_projections);
    assert_eq!(footprint.primary_weights_bytes, reservation.primary_weights);
    assert_eq!(footprint.load_host_peak_bytes + reservation.checkpoint_file, reservation.host_load);
    assert_eq!(footprint.checkpoint_file_bytes, reservation.checkpoint_file as u64);
    assert!(footprint.row_host_buffer_bytes + footprint.cpu_tied_bytes <= reservation.host_live);
    assert!(
        footprint.primary_weights_bytes + footprint.row_primary_buffer_bytes <= reservation.primary
    );
    match placement {
        VocabularyPlacement::Primary => {
            assert_eq!(footprint.cpu_tied_bytes, 0);
            assert_eq!(footprint.primary_tied_bytes, BYTE_TOKENIZER_SIZE * 4 * 4);
            assert_eq!(
                (
                    stats.cpu_projections,
                    stats.joins,
                    stats.hidden_downloads,
                    stats.embedding_uploads
                ),
                (0, 0, 0, 0)
            );
        }
        VocabularyPlacement::Split { cpu_suffix, .. } => {
            assert_eq!(footprint.cpu_tied_bytes, cpu_suffix * 4 * 4);
            assert_eq!(footprint.primary_tied_bytes, SEAM * 4 * 4);
            let uploaded = steps.iter().filter(|step| step.token as usize >= SEAM).count();
            assert!(uploaded > 0);
            assert_eq!(stats.embedding_uploads, uploaded as u64);
            assert_eq!((stats.cpu_projections, stats.joins, stats.hidden_downloads), (8, 8, 8));
        }
    }
}

#[test]
fn prefix_hits_are_exact_and_private_to_an_explicit_trusted_scope() {
    let fixture = Fixture::new();
    let placement = split(SplitExecution::Concurrent);
    assert_equal_length_cache_miss(&fixture, placement);
    let a = Arc::new(Trace::default());
    let b = Arc::new(Trace::default());
    let c = Arc::new(Trace::default());
    let (trusted, _) =
        fixture.engine(placement, CacheScope::Trusted { reuse: true }, &a, &Probe::new(&a));
    let (fresh, _) =
        fixture.engine(placement, CacheScope::Trusted { reuse: false }, &b, &Probe::new(&b));
    let (untrusted, _) = fixture.engine(placement, CacheScope::Untrusted, &c, &Probe::new(&c));

    for (index, (prompt, cached)) in
        [("BCAA", 0), ("BCAA", 4), ("BCAAD", 4), ("BDAA", 0), ("DD", 0), ("BCAA", 0)]
            .into_iter()
            .enumerate()
    {
        let attempt = index as u64 + 1;
        let (tokens, stats) = finish(&trusted.submit(request(&trusted, prompt)).unwrap());
        assert_eq!(length(stats.unwrap()).cached_tokens, cached);
        let actual = sampled_rows(&a, attempt);
        for (control, control_trace) in [(&fresh, &b), (&untrusted, &c)] {
            let (comparison, stats) = finish(&control.submit(request(control, prompt)).unwrap());
            assert_eq!(
                length(stats.unwrap()).cached_tokens,
                0,
                "untrusted and reuse-disabled scopes must replay cold"
            );
            assert_eq!(tokens, comparison, "{prompt}");
            compare_sampled(&actual, &sampled_rows(control_trace, attempt));
        }
    }
    // Same length and last token, different visible history. A cache-blind model
    // fixture cannot satisfy this discriminator.
    let cold_a = sampled_rows(&b, 1);
    let cold_b = sampled_rows(&b, 4);
    assert_eq!(cold_a[0].0, cold_b[0].0);
    assert!(cold_a[0].1.iter().zip(&cold_b[0].1).any(|(a, b)| (a - b).abs() > 1e-4));
    let trace = a.notes();
    assert!(trace.iter().any(|note| matches!(
        note,
        Note::Submitted(Step { attempt: 3, lineage: 1, position: 4, phase: Phase::Prefill, .. })
    )));
    assert!(trace.iter().any(|note| matches!(
        note,
        Note::Submitted(Step { attempt: 4, lineage: 4, position: 0, .. })
    )));
    for no_reuse in [&b, &c] {
        assert!(!no_reuse.notes().iter().any(|note| matches!(note, Note::Published(_))));
    }
}

fn assert_equal_length_cache_miss(fixture: &Fixture, placement: VocabularyPlacement) {
    let trace = Arc::new(Trace::default());
    let (engine, _) =
        fixture.engine(placement, CacheScope::Trusted { reuse: true }, &trace, &Probe::new(&trace));
    let (_, seeded) = finish(&engine.submit(request(&engine, "BCAA")).unwrap());
    assert_eq!(length(seeded.unwrap()).cached_tokens, 0);
    let (_, unrelated) = finish(&engine.submit(request(&engine, "BDAA")).unwrap());
    assert_eq!(length(unrelated.unwrap()).cached_tokens, 0, "different prompt reused a row");
}

fn sampled_rows(trace: &Trace, attempt: u64) -> Vec<(usize, Vec<f32>)> {
    trace
        .notes()
        .into_iter()
        .filter_map(|note| match note {
            Note::Sampled(id, position, row) if attempt == id => Some((position, row)),
            _ => None,
        })
        .collect()
}

fn compare_sampled(actual: &[(usize, Vec<f32>)], expected: &[(usize, Vec<f32>)]) {
    assert_eq!(actual.len(), 4);
    assert_eq!(actual.len(), expected.len());
    for ((actual_position, actual_row), (expected_position, expected_row)) in
        actual.iter().zip(expected)
    {
        assert_eq!(actual_position, expected_position);
        assert_eq!(actual_row.len(), BYTE_TOKENIZER_SIZE);
        assert_eq!(actual_row.len(), expected_row.len());
        for (actual, expected) in actual_row.iter().zip(expected_row) {
            assert!(
                (actual - expected).abs() <= 2e-5,
                "stale row at position {actual_position}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn cancelled_queued_request_never_enters_guard_or_model() {
    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let (engine, _) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Trusted { reuse: true },
        &trace,
        &Probe::new(&trace),
    );
    let hold = trace.arm(Phase::Prefill);
    let active = engine.submit(request(&engine, "BCAA")).unwrap();
    assert_eq!(hold.pending().0.attempt, 1);
    let queued = request(&engine, "BCAAD");
    let cancel = queued.cancel.clone();
    let queued = engine.submit(queued).unwrap();
    assert_eq!(queued.try_recv().err(), Some(std::sync::mpsc::TryRecvError::Empty));
    cancel.store(true, Ordering::Release);

    hold.release(Outcome::Success);
    assert_eq!(length(finish(&active).1.unwrap()).cached_tokens, 0);
    let (tokens, result) = finish(&queued);
    assert!(tokens.is_empty());
    assert_eq!(result.unwrap().completion_tokens, 0);
    drop(active);
    drop(queued);
    await_channels(&engine, |stats| stats.live == 0);
    let notes = trace.notes();
    assert_eq!(
        notes.iter().filter(|n| matches!(n, Note::ProbeEntered(_, ProbeOp::Sync))).count(),
        3,
        "cancelled queued work entered the guard"
    );
    assert!(
        !notes
            .iter()
            .any(|n| matches!(n, Note::Submitted(Step { attempt: 2, .. }) | Note::Published(2)))
    );
    assert_eq!(
        length(finish(&engine.submit(request(&engine, "BCAAD")).unwrap()).1.unwrap()).cached_tokens,
        4
    );
}

#[test]
fn cancelled_or_failed_steps_cannot_publish_a_candidate_prefix() {
    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let (engine, _) = fixture.engine(
        split(SplitExecution::Serial),
        CacheScope::Trusted { reuse: true },
        &trace,
        &Probe::new(&trace),
    );
    assert_eq!(
        length(finish(&engine.submit(request(&engine, "BCAA")).unwrap()).1.unwrap()).cached_tokens,
        0
    );
    let cold_trace = Arc::new(Trace::default());
    let (cold, _) = fixture.engine(
        split(SplitExecution::Serial),
        CacheScope::Untrusted,
        &cold_trace,
        &Probe::new(&cold_trace),
    );
    for (index, (phase, text, fail, expected_cache)) in [
        (Phase::Prefill, "BCAAD", false, 4),
        (Phase::Decode, "BCAAD", false, 5),
        (Phase::Decode, "BCAAD", true, 5),
    ]
    .into_iter()
    .enumerate()
    {
        let before = calls(&trace.notes()).1;
        let held = trace.arm(phase);
        let candidate = request(&engine, text);
        let cancel = candidate.cancel.clone();
        let candidate = engine.submit(candidate).unwrap();
        let (step, was_cancelled) = held.pending();
        assert!(!was_cancelled);
        assert_eq!(step.position, expected_cache);
        if fail {
            held.release(Outcome::Recoverable);
            assert!(finish(&candidate).1.unwrap_err().to_string().contains("scripted retry"));
        } else {
            cancel.store(true, Ordering::Release);
            held.release(Outcome::Success);
            let (tokens, status) = finish(&candidate);
            assert_eq!(status.unwrap().finish, Finish::Stop);
            assert_eq!(tokens.len(), usize::from(phase == Phase::Decode));
        }
        drop(candidate);
        await_channels(&engine, |stats| stats.live == 0);
        let after = trace.notes();
        assert_eq!(calls(&after).1, before, "cancelled or failed step committed model work");
        assert!(
            !after
                .iter()
                .any(|n| matches!(n, Note::Published(attempt) if *attempt == step.attempt))
        );
        let (tokens, retry) = finish(&engine.submit(request(&engine, text)).unwrap());
        let (expected, result) = finish(&cold.submit(request(&cold, text)).unwrap());
        assert_eq!(length(result.unwrap()).cached_tokens, 0);
        assert_eq!(tokens, expected);
        compare_sampled(
            &sampled_rows(&trace, step.attempt + 1),
            &sampled_rows(&cold_trace, index as u64 + 1),
        );
        assert_eq!(length(retry.unwrap()).cached_tokens, expected_cache);
        assert!(calls(&trace.notes()).1.committed_tokens > before.committed_tokens);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_disconnect_reaches_the_parked_prefill_and_retires_accounting() {
    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let (engine, reservation) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Trusted { reuse: true },
        &trace,
        &Probe::new(&trace),
    );
    let http = Http::ready(engine, reservation).await;
    let hold = trace.arm(Phase::Prefill);
    let entry = &http.state.models()[0];
    let (closed, after_close) = tokio::sync::oneshot::channel();
    entry.lifecycle_observations.observe_close(
        lifecycle_fault("disconnect-cancel"),
        move |cancelled| {
            let _ = closed.send(cancelled);
        },
    );
    let (between, pending_retirement) = handshake();
    let (settled, after_retirement) = tokio::sync::oneshot::channel();
    entry.lifecycle_observations.observe_retirement(
        lifecycle_fault("omit-served"),
        move || assert!(matches!(pending_retirement.enter(()), Outcome::Success)),
        move || {
            let _ = settled.send(());
        },
    );
    let response = http.chat(true).await.error_for_status().unwrap();
    let (step, cancelled) = hold.pending();
    assert!(!cancelled);
    assert_eq!(entry.processing(), 1);
    drop(response);
    assert!(
        tokio::time::timeout(TIMEOUT, after_close).await.unwrap().unwrap(),
        "disconnect watcher left cancel clear"
    );
    hold.release(Outcome::AwaitCancel);

    assert!(trace.await_note(TIMEOUT, |n| matches!(
        n, Note::Completed(s, None, stats) if *s == step && stats.committed_tokens == 0
    )));
    between.pending();
    assert_eq!(entry.processing(), 0);
    assert_eq!(entry.served(), 0);
    {
        let mut idle = std::pin::pin!(http.idle(1));
        let poll = std::future::poll_fn(|cx| std::task::Poll::Ready(idle.as_mut().poll(cx))).await;
        assert!(poll.is_pending(), "idle completed between the retirement counters");
    }
    between.release(Outcome::Success);
    tokio::time::timeout(TIMEOUT, after_retirement).await.unwrap().unwrap();
    assert_eq!(entry.served(), 1, "retired stream did not increment served");
    http.idle(1).await;
    assert_eq!(http.state.models()[0].served(), 1);
    let output: Value = http.chat(false).await.error_for_status().unwrap().json().await.unwrap();
    assert_eq!(output["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(output["choices"][0]["finish_reason"], "length");
    assert!(!trace.notes().iter().any(|n| matches!(n, Note::Published(1))));
    http.close().await;
}
#[test]
fn cancel_at_final_guard_after_model_completion_keeps_previous_snapshot() {
    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let probe = Probe::new(&trace);
    let (engine, _) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Trusted { reuse: true },
        &trace,
        &probe,
    );
    assert_eq!(
        length(finish(&engine.submit(request(&engine, "BCAA")).unwrap()).1.unwrap()).cached_tokens,
        0
    );
    let before = calls(&trace.notes()).1;
    let guard = probe.arm(1);
    let extension = request(&engine, "BCAAD");
    let cancel = extension.cancel.clone();
    let pending = engine.submit(extension).unwrap();
    let guard_ticket = guard.pending();
    let staged = calls(&trace.notes()).1;
    assert!(staged.committed_tokens > before.committed_tokens, "model completed candidate rows");
    cancel.store(true, Ordering::Release);
    guard.release(Outcome::Success);
    assert_eq!(finish(&pending).1.unwrap().finish, Finish::Stop);
    let notes = trace.notes();
    assert!(
        notes
            .iter()
            .any(|n| matches!(n, Note::ProbeCompleted(id, ProbeOp::Sync) if *id == guard_ticket))
    );
    assert!(
        !notes.iter().any(|n| matches!(n, Note::Published(2))),
        "candidate published before final guard completed"
    );
    let (tokens, retry) = finish(&engine.submit(request(&engine, "BCAAD")).unwrap());
    assert_eq!(length(retry.unwrap()).cached_tokens, 4);
    let cold_trace = Arc::new(Trace::default());
    let (cold, _) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Untrusted,
        &cold_trace,
        &Probe::new(&cold_trace),
    );
    let (expected, result) = finish(&cold.submit(request(&cold, "BCAAD")).unwrap());
    assert_eq!(length(result.unwrap()).cached_tokens, 0);
    assert_eq!(tokens, expected);
    compare_sampled(&sampled_rows(&trace, 3), &sampled_rows(&cold_trace, 1));
}

#[test]
fn guarded_pool_pressure_retires_without_model_work_and_replays_cold() {
    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let probe = Probe::new(&trace);
    let (engine, _) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Trusted { reuse: true },
        &trace,
        &probe,
    );
    let (baseline, first) = finish(&engine.submit(request(&engine, "BCAA")).unwrap());
    assert_eq!(length(first.unwrap()).cached_tokens, 0);
    let before = calls(&trace.notes()).1;
    probe.set_reserved(LIMITS.primary as u64 + 1);
    let (empty, rejected) = finish(&engine.submit(request(&engine, "BCAA")).unwrap());
    assert!(empty.is_empty());
    assert!(matches!(rejected, Err(EngineError::PoolFull { .. })));
    let notes = trace.notes();
    assert_eq!(calls(&notes).1, before);
    assert_eq!(
        notes.iter().filter(|n| matches!(n, Note::ProbeCompleted(_, ProbeOp::Release))).count(),
        1,
        "pool refusal omitted the release operation"
    );
    probe.set_reserved(0);
    let (recovered, next) = finish(&engine.submit(request(&engine, "BCAA")).unwrap());
    assert_eq!(length(next.unwrap()).cached_tokens, 0);
    assert_eq!(recovered, baseline);
}

#[test]
fn wide_feed_forward_runtime_payload_fits_exactly_and_rejects_one_byte_less() {
    const FF: usize = 1024;
    let fixture = Fixture::with_ff(FF);
    let placement = split(SplitExecution::Concurrent);
    let planned = || {
        let mut plan = fixture.plan();
        plan.ctx = 2;
        plan
    };
    let plan = planned();
    let (need, _) = Reservation::admit(&plan, placement, LIMITS, false).unwrap();
    // Independently count the F32 output of the gate/up projection, both materialized
    // chunks, the SiLU result, and the product. All use FF elements except gate/up.
    let swiglu = (2 * FF + FF + FF + FF + FF) * std::mem::size_of::<f32>();
    assert!(need.scratch >= swiglu && need.primary >= need.primary_weights + swiglu);
    let trace = Arc::new(Trace::default());
    let probe = Probe::new(&trace);
    let short = Limits { primary: need.primary - 1, ..LIMITS };
    let error =
        load_flex(plan, placement, short, CacheScope::Untrusted, probe.guard(), trace.clone())
            .err()
            .expect("wide placement must refuse one byte below its reservation");
    assert!(error.to_string().contains("primary limit"));
    assert!(trace.notes().is_empty());

    let exact = Limits { primary: need.primary, ..LIMITS };
    let (engine, used) =
        load_flex(planned(), placement, exact, CacheScope::Untrusted, probe.guard(), trace.clone())
            .unwrap();
    assert_eq!(used.primary, exact.primary);
    assert!(!finish(&engine.submit(request(&engine, "B")).unwrap()).0.is_empty());
}

#[test]
fn bounded_queue_retains_only_the_admitted_short_prompt() {
    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let (engine, _) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Untrusted,
        &trace,
        &Probe::new(&trace),
    );
    let hold = trace.arm(Phase::Prefill);
    let active = engine.submit(request(&engine, "ABC")).unwrap();
    assert_eq!(hold.pending().0.attempt, 1);
    let mut short = request(&engine, "BA");
    let mut overallocated = Vec::with_capacity(1 << 18);
    overallocated.extend_from_slice(&short.prompt);
    assert!(overallocated.capacity() > 128);
    short.prompt = overallocated;
    let queued = engine.submit(short).unwrap();
    assert_eq!(engine.waiting_charges(), 1);
    hold.release(Outcome::Success);
    assert!(finish(&active).1.is_ok());
    assert!(finish(&queued).1.is_ok());
    assert_eq!(engine.waiting_charges(), 0);
    let accepted: Vec<_> = trace
        .notes()
        .into_iter()
        .filter_map(|n| match n {
            Note::QueuedPayload(len, capacity) => Some((len, capacity)),
            _ => None,
        })
        .collect();
    assert_eq!(accepted, [(3, 3), (2, 2)]);
}

#[test]
fn completed_parked_relays_keep_channel_quota_until_their_receiver_retires() {
    use std::sync::mpsc;

    const DOCUMENTED_CHANNEL_LIMIT: usize = 3;

    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let (engine, _) = fixture.engine(
        split(SplitExecution::Concurrent),
        CacheScope::Untrusted,
        &trace,
        &Probe::new(&trace),
    );
    std::thread::scope(|threads| {
        let mut parked = Vec::new();
        for ordinal in 1..=DOCUMENTED_CHANNEL_LIMIT {
            let (first, observed) = mpsc::sync_channel(1);
            let (release, held) = mpsc::sync_channel(1);
            let (done, finished) = mpsc::sync_channel(1);
            let engine = &engine;
            let thread = threads.spawn(move || {
                let mut initially = true;
                let result = engine.generate(request(engine, "BCAA"), &mut |token| {
                    if std::mem::take(&mut initially) {
                        first.try_send(token).unwrap();
                        return held.recv_timeout(TIMEOUT).is_ok();
                    }
                    true
                });
                done.try_send(result).unwrap();
            });
            observed.recv_timeout(TIMEOUT).expect("relay must receive its first token");
            await_channels(engine, |stats| stats.departed_senders == ordinal);
            assert_eq!(engine.channel_stats().live, ordinal);
            assert_eq!(engine.waiting_charges(), 0);
            parked.push((release, finished, thread));
        }

        let before = engine.channel_stats();
        let denied = engine
            .submit(request(&engine, "DCAA"))
            .err()
            .expect("a fourth channel must be refused while three completed relays are parked");
        assert!(denied.to_string().contains("event-channel quota"));
        assert_eq!(engine.channel_stats().allocated, before.allocated);
        assert_eq!(engine.channel_stats().live, DOCUMENTED_CHANNEL_LIMIT);
        assert_eq!(engine.waiting_charges(), 0);

        let (release, finished, thread) = parked.remove(0);
        release.try_send(()).unwrap();
        length(finished.recv_timeout(TIMEOUT).unwrap().unwrap());
        thread.join().unwrap();
        await_channels(&engine, |stats| stats.live == DOCUMENTED_CHANNEL_LIMIT - 1);

        let dropped = engine.submit(request(&engine, "DCAA")).unwrap();
        await_channels(&engine, |stats| stats.departed_senders == DOCUMENTED_CHANNEL_LIMIT + 1);
        assert_eq!(engine.channel_stats().live, DOCUMENTED_CHANNEL_LIMIT);
        drop(dropped);
        await_channels(&engine, |stats| stats.live == DOCUMENTED_CHANNEL_LIMIT - 1);

        let replacement = engine.submit(request(&engine, "DCAA")).unwrap();
        length(finish(&replacement).1.unwrap());
        drop(replacement);
        for (release, finished, thread) in parked {
            release.try_send(()).unwrap();
            length(finished.recv_timeout(TIMEOUT).unwrap().unwrap());
            thread.join().unwrap();
        }
        await_channels(&engine, |stats| stats.live == 0);
        assert_eq!(engine.channel_stats().allocated, DOCUMENTED_CHANNEL_LIMIT + 2);
    });
}

#[test]
fn dropping_receiver_leaves_running_sender_charged_until_cancellation_retires() {
    let fixture = Fixture::new();
    let trace = Arc::new(Trace::default());
    let (engine, _) = fixture.engine(
        split(SplitExecution::Serial),
        CacheScope::Trusted { reuse: true },
        &trace,
        &Probe::new(&trace),
    );
    let hold = trace.arm(Phase::Prefill);
    let request_to_cancel = request(&engine, "BCAA");
    let cancel = request_to_cancel.cancel.clone();
    let events = engine.submit(request_to_cancel).unwrap();
    assert_eq!(hold.pending().0.attempt, 1);
    drop(events);
    assert_eq!(engine.channel_stats().live, 1);
    assert_eq!(engine.channel_stats().departed_senders, 0);
    cancel.store(true, Ordering::Release);
    hold.release(Outcome::Success);
    await_channels(&engine, |s| s.live == 0 && s.departed_senders == 1);
    assert!(!trace.notes().iter().any(|n| matches!(n, Note::Published(1))));
    let replacement = engine.submit(request(&engine, "BCAA")).unwrap();
    length(finish(&replacement).1.unwrap());
    drop(replacement);
    await_channels(&engine, |s| s.live == 0);
}

#[test]
fn deque_growth_snapshot_and_gather_overlap_fit_the_exact_host_limit() {
    use std::collections::VecDeque;
    use std::mem::{MaybeUninit, size_of};

    use burn::tensor::Tensor;
    use cursus_model::looped::{CachedToken, KvRow};

    const BEFORE_GROWTH: usize = 1024;
    const CONTEXT: usize = BEFORE_GROWTH + 2;
    const EXECUTED_DEPTHS: usize = 2;
    const GEOMETRY_LIMITS: Limits = Limits { host_live: 64 << 20, ..LIMITS };

    // Observe the standard collection's actual capacity using the actual row layout.
    // The deque contains uninitialized placeholders, so this measurement never
    // fabricates a tensor or a CachedToken.
    let mut growing = VecDeque::<MaybeUninit<CachedToken>>::new();
    for _ in 0..BEFORE_GROWTH {
        growing.push_back(MaybeUninit::uninit());
    }
    let before = growing.capacity();
    growing.push_back(MaybeUninit::uninit());
    let after = growing.capacity();
    assert!(after > before && after > growing.len());
    let grown_backings = before + after;
    let middle = growing.len() * EXECUTED_DEPTHS * size_of::<KvRow>();

    // A restored snapshot can have an exact non-power-of-two backing, unlike the
    // geometric sequence of a cold deque. Filling it and growing once witnesses both.
    let mut restored = VecDeque::<MaybeUninit<CachedToken>>::with_capacity(BEFORE_GROWTH + 1);
    restored.extend(std::iter::repeat_with(MaybeUninit::uninit).take(BEFORE_GROWTH + 1));
    let snapshot_slots = restored.capacity();
    restored.push_back(MaybeUninit::uninit());
    assert!(restored.capacity() > BEFORE_GROWTH * 2);
    let restored_backings = restored.capacity() + snapshot_slots;

    let fixture = Fixture::full_window();
    let placement = split(SplitExecution::Concurrent);
    let plan = || {
        let mut plan = fixture.plan();
        plan.ctx = CONTEXT;
        plan
    };
    for (scope, backing_slots, snapshot_count) in [
        (CacheScope::Untrusted, grown_backings, 0),
        (CacheScope::Trusted { reuse: true }, restored_backings, 4),
    ] {
        let (needed, _) =
            Reservation::admit(&plan(), placement, GEOMETRY_LIMITS, scope.can_reuse()).unwrap();
        let cache_floor = (backing_slots + snapshot_slots * snapshot_count)
            * size_of::<CachedToken>()
            + middle * (snapshot_count + 1);
        let gather_floor = CONTEXT * (2 * size_of::<Tensor<4>>() + size_of::<i32>());
        assert!(needed.cache_descriptors >= cache_floor);
        assert!(needed.gather_descriptors >= gather_floor);
        assert!(needed.host_live >= cache_floor + gather_floor);

        let trace = Arc::new(Trace::default());
        let probe = Probe::new(&trace);
        let denied = Limits { host_live: needed.host_live - 1, ..GEOMETRY_LIMITS };
        let error = load_flex(plan(), placement, denied, scope, probe.guard(), trace.clone())
            .err()
            .expect("one byte less must be refused before checkpoint placement");
        assert!(error.to_string().contains("host runtime limit"));
        assert!(trace.notes().is_empty());
        let exact = Limits { host_live: needed.host_live, ..GEOMETRY_LIMITS };
        let (engine, used) =
            load_flex(plan(), placement, exact, scope, probe.guard(), trace.clone()).unwrap();
        assert_eq!(used.host_live, exact.host_live);
        length(finish(&engine.submit(request(&engine, "BCAA")).unwrap()).1.unwrap());
    }
}
