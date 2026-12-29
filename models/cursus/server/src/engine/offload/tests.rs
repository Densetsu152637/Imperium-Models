mod fixture;
mod terminal;

use cursus_model::looped::offload::SplitExecution;
use serde_json::Value;

use super::*;
use crate::engine::Finish;
use crate::testing::BYTE_TOKENIZER_SIZE;
use fixture::*;

fn calls(notes: &[Note]) -> (Vec<(Step, Vec<f32>)>, OffloadStats) {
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
    let mut baseline: Option<(String, Vec<(Step, Vec<f32>)>)> = None;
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
        http.idle().await;
        assert_eq!(http.state.models()[0].served(), 2);
        http.close().await;
        assert!(
            trace.await_note(TIMEOUT, |note| matches!(note, Note::Retired(Disposition::Dropped)))
        );

        let notes = trace.notes();
        let (rows, stats) = calls(&notes);
        assert_eq!(rows.len(), 8);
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
    let a = Arc::new(Trace::default());
    let b = Arc::new(Trace::default());
    let c = Arc::new(Trace::default());
    let (trusted, _) =
        fixture.engine(placement, CacheScope::Trusted { reuse: true }, &a, &Probe::new(&a));
    let (fresh, _) =
        fixture.engine(placement, CacheScope::Trusted { reuse: false }, &b, &Probe::new(&b));
    let (untrusted, _) = fixture.engine(placement, CacheScope::Untrusted, &c, &Probe::new(&c));

    for (prompt, cached) in [("BCAA", 0), ("BCAA", 4), ("BCAAD", 4), ("DD", 0), ("BCAA", 0)] {
        let (tokens, stats) = finish(&trusted.submit(request(&trusted, prompt)).unwrap());
        assert_eq!(length(stats.unwrap()).cached_tokens, cached);
        for control in [&fresh, &untrusted] {
            let (comparison, stats) = finish(&control.submit(request(control, prompt)).unwrap());
            assert_eq!(length(stats.unwrap()).cached_tokens, 0);
            assert_eq!(tokens, comparison, "{prompt}");
        }
    }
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
    let notes = trace.notes();
    assert_eq!(
        notes.iter().filter(|n| matches!(n, Note::ProbeEntered(_, ProbeOp::Sync))).count(),
        3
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
    for (phase, text, fail, expected_cache) in [
        (Phase::Prefill, "BCAAD", false, 4),
        (Phase::Decode, "BCAAD", false, 5),
        (Phase::Decode, "BCAAD", true, 5),
    ] {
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
        let after = trace.notes();
        assert_eq!(calls(&after).1, before);
        assert!(
            !after
                .iter()
                .any(|n| matches!(n, Note::Published(attempt) if *attempt == step.attempt))
        );
        let (_, retry) = finish(&engine.submit(request(&engine, text)).unwrap());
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
    let response = http.chat(true).await.error_for_status().unwrap();
    let (step, cancelled) = hold.pending();
    assert!(!cancelled);
    assert_eq!(http.state.models()[0].processing(), 1);
    drop(response);
    hold.release(Outcome::AwaitCancel);

    assert!(trace.await_note(TIMEOUT, |n| matches!(
        n, Note::Completed(s, None, stats) if *s == step && stats.committed_tokens == 0
    )));
    http.idle().await;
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
    assert!(!notes.iter().any(|n| matches!(n, Note::Published(2))));
    let retry = finish(&engine.submit(request(&engine, "BCAAD")).unwrap()).1.unwrap();
    assert_eq!(length(retry).cached_tokens, 4);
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
        1
    );
    probe.set_reserved(0);
    let (recovered, next) = finish(&engine.submit(request(&engine, "BCAA")).unwrap());
    assert_eq!(length(next.unwrap()).cached_tokens, 0);
    assert_eq!(recovered, baseline);
}
