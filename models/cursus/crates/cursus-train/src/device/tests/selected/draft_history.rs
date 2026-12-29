use std::{fs, path::Path};

use cursus_model::draft::DraftConfig;
use serde_json::{Value, json};

use super::{Case, Fault, connect, draft::TRAIN, no_cost};
use crate::{
    Error,
    admission::Purpose,
    arms::{DraftTrainingWork, MAX_STRATUM_BYTES, SelectedWork},
    checkpoint::{DraftCheckpoint, ExpectedFrame, LockedJournal, dense_restores_for_test},
    ledger::evidence::SelectedAttemptLog,
    manifest::{Partition, sha256},
    optional::draft::TrainConfig,
    state::{AttemptRecord, Observation, ObservationPhase, Operation, SampleUse, StopReason},
    trainer::TestFault,
};

const SMALL: TrainConfig = TrainConfig { head: DraftConfig { vocab: 16, ..TRAIN.head }, ..TRAIN };
const ROW_ERROR: &str = "attempt sequence, counters or outcome differ";

mod invariants;

#[test]
fn draft_resume_rechecks_live_after_head_restore() {
    let case = Case::small_draft(SMALL);
    let dir = tempfile::tempdir().unwrap();
    let (denied_path, approved_path) = (dir.path().join("withdrawn"), dir.path().join("approved"));
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    for path in [&denied_path, &approved_path] {
        let fit = connect(&case.issuer()).unwrap();
        let mut trainer = case.launch(&auth, &fit, path, false).unwrap();
        let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
    }

    let before = dense_restores_for_test();
    let committed = fs::read(&denied_path).unwrap();
    let denied = case.issuer();
    // Model, initial restore entry, head lock, head momentum and head tensors.
    denied.fault(Fault::WithdrawAfterAllocations(5));
    let fit = connect(&denied).unwrap();
    assert!(matches!(
        case.launch(&auth, &fit, &denied_path, true),
        Err(Error::Admission("independent fit approval was withdrawn"))
    ));
    let surveys = denied.surveys();
    assert_eq!(boundary_count(&surveys, "allocation"), 6);
    assert_eq!(surveys.last(), Some(&json!("allocation")));
    assert!(!surveys.contains(&json!("publication")));
    assert_eq!(dense_restores_for_test(), before);
    assert_eq!(fs::read(&denied_path).unwrap(), committed);

    let approved = case.issuer();
    let fit = connect(&approved).unwrap();
    let trainer = case.launch(&auth, &fit, &approved_path, true).unwrap();
    assert_eq!(trainer.state().step, 1);
    let surveys = approved.surveys();
    assert_eq!(boundary_count(&surveys, "allocation"), 6);
    assert!(surveys.contains(&json!("publication")));
    assert_eq!(dense_restores_for_test(), before + 1);
    let denied_log =
        SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &denied_path).unwrap();
    let refused = denied_log.records().last().unwrap();
    assert_eq!(
        (refused.operation, refused.reason),
        (Operation::Resume, Some(StopReason::Admission))
    );
}

#[test]
fn draft_history_accepts_charged_late_refusal_and_retries() {
    let case = Case::small_draft(SMALL);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("late");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();
    let before = trainer.state().clone();
    let committed = fs::read(&path).unwrap();
    trainer.fault = Some(TestFault::StageIo);
    assert!(matches!(
        trainer.step(&auth, &staged, &mut no_cost),
        Err(Error::Stop(StopReason::Checkpoint))
    ));
    let refused = trainer.attempts().last().unwrap().clone();
    let draft = trainer.draft_training(refused.sequence).copied().unwrap();
    assert!(!refused.commits_step());
    assert!(draft.prepared_update);
    assert!(refused.work.macs() > draft.target_replay_macs && draft.target_replay_macs > 0);
    assert!(refused.cost.work_macs >= refused.work.macs());
    assert_eq!(trainer.state(), &before);
    assert_eq!(fs::read(&path).unwrap(), committed);
    drop(staged);
    drop(trainer);

    let fit = connect(&case.issuer()).unwrap();
    let history = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
    assert_eq!(history.records().last(), Some(&refused));
    assert_eq!(history.draft_training(refused.sequence), Some(&draft));
    let selected = case.selected_plan();
    let original = LockedJournal::open(&path, &selected, case.arm, case.shape, ExpectedFrame::Any)
        .unwrap()
        .journal;
    let mut forged = original.clone();
    forged.edit_attempt_for_test(refused.sequence, |record| {
        record.cost.reserved_write_bytes = crate::operation::write_reservation(0).unwrap() + 1;
    });
    forged.save_for_test(&path, None).unwrap();
    assert_history_refuses(&case, &path, ROW_ERROR);
    original.save_for_test(&path, None).unwrap();
    let mut resumed = case.launch(&auth, &fit, &path, true).unwrap();
    assert_eq!(resumed.state(), &before);
    let staged = case.stage(&mut resumed, &auth, Purpose::Train).unwrap();
    resumed.step(&auth, &staged, &mut no_cost).unwrap();
    let retry = resumed.attempts().last().unwrap();
    assert_eq!(retry.samples, refused.samples);
    assert!(retry.commits_step());
    assert_eq!(
        DraftCheckpoint::read(&path).unwrap().header.selected.as_ref().unwrap().active_steps,
        2
    );
}

#[test]
fn draft_history_rejects_impossible_document_phases() {
    for (name, polls) in [("replay-only", 6), ("head-forward", 7), ("head-backward", 8)] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        let case = Case::small_draft(SMALL);
        let grants = [case.grant()];
        let auth = case.authority(&grants);
        let issuer = case.issuer();
        let fit = connect(&issuer).unwrap();
        let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
        let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
        let committed = fs::read(&path).unwrap();
        let mut live_polls = 0;
        assert!(matches!(
            trainer.step(&auth, &staged, &mut |phase| {
                if phase == ObservationPhase::Live {
                    live_polls += 1;
                    if live_polls == polls {
                        issuer.fault(Fault::Withdrawn);
                    }
                }
                no_cost(phase)
            }),
            Err(Error::Admission("independent fit approval was withdrawn"))
        ));
        let sequence = trainer.attempts().last().unwrap().sequence;
        let receipt = *trainer.draft_training(sequence).unwrap();
        assert!(receipt.target_replay_macs > 0);
        assert_eq!(receipt.head_scores > 0, polls >= 7);
        assert_eq!(receipt.head_backward_bound > 0, polls >= 8);
        assert_eq!(fs::read(&path).unwrap(), committed);

        let selected = case.selected_plan();
        let locked =
            LockedJournal::open(&path, &selected, case.arm, case.shape, ExpectedFrame::Any)
                .unwrap();
        let baseline = locked.journal.clone();
        drop(locked);
        let fit = connect(&case.issuer()).unwrap();
        let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
        assert_eq!(log.draft_training(sequence), Some(&receipt));

        let mut forged = baseline.clone();
        forged.remove_draft_for_test(sequence);
        forged.edit_attempt_for_test(sequence, |record| record.selected_work = None);
        forged.save_for_test(&path, None).unwrap();
        assert_history_refuses(&case, &path, ROW_ERROR);
        if polls == 6 {
            // Keep the genuine dense and replay charges and change only the operation
            // tag and its side entry. Zero scored labels cannot turn this into staging.
            let mut relabelled = baseline.clone();
            relabelled.remove_draft_for_test(sequence);
            relabelled
                .edit_attempt_for_test(sequence, |record| record.operation = Operation::Stage);
            relabelled.save_for_test(&path, None).unwrap();
            assert_history_refuses(&case, &path, ROW_ERROR);
            continue;
        }
        for edit in [
            (|work: &mut DraftTrainingWork| work.head_starts = 0) as fn(&mut DraftTrainingWork),
            |work| work.head_forward_macs = 0,
            |work| work.head_backward_bound += 1,
            |work| work.prepared_update = true,
        ] {
            let mut forged = baseline.clone();
            forged.edit_draft_for_test(sequence, edit);
            forged.save_for_test(&path, None).unwrap();
            assert_history_refuses(&case, &path, ROW_ERROR);
        }
    }
}

#[test]
fn draft_history_checks_failed_sample_prefix_without_advancing() {
    let case = Case::small_draft_batches(SMALL, 2);
    let dir = tempfile::tempdir().unwrap();
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    for prefix in [1, 3] {
        let path = dir.path().join(prefix.to_string());
        let issuer = case.issuer();
        let fit = connect(&issuer).unwrap();
        let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
        let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
        let ordinary_per_batch = trainer.attempts().last().unwrap().work.target_tokens / 2;
        let samples_already_read = boundary_count(&issuer.surveys(), "sample");
        issuer.fault(Fault::WithdrawAfterSamples(samples_already_read + prefix));
        assert!(matches!(
            trainer.step(&auth, &staged, &mut no_cost),
            Err(Error::Admission("independent fit approval was withdrawn"))
        ));
        let refused = trainer.attempts().last().unwrap().clone();
        assert_eq!(refused.samples.len(), prefix);
        assert_eq!(refused.work.target_tokens, if prefix == 1 { 0 } else { ordinary_per_batch });
        assert_eq!(trainer.draft_training(refused.sequence).is_some(), prefix == 3);
        let before = trainer.state().clone();
        drop(staged);
        drop(trainer);

        let selected = case.selected_plan();
        let locked =
            LockedJournal::open(&path, &selected, case.arm, case.shape, ExpectedFrame::Any)
                .unwrap();
        let baseline = locked.journal.clone();
        drop(locked);
        for edit in [(|sample: &mut SampleUse| sample.draw ^= 1) as fn(&mut SampleUse), |sample| {
            sample.tokens -= 1
        }] {
            let mut forged = baseline.clone();
            forged.edit_attempt_for_test(refused.sequence, |record| {
                edit(&mut record.samples[prefix - 1]);
            });
            forged.save_for_test(&path, None).unwrap();
            assert_history_refuses(&case, &path, ROW_ERROR);
        }
        baseline.save_for_test(&path, None).unwrap();

        let fit = connect(&case.issuer()).unwrap();
        let history =
            SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
        assert_eq!(history.records().last(), Some(&refused));
        let mut resumed = case.launch(&auth, &fit, &path, true).unwrap();
        assert_eq!(resumed.state(), &before);
        let staged = case.stage(&mut resumed, &auth, Purpose::Train).unwrap();
        resumed.step(&auth, &staged, &mut no_cost).unwrap();
        let samples = &resumed.attempts().last().unwrap().samples;
        assert_eq!(samples.len(), 4);
        assert_eq!(samples[..prefix], refused.samples);
    }
}

#[test]
fn draft_history_checks_loss_off_extent_and_ordinary_denominator() {
    let case = Case::small_draft(SMALL).with_draft(None);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loss-off");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();

    let selected = case.selected_plan();
    let locked =
        LockedJournal::open(&path, &selected, case.arm, case.shape, ExpectedFrame::Any).unwrap();
    let baseline = locked.journal.clone();
    drop(locked);
    let history = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
    let row = history.records().last().unwrap();
    assert!(row.commits_step());
    assert!(row.work.target_tokens > 0);
    assert_eq!(history.draft_training(row.sequence), Some(&DraftTrainingWork::default()));
    for edit in [
        (|record: &mut AttemptRecord| record.samples[0].tokens -= 1) as fn(&mut AttemptRecord),
        |record| record.work.target_tokens -= 1,
    ] {
        let mut forged = baseline.clone();
        forged.edit_attempt_for_test(row.sequence, edit);
        forged.save_for_test(&path, None).unwrap();
        assert_history_refuses(&case, &path, ROW_ERROR);
    }
}

#[test]
fn draft_history_requires_exact_committed_head_count() {
    let case = Case::small_draft(SMALL);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("counter");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    for _ in 0..2 {
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
    }
    let selected = case.selected_plan();
    let locked =
        LockedJournal::open(&path, &selected, case.arm, case.shape, ExpectedFrame::Any).unwrap();
    let baseline = locked.journal.clone();
    drop(locked);
    let history = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
    assert_eq!(history.records().iter().filter(|row| row.commits_step()).count(), 2);
    let digest = lower_frame_head_count(&path);
    let frame = DraftCheckpoint::read(&path).unwrap();
    assert_eq!(frame.header.state.step, 2);
    assert_eq!(frame.header.selected.as_ref().unwrap().active_steps, 1);
    baseline.save_for_test(&path, Some(digest)).unwrap();
    assert_history_refuses(
        &case,
        &path,
        "history does not reconcile with the committed optimizer boundary",
    );
}

#[test]
fn selected_draft_bounds_escaped_task_labels_before_effects() {
    let dir = tempfile::tempdir().unwrap();
    let label = "\0".repeat(MAX_STRATUM_BYTES);
    let oversized = format!("{label}x");
    for (name, training) in [("enabled", Some(SMALL)), ("loss-off", None)] {
        let case = Case::small_draft_task(training, &label);
        let approved = dir.path().join(name);
        let grants = [case.grant()];
        let auth = case.authority(&grants);
        let fit = connect(&case.issuer()).unwrap();
        let mut trainer = case.launch(&auth, &fit, &approved, false).unwrap();
        let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
        let log =
            SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &approved).unwrap();
        let row = log.records().last().unwrap();
        assert!(row.commits_step());
        assert_eq!(row.selected_work.as_ref().unwrap().stratum, label);

        let case = Case::small_draft_task(training, &oversized);
        let denied = dir.path().join(format!("{name}-too-long"));
        let grants = [case.grant()];
        let auth = case.authority(&grants);
        let issuer = case.issuer();
        let fit = connect(&issuer).unwrap();
        let expected = "arm stratum exceeds the label bound";
        for resume in [false, true] {
            assert!(matches!(
                case.launch(&auth, &fit, &denied, resume),
                Err(Error::Admission(message)) if message == expected
            ));
        }
        assert!(matches!(
            SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &denied),
            Err(Error::Admission(message)) if message == expected
        ));
        assert!(issuer.surveys().is_empty());
        assert!(!denied.exists());
        assert!(!denied.with_extension("attempts.json").exists());
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EvaluationStop {
    BeforeSample,
    AfterSample,
    BeforeForward,
    AfterForward,
    Complete,
}

#[test]
fn draft_history_requires_operation_shaped_evaluation_evidence() {
    use EvaluationStop::{AfterForward, AfterSample, BeforeForward, BeforeSample, Complete};

    let dir = tempfile::tempdir().unwrap();
    let case = Case::small_draft(SMALL);
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    for stop in [BeforeSample, AfterSample, BeforeForward, AfterForward, Complete] {
        let path = dir.path().join(format!("{stop:?}"));
        run_evaluation_case(&case, &path, stop);
        let fit = connect(&case.issuer()).unwrap();
        let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
        let row = log.records().last().unwrap();
        assert_eq!(row.operation, Operation::Evaluate);
        assert_eq!(
            log.records()
                .iter()
                .filter(|r| r.operation == Operation::Stage
                    && r.reason.is_none()
                    && r.cost.staged_bytes > 0)
                .count(),
            2,
        );
        match stop {
            BeforeSample => assert!(row.samples.is_empty() && row.prefill_tokens.is_none()),
            AfterSample => assert!(row.samples.len() == 1 && row.prefill_tokens.is_none()),
            BeforeForward => assert!(row.prefill_tokens.is_some() && row.work.forward_macs == 0),
            AfterForward => assert!(
                row.prefill_tokens.is_some()
                    && row.work.forward_macs > 0
                    && row.evaluation_tokens.is_none()
            ),
            Complete => assert_eq!(row.evaluation_tokens, Some(3)),
        }

        let selected = case.selected_plan();
        let locked =
            LockedJournal::open(&path, &selected, case.arm, case.shape, ExpectedFrame::Any)
                .unwrap();
        let baseline = locked.journal.clone();
        drop(locked);
        if matches!(stop, AfterForward | Complete) {
            let stage = log.records().iter().find(|r| r.operation == Operation::Stage).unwrap();
            let mut forged = baseline.clone();
            forged.edit_attempt_for_test(stage.sequence, |record| {
                record.selected_work = Some(SelectedWork::new(case.plan.run().trial.task.clone()));
            });
            forged.save_for_test(&path, None).unwrap();
            assert_history_refuses(&case, &path, ROW_ERROR);

            for edit in [
                (|record: &mut AttemptRecord| record.samples[0].draw = 1) as fn(&mut AttemptRecord),
                |record| record.samples[0].tokens -= 1,
                |record| record.prefill_tokens = None,
                |record| {
                    record.work.forward_macs += 1;
                    record.cost.work_macs += 1;
                },
            ] {
                let mut forged = baseline.clone();
                forged.edit_attempt_for_test(row.sequence, edit);
                forged.save_for_test(&path, None).unwrap();
                assert_history_refuses(&case, &path, ROW_ERROR);
            }
            baseline.save_for_test(&path, None).unwrap();
        }
        let resumed = case.launch(&auth, &fit, &path, true).unwrap();
        assert_eq!(resumed.state().step, 1);
    }
}

fn run_evaluation_case(case: &Case, path: &Path, stop: EvaluationStop) {
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let issuer = case.issuer();
    let fit = connect(&issuer).unwrap();
    let mut trainer = case.launch(&auth, &fit, path, false).unwrap();
    let train = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &train, &mut no_cost).unwrap();
    let development = case.stage(&mut trainer, &auth, Purpose::Evaluate).unwrap();
    let shard = case
        .plan
        .input()
        .token_shards
        .iter()
        .position(|shard| shard.partition == Partition::Development)
        .unwrap();
    let poll_limit = match stop {
        EvaluationStop::BeforeSample => Some(1),
        EvaluationStop::AfterSample => {
            let prior = boundary_count(&issuer.surveys(), "sample");
            issuer.fault(Fault::WithdrawAfterSamples(prior + 1));
            None
        }
        EvaluationStop::BeforeForward => Some(2),
        EvaluationStop::AfterForward => Some(4),
        EvaluationStop::Complete => None,
    };
    let mut polls = 0;
    let decoded = trainer.evaluate(&auth, &development, shard, 3, None, &mut |phase| {
        if phase == ObservationPhase::Live {
            polls += 1;
            if poll_limit == Some(polls) {
                return Ok(Observation {
                    stop: Some(StopReason::Cancelled),
                    ..Observation::default()
                });
            }
        }
        no_cost(phase)
    });
    match stop {
        EvaluationStop::Complete => assert_eq!(decoded.unwrap().generated.len(), 3),
        EvaluationStop::AfterSample => assert!(matches!(decoded, Err(Error::Admission(_)))),
        _ => assert!(matches!(decoded, Err(Error::Stop(StopReason::Cancelled)))),
    }
}

fn boundary_count(surveys: &[Value], kind: &str) -> usize {
    surveys.iter().filter(|event| event.as_str() == Some(kind)).count()
}

fn assert_history_refuses(case: &Case, path: &Path, expected: &str) {
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let issuer = case.issuer();
    let fit = connect(&issuer).unwrap();
    assert!(matches!(
        SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, path),
        Err(Error::Journal(reason)) if reason == expected
    ));
    assert!(matches!(
        case.launch(&auth, &fit, path, true),
        Err(Error::Journal(reason)) if reason == expected
    ));
    assert!(!issuer.surveys().contains(&json!("allocation")));
}

fn lower_frame_head_count(path: &Path) -> String {
    rewrite_draft_frame(path, |header, draft, _| {
        assert_eq!(draft["updates"], 2);
        draft["updates"] = json!(1);
        header["header"]["selected"]["active_steps"] = json!(1);
    })
}

fn rewrite_draft_frame(
    path: &Path,
    edit: impl FnOnce(&mut Value, &mut Value, &mut Vec<u8>),
) -> String {
    let saved = fs::read(path).unwrap();
    let footer = saved.len() - 40;
    let header_len = u64::from_le_bytes(saved[footer..footer + 8].try_into().unwrap()) as usize;
    let header_start = footer - header_len;
    let mut header: Value = serde_json::from_slice(&saved[header_start..footer]).unwrap();
    let body_len = header["draft"]["bytes"].as_u64().unwrap() as usize;
    let body_start = header_start - body_len;
    let body = &saved[body_start..header_start];
    let split = body.iter().position(|&byte| byte == b'\n').unwrap();
    let mut draft_header: Value = serde_json::from_slice(&body[..split]).unwrap();
    let mut payload = body[split + 1..body.len() - 32].to_vec();
    edit(&mut header, &mut draft_header, &mut payload);
    let mut draft = serde_json::to_vec(&draft_header).unwrap();
    draft.push(b'\n');
    draft.extend(payload);
    let checksum = sha256(&draft);
    draft.extend_from_slice(&hex::decode(checksum).unwrap());
    header["draft"]["bytes"] = json!(draft.len());
    header["draft"]["sha256"] = json!(sha256(&draft));
    let header = serde_json::to_vec(&header).unwrap();

    let mut frame = saved[..body_start].to_vec();
    frame.extend_from_slice(&draft);
    frame.extend_from_slice(&header);
    frame.extend_from_slice(&(header.len() as u64).to_le_bytes());
    let checksum = sha256(&frame);
    frame.extend_from_slice(&hex::decode(&checksum).unwrap());
    fs::write(path, frame).unwrap();
    checksum
}
