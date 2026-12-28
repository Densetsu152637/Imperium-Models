use std::{fs, io::Cursor, path::Path};

use serde_json::{Value, json};

use super::{
    Case, Error, ExpectedFrame, LockedJournal, Observation, ObservationPhase, Operation, Purpose,
    ROW_ERROR, SMALL, SelectedAttemptLog, StopReason, assert_history_refuses, connect, no_cost,
    rewrite_draft_frame,
};
use crate::{checkpoint::DraftCheckpoint, manifest::Partition, operation::write_reservation};

#[test]
fn draft_history_checks_recurrent_momentum_at_both_readers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recurrent");
    let case = Case::small_draft(SMALL);
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let train = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &train, &mut no_cost).unwrap();
    let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
    let work = log.draft_training(log.records().last().unwrap().sequence).unwrap();
    assert!(work.head_scores > work.head_starts);

    let original = fs::read(&path).unwrap();
    let history = snapshot(&case, &path);
    let digest = rewrite_draft_frame(&path, |_, draft, body| {
        let names = draft["momentum"].as_array_mut().unwrap();
        assert_eq!(
            names.iter().map(|name| name.as_str().unwrap()).collect::<Vec<_>>(),
            ["input.weight", "output.weight", "recurrent.weight", "token.weight"],
        );
        names.truncate(2);
        let width = SMALL.head.state_width;
        let removed = (width * width + SMALL.head.vocab * width) * 4;
        body.truncate(body.len() - removed);
    });
    history.save_for_test(&path, Some(digest)).unwrap();
    assert_history_refuses(
        &case,
        &path,
        "history does not reconcile with the committed optimizer boundary",
    );

    for edit in [
        (|header: &mut Value| header["__metadata__"] = json!({"invalid": 3})) as fn(&mut Value),
        |header| {
            *header = json!([
                header["__metadata__"],
                header["input.weight"],
                header["output.weight"],
                header["recurrent.weight"],
                header["token.weight"]
            ]);
        },
        |header| {
            let layout = &mut header["output.weight"];
            *layout = json!([layout["dtype"], layout["shape"], layout["data_offsets"]]);
        },
    ] {
        fs::write(&path, &original).unwrap();
        let digest = rewrite_draft_frame(&path, |_, draft, body| {
            edit_weight_directory(draft, body, edit);
        });
        history.save_for_test(&path, Some(digest)).unwrap();
        assert_invalid_frame(&case, &path, "invalid draft weight directory");
    }

    fs::write(&path, original).unwrap();
    history.save_for_test(&path, None).unwrap();
    let resumed = case.launch(&auth, &fit, &path, true).unwrap();
    assert_eq!(resumed.state().step, 1);
}

fn edit_weight_directory(draft: &mut Value, body: &mut Vec<u8>, edit: impl FnOnce(&mut Value)) {
    let old_end = draft["weights_bytes"].as_u64().unwrap() as usize;
    let old_size = u64::from_le_bytes(body[..8].try_into().unwrap()) as usize;
    let mut header = serde_json::from_slice(&body[8..8 + old_size]).unwrap();
    edit(&mut header);
    let mut header = serde_json::to_vec(&header).unwrap();
    let padded = header.len().next_multiple_of(8);
    header.resize(padded, b' ');
    let mut weights = (padded as u64).to_le_bytes().to_vec();
    weights.extend_from_slice(&header);
    weights.extend_from_slice(&body[8 + old_size..old_end]);
    draft["weights_bytes"] = json!(weights.len());
    weights.extend_from_slice(&body[old_end..]);
    *body = weights;
}

#[test]
fn draft_history_accepts_nonrecurrent_momentum() {
    let case = Case::small_draft(crate::optional::draft::TrainConfig { horizon: 1, ..SMALL });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("isolated");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();
    let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
    let work = log.draft_training(log.records().last().unwrap().sequence).unwrap();
    assert!(work.head_scores > 0);
    assert_eq!(work.head_scores, work.head_starts);
    let restored = case.launch(&auth, &fit, &path, true).unwrap();
    assert_eq!(restored.state(), trainer.state());
}

#[test]
fn draft_history_checks_each_committed_optimizer_extent() {
    for enabled in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("optimizer");
        let case = Case::small_draft(SMALL).with_draft(enabled.then_some(SMALL));
        let grants = [case.grant()];
        let auth = case.authority(&grants);
        let fit = connect(&case.issuer()).unwrap();
        let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
        let mask_values = trainer.memory_ledger().trainable_values;
        let head_values = if enabled { SMALL.head.parameter_count().unwrap() as u64 } else { 0 };
        let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
        for _ in 0..2 {
            trainer.step(&auth, &staged, &mut no_cost).unwrap();
        }
        let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
        let committed: Vec<_> = log.records().iter().filter(|row| row.commits_step()).collect();
        let [first, second] = committed.as_slice() else { panic!("expected two committed steps") };
        assert!(first.work.optimizer_states > 0);
        assert_eq!(first.work.optimizer_states, second.work.optimizer_states);
        let baseline = snapshot(&case, &path);
        let mut forged = baseline.clone();
        forged.edit_attempt_for_test(first.sequence, |row| row.work.optimizer_states -= 1);
        forged.edit_attempt_for_test(second.sequence, |row| row.work.optimizer_states += 1);
        forged.save_for_test(&path, None).unwrap();
        assert_history_refuses(&case, &path, ROW_ERROR);

        let impossible = mask_values - head_values + 1;
        forged = baseline.clone();
        forged.edit_attempt_for_test(second.sequence, |row| {
            row.work.changed_values = u128::from(impossible)
        });
        let total = first.work.changed_values + u128::from(impossible);
        let digest = rewrite_frame_header_for_test(&path, |header| {
            header["header"]["state"]["work"]["changed_values"] =
                json!(u64::try_from(total).unwrap());
        });
        forged.save_for_test(&path, Some(digest)).unwrap();
        assert_history_refuses(&case, &path, ROW_ERROR);
    }
}

#[test]
fn draft_history_checks_stage_prefix_and_exact_reservation() {
    let dir = tempfile::tempdir().unwrap();
    check_stage_prefix(&dir.path().join("stage"));
    check_export_reservation(&dir.path().join("export-state"), &dir.path().join("refused-export"));
}

fn check_stage_prefix(path: &Path) {
    let case = Case::small_draft(SMALL);
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, path, false).unwrap();
    let train = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &train, &mut no_cost).unwrap();
    let committed = trainer.state().clone();
    let checkpoint = fs::read(path).unwrap();
    drop(train);
    assert!(matches!(
        trainer.stage(&auth, Purpose::Train, |_, _| Ok(Cursor::new([2u8, 3])), &mut no_cost),
        Err(Error::Admission("staged object is shorter than its approved size"))
    ));
    let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, path).unwrap();
    let failed = log.records().last().unwrap();
    assert_eq!(
        (failed.operation, failed.cost.input_read_bytes, failed.cost.staged_bytes),
        (Operation::Stage, 2, 2)
    );

    let original = snapshot(&case, path);
    let mut forged = original.clone();
    forged.edit_attempt_for_test(failed.sequence, |row| row.cost.staged_bytes = 0);
    forged.save_for_test(path, None).unwrap();
    assert_history_refuses(&case, path, ROW_ERROR);
    original.save_for_test(path, None).unwrap();

    let journal_path = path.with_extension("attempts.json");
    let journal = fs::read(&journal_path).unwrap();
    assert!(matches!(
        case.launch(&auth, &fit, path, true),
        Err(Error::Admission("failed fit configuration is withheld"))
    ));
    assert_eq!(trainer.state(), &committed);
    assert_eq!(fs::read(path).unwrap(), checkpoint);
    assert_eq!(fs::read(journal_path).unwrap(), journal);
}

fn check_export_reservation(path: &Path, export: &Path) {
    let case = Case::small_draft(SMALL);
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let start_fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &start_fit, path, false).unwrap();
    let train = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &train, &mut no_cost).unwrap();
    let committed = trainer.state().clone();
    let checkpoint = fs::read(path).unwrap();
    drop(train);
    drop(trainer);

    let fit = connect(&case.issuer()).unwrap();
    let mut resumed = case.launch(&auth, &fit, path, true).unwrap();
    assert_eq!(resumed.state(), &committed);
    let reservation = write_reservation(resumed.memory_ledger().save).unwrap();
    assert!(matches!(
        resumed.export_weights(&auth, export, &mut stop_on_live),
        Err(Error::Stop(StopReason::Cancelled))
    ));
    let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, path).unwrap();
    let failed = log.records().last().unwrap();
    assert_eq!((failed.operation, failed.reason), (Operation::Export, Some(StopReason::Cancelled)));
    assert_eq!(failed.cost.reserved_write_bytes, reservation);
    assert!(failed.cost.write_debit_bytes >= reservation);
    assert!(reservation > write_reservation(0).unwrap() + 1);
    assert_eq!(resumed.state(), &committed);
    assert_eq!(fs::read(path).unwrap(), checkpoint);

    let mut forged = snapshot(&case, path);
    forged.edit_attempt_for_test(failed.sequence, |row| {
        row.cost.reserved_write_bytes = write_reservation(0).unwrap() + 1;
    });
    forged.save_for_test(path, None).unwrap();
    assert_history_refuses(&case, path, ROW_ERROR);
    assert!(!export.exists());
}

#[test]
fn draft_history_preserves_interleaved_sessions_and_requires_staged_leases() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("overlap");
    let case = Case::small_draft(SMALL);
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut earlier = case.launch(&auth, &fit, &path, false).unwrap();
    let staged = case.stage(&mut earlier, &auth, Purpose::Train).unwrap();
    earlier.step(&auth, &staged, &mut no_cost).unwrap();
    let other_fit = connect(&case.issuer()).unwrap();
    let mut later = case.launch(&auth, &other_fit, &path, true).unwrap();
    let development = case.stage(&mut later, &auth, Purpose::Evaluate).unwrap();
    assert!(matches!(
        earlier.checkpoint(&auth, &mut stop_on_live),
        Err(Error::Stop(StopReason::Cancelled))
    ));
    let shard = case
        .plan
        .run()
        .shards
        .iter()
        .position(|row| row.partition == Partition::Development)
        .unwrap();
    assert_eq!(
        later.evaluate(&auth, &development, shard, 1, None, &mut no_cost).unwrap().generated.len(),
        1
    );
    let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
    assert_eq!(log.records().last().unwrap().operation, Operation::Evaluate);
    let baseline = snapshot(&case, &path);
    for operation in [Operation::Start, Operation::Resume, Operation::Stage] {
        let row = log.records().iter().rev().find(|row| row.operation == operation).unwrap();
        let mut forged = baseline.clone();
        forged.edit_attempt_for_test(row.sequence, |row| {
            row.operation = Operation::Capture;
            row.cost.staged_bytes = 0;
            row.cost.input_read_bytes = 0;
        });
        forged.save_for_test(&path, None).unwrap();
        assert_history_refuses(&case, &path, ROW_ERROR);
    }
}

#[test]
fn draft_history_refuses_steps_past_the_approved_schedule() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("schedule");
    let case = Case::small_draft(SMALL);
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    for _ in 0..case.plan.run().schedule.steps {
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
    }
    assert!(matches!(
        trainer.step(&auth, &staged, &mut no_cost),
        Err(Error::Stop(StopReason::ScheduleComplete))
    ));
    assert!(matches!(
        trainer.checkpoint(&auth, &mut stop_on_live),
        Err(Error::Stop(StopReason::Cancelled))
    ));
    let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
    let capture = log.records().last().unwrap();
    assert_eq!(capture.operation, Operation::Capture);
    let reservation = write_reservation(trainer.memory_ledger().save).unwrap();
    let mut forged = snapshot(&case, &path);
    forged.edit_attempt_for_test(capture.sequence, |row| {
        row.operation = Operation::Step;
        row.work.skipped_steps = 1;
        row.cost.reserved_write_bytes = reservation;
        row.cost.write_debit_bytes = row.cost.write_debit_bytes.max(reservation);
    });
    forged.save_for_test(&path, None).unwrap();
    assert_history_refuses(&case, &path, ROW_ERROR);
}

#[test]
fn selected_draft_refuses_supervised_pad_in_both_treatments() {
    let dir = tempfile::tempdir().unwrap();
    for training in [Some(SMALL), None] {
        let path = dir.path().join(if training.is_some() { "enabled" } else { "loss-off" });
        let case = Case::small_padded_draft(training);
        let grants = [case.grant()];
        let auth = case.authority(&grants);
        let fit = connect(&case.issuer()).unwrap();
        let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
        let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
        assert!(matches!(
            trainer.step(&auth, &staged, &mut no_cost),
            Err(Error::Admission("selected draft supervision requires unpadded documents"))
        ));
        assert_eq!(trainer.state().step, 0);
        assert!(!path.exists());
        let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
        let refused = log.records().last().unwrap();
        assert!(refused.samples.len() == 2 && refused.work.macs() == 0);
        assert!(log.draft_training(refused.sequence).is_none());
    }
}

fn stop_on_live(phase: ObservationPhase) -> crate::Result<Observation> {
    if phase == ObservationPhase::Live {
        Ok(Observation { stop: Some(StopReason::Cancelled), ..Observation::default() })
    } else {
        no_cost(phase)
    }
}

fn snapshot(case: &Case, path: &Path) -> crate::checkpoint::Journal {
    let plan = case.selected_plan();
    LockedJournal::open(path, &plan, case.arm, case.shape, ExpectedFrame::Any).unwrap().journal
}

fn assert_invalid_frame(case: &Case, path: &Path, reason: &str) {
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let issuer = case.issuer();
    let fit = connect(&issuer).unwrap();
    assert!(matches!(
        SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, path),
        Err(Error::Invalid(message)) if message == reason,
    ));
    assert!(matches!(
        case.launch(&auth, &fit, path, true),
        Err(Error::Invalid(message)) if message == reason,
    ));
    assert!(!issuer.surveys().contains(&json!("allocation")));
}

fn rewrite_frame_header_for_test(path: &Path, edit: impl FnOnce(&mut Value)) -> String {
    let frame = DraftCheckpoint::read(path).unwrap();
    if frame.draft_bytes().is_some() {
        return rewrite_draft_frame(path, |header, _, _| edit(header));
    }
    let mut bytes = fs::read(path).unwrap();
    let footer = bytes.len() - 40;
    let extent = u64::from_le_bytes(bytes[footer..footer + 8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&bytes[footer - extent..footer]).unwrap();
    edit(&mut header);
    let header = serde_json::to_vec(&header).unwrap();
    bytes.truncate(footer - extent);
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    let checksum = crate::manifest::sha256(&bytes);
    bytes.extend_from_slice(&hex::decode(&checksum).unwrap());
    fs::write(path, bytes).unwrap();
    checksum
}
