use std::{fs, io::Cursor, path::Path};

use serde_json::{Value, json};

use super::{signed::Fault, support::no_cost};
use crate::{
    Error,
    admission::Purpose,
    arms::{ArmSpec, Control, LoadedArm, Mechanism, ModelArm},
    checkpoint::Checkpoint,
    ledger::evidence::SelectedAttemptLog,
    state::{Operation, StopReason},
    trainer::{RunIo, TestFault, Trainer},
};

mod fixture;

use fixture::{Case, connect};

#[test]
#[ignore = "requires the untouched synthetic producer bundle from the hosted Cursus script"]
fn frozen_producer_selected_transaction() {
    let case = Case::exported();
    let work = tempfile::tempdir().unwrap();
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    reject_substitutions(&case, work.path());
    reject_wrong_object(&case, &work.path().join("wrong-object"));
    let uninterrupted = work.path().join("uninterrupted");
    let restarted = work.path().join("restarted");
    let issuer = case.issuer();
    let fit = connect(&issuer).unwrap();
    let mut original = case.launch(&auth, &fit, &uninterrupted, false).unwrap();
    let staged = case.stage(&mut original, &auth, Purpose::Train).unwrap();
    assert!(original.memory_ledger().host_peak <= case.plan.run().budget(case.arm).host_bytes);
    assert!(original.memory_ledger().weights > 4 * 3_784);
    for order in [[0, 1], [0, 1], [1, 0], [0, 1]] {
        original.step(&auth, &staged, &mut no_cost).unwrap();
        assert_sample(&original, order);
    }
    assert!(
        original
            .stage(
                &auth,
                Purpose::Evaluate,
                |_, _| -> std::io::Result<Cursor<&[u8]>> {
                    panic!("train-only grant opened a development object");
                },
                &mut no_cost
            )
            .is_err()
    );
    let expected = Checkpoint::read(&uninterrupted).unwrap();
    let resumed = fault_then_resume(&case, &restarted);
    assert_eq!((resumed.header.state.step, resumed.header.state.cursor), (4, 8));
    assert_eq!(resumed.header.state.work, expected.header.state.work);
    assert_eq!(resumed.header.state.rng, expected.header.state.rng);
    assert_eq!(resumed.header.selected, expected.header.selected);
    assert_eq!(resumed.tensors, expected.tensors);
    println!(
        "{}",
        json!({
            "record": "princeps_selected_arm_transaction_complete",
            "steps": resumed.header.state.step,
            "eligible_per_step": 105,
            "resumed_shards": [1, 0],
        })
    );
}

fn assert_sample(trainer: &Trainer, order: [usize; 2]) {
    let attempt = trainer.attempts().last().unwrap();
    assert_eq!(attempt.samples.iter().map(|row| row.index).collect::<Vec<_>>(), order);
    for sample in &attempt.samples {
        assert_eq!(sample.tokens, if sample.index == 0 { 94 } else { 15 });
    }
    assert_eq!(attempt.work.target_tokens, 105);
    assert!(attempt.work.changed_values > 0);
    assert!(attempt.work.optimizer_states > 2);
    assert_eq!(attempt.work.macs(), attempt.cost.work_macs);
    assert!(attempt.selected_work.as_ref().unwrap().feedback_macs > 0);
    assert!(attempt.cost.reserved_write_bytes >= trainer.memory_ledger().save);
}

fn fault_then_resume(case: &Case, checkpoint: &Path) -> Checkpoint {
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let issuer = case.issuer();
    let fit = connect(&issuer).unwrap();
    let mut trainer = case.launch(&auth, &fit, checkpoint, false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    for _ in 0..2 {
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
    }
    let committed = fs::read(checkpoint).unwrap();
    let previous = Checkpoint::read(checkpoint).unwrap();
    for tensor in previous.tensors.iter().filter(|tensor| tensor.name.starts_with("feedback.")) {
        assert_eq!(tensor.moment_step, 2);
        assert!(tensor.first.iter().any(|&bits| f32::from_bits(bits) != 0.0));
    }
    assert_eq!(previous.header.selected.as_ref().unwrap().active_steps, 2);
    trainer.fault = Some(TestFault::StageIo);
    assert!(matches!(
        trainer.step(&auth, &staged, &mut no_cost),
        Err(Error::Stop(StopReason::Checkpoint))
    ));
    let failed = trainer.attempts().last().unwrap();
    assert!(failed.cost.work_macs > 0);
    assert_eq!(failed.work.changed_values, 0);
    assert_eq!(failed.work.optimizer_states, 0);
    assert_eq!(trainer.state(), &previous.header.state);
    assert_eq!(fs::read(checkpoint).unwrap(), committed);
    drop(trainer);

    issuer.fault(Fault::ReplayPermit);
    let stale = connect(&issuer).unwrap();
    assert!(case.launch(&auth, &stale, checkpoint, true).is_err());
    assert!(issuer.restores().is_empty());

    let refusal = case.issuer();
    let refused = connect(&refusal).unwrap();
    refusal.fault(Fault::DeniedRestore);
    assert!(case.launch(&auth, &refused, checkpoint, true).is_err());
    assert_eq!(refusal.restores().len(), 1);
    assert!(!refusal.surveys().contains(&json!("allocation")));
    // A fresh permit must name the authenticated frame, not the checkpoint file name alone.
    let restart = case.issuer();
    let fresh = connect(&restart).unwrap();
    let mut trainer = case.launch(&auth, &fresh, checkpoint, true).unwrap();
    assert_eq!(trainer.state(), &previous.header.state);
    let restores = restart.restores();
    assert_eq!(restores.len(), 1);
    assert_eq!(restores[0]["step"], 2);
    assert_eq!(restores[0]["frame_sha256"], hex::encode(&committed[committed.len() - 32..]));
    assert!(
        restores[0]["settled"]["work_macs"].as_u64().unwrap()
            > previous.header.state.cost.work_macs as u64
    );
    drop(staged);
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();
    assert_sample(&trainer, [1, 0]);
    trainer.fault = Some(TestFault::SettlementWall(case.plan.run().budget(case.arm).wall_ms + 1));
    assert!(matches!(
        trainer.step(&auth, &staged, &mut no_cost),
        Err(Error::Stop(StopReason::Wall))
    ));
    let late = trainer.attempts().last().unwrap();
    assert!(late.commits_step());
    assert!(late.cost.work_macs > 0);
    assert!(late.cost.wall_ms > case.plan.run().budget(case.arm).wall_ms);
    assert_eq!(trainer.state().step, 4);
    let durable =
        SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fresh, checkpoint).unwrap();
    assert_eq!(durable.records().last().unwrap(), late);
    assert_eq!(durable.selection_sha256(), late.selection_sha256.as_deref().unwrap());
    Checkpoint::read(checkpoint).unwrap()
}

fn reject_substitutions(case: &Case, directory: &Path) {
    let issuer = case.issuer();
    let verified = connect(&issuer).unwrap();
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let path = directory.join("denied");
    let mut positions: Value = serde_json::from_slice(&case.positions).unwrap();
    assert_eq!(positions["train"][0]["segment_starts"], json!([52]));
    assert_eq!(positions["train"][1]["segment_starts"], json!([]));
    assert_eq!(positions["train"][0]["observed"][1], false);
    assert_eq!(positions["train"][0]["observed"][51], false);
    positions["train"][0]["observed"][1] = json!(true);
    let changed = serde_json::to_vec(&positions).unwrap();
    let mut inputs = case.inputs();
    inputs.positions = &changed;
    assert!(
        Trainer::start_selected_cpu(
            &case.plan,
            inputs,
            &auth,
            &verified,
            RunIo { checkpoint: &path, observe: &mut no_cost },
            |_| panic!("changed positions wrote the ledger"),
        )
        .is_err()
    );
    let mut inputs = case.inputs();
    inputs.arm_spec = br#"{"options":{"mechanism":"delayed_feedback","bottleneck":2},"control":"zero_injection"}"#;
    assert!(
        Trainer::start_selected_cpu(
            &case.plan,
            inputs,
            &auth,
            &verified,
            RunIo { checkpoint: &path, observe: &mut no_cost },
            |_| panic!("changed selection wrote the ledger"),
        )
        .is_err()
    );
    let missing = case.authority(&[]);
    assert!(case.launch(&missing, &verified, &path, false).is_err());
    let mut substituted: Value = serde_json::from_slice(&case.grant).unwrap();
    substituted["expires_unix"] = json!(999);
    let substituted = serde_json::to_vec(&substituted).unwrap();
    let substituted_pin = crate::manifest::sha256(&substituted);
    let offered =
        [crate::admission::TrustedGrant { bytes: &substituted, expected_sha256: &substituted_pin }];
    let other_grant = case.authority(&offered);
    assert!(case.plan.authorize(&other_grant, Purpose::Train).is_ok());
    assert!(case.launch(&other_grant, &verified, &path, false).is_err());
    assert!(issuer.surveys().is_empty());
    assert!(!path.exists());
    issuer.fault(Fault::WrongSelector);
    assert!(connect(&issuer).is_err());
}

fn reject_wrong_object(case: &Case, path: &Path) {
    let issuer = case.issuer();
    let verified = connect(&issuer).unwrap();
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let mut trainer = case.launch(&auth, &verified, path, false).unwrap();
    let opened = std::cell::Cell::new(0);
    let bytes = &case.objects[0].bytes;
    let mut changed = bytes.clone();
    changed[0] ^= 1;
    assert!(
        trainer
            .stage(
                &auth,
                Purpose::Train,
                |_, len| {
                    opened.set(opened.get() + 1);
                    assert_eq!(len, changed.len());
                    Ok(Cursor::new(&changed))
                },
                &mut no_cost
            )
            .is_err()
    );
    assert_eq!(opened.get(), 1);
    let evidence =
        SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &verified, path).unwrap();
    let attempt = evidence.records().last().unwrap();
    assert_eq!(attempt.operation, Operation::Stage);
    assert!(attempt.reason.is_some());
    assert!(attempt.samples.is_empty());
    assert_eq!(attempt.cost.input_read_bytes, bytes.len() as u64);
    assert_eq!(attempt.cost.staged_bytes, bytes.len() as u64);
}

#[test]
fn all_selected_mechanisms_and_controls_use_metered_steps() {
    use Control::*;
    for (mechanism, controls) in [
        (Mechanism::AdaptiveHalting, &[FixedSharedMiddle, WorkMatchedFixedDepth][..]),
        (Mechanism::DelayedFeedback, &[ZeroInjection, NormMatchedShallow, ComputeAndDiscard]),
        (Mechanism::OneCorrection, &[ZeroInjection, NormMatchedShallow, ComputeAndDiscard]),
        (Mechanism::DepthMixing, &[Identity, EarlierInputWeights, ComputeAndDiscard]),
    ] {
        for control in std::iter::once(None).chain(controls.iter().copied().map(Some)) {
            exercise_control(mechanism, control);
        }
    }
}

fn exercise_control(mechanism: Mechanism, control: Option<Control>) {
    let case = Case::small(mechanism, control);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("selected");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();
    let checkpoint = Checkpoint::read(&path).unwrap();
    let expected_active = match mechanism {
        Mechanism::AdaptiveHalting => false,
        Mechanism::DelayedFeedback | Mechanism::OneCorrection => {
            matches!(control, None | Some(Control::NormMatchedShallow))
        }
        Mechanism::DepthMixing => control.is_none(),
    };
    assert_eq!(
        checkpoint.header.selected.as_ref().unwrap().active_steps,
        u64::from(expected_active)
    );
    let receipt = trainer.attempts()[0].selected_work.as_ref().unwrap();
    assert_eq!(receipt.stratum, "literal-copy");
    if mechanism == Mechanism::AdaptiveHalting {
        assert!(!receipt.exits.is_empty());
        assert_eq!(receipt.gate_macs > 0, control != Some(Control::FixedSharedMiddle));
    }
}

#[test]
fn selected_evaluation_and_export_replay_committed_weights() {
    let case = Case::small(Mechanism::DelayedFeedback, None);
    let dir = tempfile::tempdir().unwrap();
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &dir.path().join("selected"), false).unwrap();
    let train = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &train, &mut no_cost).unwrap();
    let captured = trainer.checkpoint(&auth, &mut no_cost).unwrap();
    assert_eq!(captured.header.state.step, 1);
    let dev = case.stage(&mut trainer, &auth, Purpose::Evaluate).unwrap();
    let (index, shard) = case
        .plan
        .input()
        .token_shards
        .iter()
        .enumerate()
        .find(|(_, shard)| shard.partition == crate::manifest::Partition::Development)
        .unwrap();
    let prediction = trainer.evaluate(&auth, &dev, index, 1, None, &mut no_cost).unwrap();
    let output = dir.path().join("arm-weights");
    trainer.export_weights(&auth, &output, &mut no_cost).unwrap();
    let bytes = fs::read(&output).unwrap();
    assert!(trainer.export_weights(&auth, &output, &mut no_cost).is_err());
    assert_eq!(bytes, fs::read(output).unwrap());
    let selected = case.selected_plan();
    let arms = selected.selected.as_ref().unwrap();
    let spec: ArmSpec = serde_json::from_slice(&case.arm_spec).unwrap();
    let loaded = LoadedArm::load_cpu(&arms.manifest, spec, &bytes).unwrap();
    let ModelArm::Delayed(decoder) = loaded.evaluator().unwrap() else {
        panic!("wrong export arm")
    };
    let object = case
        .objects
        .iter()
        .find(|object| crate::manifest::sha256(&object.bytes) == shard.sha256)
        .unwrap();
    let tokens = object.bytes[shard.range.start..shard.range.end].as_chunks::<4>().0;
    let mut state = decoder.new_state(0, tokens.len()).unwrap();
    for (token, output) in tokens.iter().zip(prediction.records) {
        let actual = decoder.step(&mut state, u32::from_le_bytes(*token) as usize).unwrap();
        let logits = actual.trace.logits.to_data().try_into_vec::<f32>().unwrap();
        assert_eq!(logits[output.next_id].to_bits(), output.score_bits);
        assert!(logits.iter().all(|&value| value <= logits[output.next_id]));
    }
}

#[test]
fn prepared_selected_publication_refusal_preserves_the_bound_frame() {
    let case = Case::small(Mechanism::OneCorrection, None);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("selected");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let issuer = case.issuer();
    let fit = connect(&issuer).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();
    let committed = fs::read(&path).unwrap();
    let previous = Checkpoint::read(&path).unwrap();
    issuer.fault(Fault::WithdrawAtPublication);
    assert!(matches!(
        trainer.step(&auth, &staged, &mut no_cost),
        Err(Error::Admission("independent fit approval was withdrawn"))
    ));
    let attempt = trainer.attempts().last().unwrap();
    assert!(attempt.cost.work_macs > 0);
    assert!(!attempt.commits_step());
    assert_eq!(attempt.work.optimizer_states, 0);
    assert_eq!(trainer.state(), &previous.header.state);
    assert_eq!(fs::read(&path).unwrap(), committed);
    drop(trainer);
    drop(staged);

    let issuer = case.issuer();
    let fit = connect(&issuer).unwrap();
    let mut damaged = committed.clone();
    damaged[8] ^= 1;
    fs::write(&path, damaged).unwrap();
    assert!(case.launch(&auth, &fit, &path, true).is_err());
    assert!(!issuer.surveys().contains(&json!("allocation")));
    assert!(issuer.restores().is_empty());

    fs::write(&path, committed).unwrap();
    let fresh_issuer = case.issuer();
    let fit = connect(&fresh_issuer).unwrap();
    let resumed = case.launch(&auth, &fit, &path, true).unwrap();
    assert_eq!(resumed.state(), &previous.header.state);
    assert_eq!(fresh_issuer.restores().len(), 1);
}

#[test]
fn selected_sample_loss_latches_before_release() {
    let case = Case::small(Mechanism::DelayedFeedback, None);
    let dir = tempfile::tempdir().unwrap();
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let issuer = case.issuer();
    let fit = connect(&issuer).unwrap();
    let mut trainer = case.launch(&auth, &fit, &dir.path().join("selected"), false).unwrap();
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    issuer.fault(Fault::LostAtSample);
    assert!(matches!(
        trainer.step(&auth, &staged, &mut no_cost),
        Err(Error::Stop(StopReason::DeviceLost))
    ));
    assert!(trainer.attempts()[0].samples.is_empty());
    assert_eq!(trainer.state().step, 0);
    assert!(issuer.surveys().contains(&json!("sample")));
}
