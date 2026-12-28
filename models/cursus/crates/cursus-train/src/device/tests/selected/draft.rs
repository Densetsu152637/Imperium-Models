use std::{collections::BTreeMap, fs, io::Cursor, num::NonZeroUsize, path::Path};

use burn::tensor::{Device, FloatDType};
use cursus_model::{
    draft::{
        DraftConfig,
        measurement::{Binding, Case as DraftCase, Identity, Policy},
    },
    looped::LoopLm,
    verification::{Control, Request, Sampling, Target, Verify},
};
use serde_json::{Value, json};

use super::super::support::RESERVE;
use super::{Case, Fault, connect, no_cost};
use crate::{
    Error,
    admission::Purpose,
    checkpoint::{DraftCheckpoint, ExpectedFrame, LockedJournal},
    ledger::evidence::SelectedAttemptLog,
    manifest::sha256,
    optional::draft::{DraftTrial, TrainConfig, decode as draft_decode},
    state::{ObservationPhase, StopReason},
    trainer::{RunIo, TestFault, Trainer},
};

pub(super) const TRAIN: TrainConfig = TrainConfig {
    head: DraftConfig { target_width: 8, state_width: 2, vocab: 286 },
    horizon: 4,
    weight: 0.8,
    learning_rate: 0.005,
    momentum: 0.4,
};
const ORDERS: [[usize; 2]; 4] = [[0, 1], [0, 1], [1, 0], [0, 1]];
const DRAWS: [u64; 4] =
    [0x9758_35de_1c97_56ce, 0xbfc8_4610_0bfc_1e42, 0x987b_bcbf_dd7e_532f, 0xc3f2_827a_ffe7_f664];

#[test]
#[ignore = "requires the original synthetic producer bundle from the hosted Cursus script"]
fn frozen_producer_draft_transaction() {
    let on = Case::exported().with_draft(Some(TRAIN));
    let off = Case::exported().with_draft(None);
    let directory = tempfile::tempdir().unwrap();
    reject_swaps(&on, &off, directory.path());

    let loss_off = train_to_end(&off, &directory.path().join("loss-off"), false);
    let continuous = train_to_end(&on, &directory.path().join("loss-on"), true);
    let restarted = restart(&on, &off, &directory.path().join("resumed"));
    assert_eq!((restarted.header.state.step, restarted.header.state.cursor), (4, 8));
    assert_eq!(loss_off.header.state.rng, continuous.header.state.rng);
    assert_eq!(loss_off.header.state.rng, restarted.header.state.rng);
    assert_eq!(loss_off.tensors, continuous.tensors);
    assert_eq!(continuous.tensors, restarted.tensors);
    assert_eq!(restarted.header.state.work, continuous.header.state.work);
    assert_eq!(loss_off.header.state.work.target_tokens, 420);
    assert_eq!(loss_off.header.state.work.auxiliary_targets, 0);
    assert!(loss_off.draft_bytes().is_none());
    let expected = frame_head(&continuous);
    assert_eq!(expected.progress, (4, 1_596));
    assert_eq!(expected, frame_head(&restarted));
    withdraw_between_draft_phases(&on, directory.path());
    assert!(f64::from_bits(restarted.header.state.work.auxiliary_loss_bits) > 0.0);

    println!(
        "{}",
        json!({
            "record": "princeps_selected_draft_transaction_complete",
            "steps": restarted.header.state.step,
            "ordinary_per_step": restarted.header.state.work.target_tokens / 4,
            "auxiliary_per_step": restarted.header.state.work.auxiliary_targets / 4,
            "resumed_shards": ORDERS[2],
            "width": TRAIN.head.state_width,
            "horizon": TRAIN.horizon,
            "target_replay_macs_per_step": restarted.header.state.work.replay_macs / 4,
            "draft_forward_macs_per_step": (restarted.header.state.work.forward_macs - loss_off.header.state.work.forward_macs) / 4,
            "draft_backward_bound_per_step": (restarted.header.state.work.backward_macs - loss_off.header.state.work.backward_macs) / 4,
            "ordinary_weights_rng_and_optimizer_match": true,
        })
    );
}

fn train_to_end(case: &Case, path: &Path, enabled: bool) -> DraftCheckpoint {
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, path, false).unwrap();
    let train = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    let mut initial = None;
    for step in 0..4 {
        trainer.step(&auth, &train, &mut no_cost).unwrap();
        assert_step(&trainer, step, enabled);
        if enabled && step == 0 {
            initial = Some(frame_head(&DraftCheckpoint::read(path).unwrap()).weights);
        }
    }
    let frame = DraftCheckpoint::read(path).unwrap();
    if let Some(initial) = initial {
        assert_ne!(frame_head(&frame).weights, initial);
    }
    frame
}

fn assert_step(trainer: &Trainer, step: usize, enabled: bool) {
    let attempt = trainer.attempts().last().unwrap();
    assert!(attempt.commits_step());
    assert_eq!(attempt.samples.iter().map(|item| item.index).collect::<Vec<_>>(), ORDERS[step]);
    for sample in &attempt.samples {
        assert_eq!(sample.draw, DRAWS[step]);
        assert_eq!(sample.tokens, if sample.index == 0 { 94 } else { 15 });
    }
    assert_eq!(attempt.work.target_tokens, 105);
    assert_eq!(attempt.work.auxiliary_targets, if enabled { 399 } else { 0 });
    assert_eq!(attempt.work.macs(), attempt.cost.work_macs);
    let observed = trainer.draft_training(attempt.sequence).unwrap();
    if enabled {
        assert_eq!((observed.state_width, observed.horizon), (2, 4));
        assert_eq!(
            (observed.head_starts, observed.head_scores, observed.head_transitions),
            (105, 399, 304)
        );
        assert_eq!(observed.target_replay_macs, 779_952);
        assert_eq!(observed.head_forward_macs, 231_124);
        assert_eq!(observed.head_backward_bound, 460_568);
    } else {
        assert_eq!(*observed, crate::arms::DraftTrainingWork::default());
        assert_eq!(attempt.work.auxiliary_loss_bits, 0);
    }
}

fn restart(on: &Case, off: &Case, path: &Path) -> DraftCheckpoint {
    let grants = [on.grant()];
    let auth = on.authority(&grants);
    let fit = connect(&on.issuer()).unwrap();
    let mut trainer = on.launch(&auth, &fit, path, false).unwrap();
    let staged = on.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    for step in 0..2 {
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
        assert_step(&trainer, step, true);
    }
    let bytes = fs::read(path).unwrap();
    let state = trainer.state().clone();
    let frame = DraftCheckpoint::read(path).unwrap();
    assert_eq!(frame_head(&frame).progress, (2, 798));
    trainer.fault = Some(TestFault::StageIo);
    assert!(matches!(
        trainer.step(&auth, &staged, &mut no_cost),
        Err(Error::Stop(StopReason::Checkpoint))
    ));
    let refused = trainer.attempts().last().unwrap();
    assert!(!refused.commits_step());
    assert_eq!(refused.samples.iter().map(|item| item.index).collect::<Vec<_>>(), ORDERS[2]);
    assert_eq!(refused.work.auxiliary_targets, 399);
    assert!(refused.cost.work_macs >= refused.work.macs());
    assert!(refused.work.macs() > 779_952);
    assert_eq!(trainer.state(), &state);
    assert_eq!(fs::read(path).unwrap(), bytes);
    drop(staged);
    drop(trainer);

    let off_grants = [off.grant()];
    let off_auth = off.authority(&off_grants);
    let wrong = off.issuer();
    let wrong_fit = connect(&wrong).unwrap();
    assert!(off.launch(&off_auth, &wrong_fit, path, true).is_err());
    assert!(!wrong.surveys().contains(&json!("allocation")));

    resume_after_failure(on, path, &state, &bytes)
}

fn resume_after_failure(
    on: &Case,
    path: &Path,
    before: &crate::state::State,
    bytes: &[u8],
) -> DraftCheckpoint {
    let grants = [on.grant()];
    let auth = on.authority(&grants);
    let issuer = on.issuer();
    let fit = connect(&issuer).unwrap();
    let mut trainer = on.launch(&auth, &fit, path, true).unwrap();
    assert_eq!(trainer.state(), before);
    let restore = issuer.restores();
    assert_eq!(restore.len(), 1);
    assert_eq!(restore[0]["step"], 2);
    assert_eq!(restore[0]["frame_sha256"], hex::encode(&bytes[bytes.len() - 32..]));
    assert!(restore[0]["settled"]["work_macs"].as_u64().unwrap() > before.cost.work_macs as u64);
    let staged = on.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();
    assert_step(&trainer, 2, true);
    trainer.fault = Some(TestFault::SettlementWall(on.plan.run().budget(on.arm).wall_ms + 1));
    assert!(matches!(
        trainer.step(&auth, &staged, &mut no_cost),
        Err(Error::Stop(StopReason::Wall))
    ));
    assert_step(&trainer, 3, true);
    let late = trainer.attempts().last().unwrap();
    assert!(late.cost.wall_ms > on.plan.run().budget(on.arm).wall_ms);
    let durable = SelectedAttemptLog::read(&on.plan, on.inputs(), &auth, &fit, path).unwrap();
    assert_eq!(durable.records().last().unwrap(), late);
    assert_eq!(durable.draft_training(late.sequence), trainer.draft_training(late.sequence));
    DraftCheckpoint::read(path).unwrap()
}

fn reject_swaps(on: &Case, off: &Case, directory: &Path) {
    let host_ceiling = frozen_host_ceiling(on);
    let issuer = on.issuer_with_host_ceiling(host_ceiling);
    let fit = connect(&issuer).unwrap();
    let grants = [on.grant()];
    let auth = on.authority(&grants);
    let path = directory.join("denied");
    let original: Value = serde_json::from_slice(&on.positions).unwrap();
    assert_eq!(original["train"][0]["segment_starts"], json!([52]));
    assert_eq!(original["train"][0]["observed"][1], false);
    assert_eq!(original["train"][0]["observed"][51], false);
    let mut moved_boundary = original.clone();
    moved_boundary["train"][0]["segment_starts"] = json!([1]);
    let mut extra_target = original;
    extra_target["train"][0]["observed"][1] = json!(true);
    for replacement in [moved_boundary, extra_target] {
        let replacement = serde_json::to_vec(&replacement).unwrap();
        let mut inputs = on.inputs();
        inputs.positions = &replacement;
        assert!(
            Trainer::start_selected_cpu(
                &on.plan,
                inputs,
                &auth,
                &fit,
                RunIo { checkpoint: &path, observe: &mut no_cost },
                |_| panic!("altered position opened the selected route")
            )
            .is_err()
        );
    }
    assert!(off.launch(&auth, &fit, &path, false).is_err());
    assert!(issuer.surveys().is_empty());
    assert!(!path.exists());

    reject_short_host_ceiling(on, directory, host_ceiling);

    // The valid launch still cannot use the train-only approval to open a development object.
    let mut trainer = on.launch(&auth, &fit, &path, false).unwrap();
    let memory = trainer.memory_ledger();
    assert_eq!(memory.host_peak + RESERVE.host, host_ceiling);
    assert_eq!((memory.device_peak, memory.ssd_peak), (0, 3_796_002));
    assert!(
        trainer
            .stage(
                &auth,
                Purpose::Evaluate,
                |_, _| -> std::io::Result<Cursor<&[u8]>> {
                    panic!("training grant opened a development object")
                },
                &mut no_cost,
            )
            .is_err()
    );
}

fn frozen_host_ceiling(case: &Case) -> u64 {
    // Fixed fixture arithmetic in bytes: dense CPU ledger 7_192_528, one-document
    // replay 1_561_152, rollout 2_628_992, retained head 144_644, input buffer 16_384.
    const FIXED_HOST_BYTES: u64 = 11_543_700;
    let ranges: u64 = case
        .plan
        .input()
        .token_shards
        .iter()
        .map(|shard| (shard.range.end - shard.range.start) as u64)
        .sum();
    let inputs = case.inputs();
    let raw_metadata: u64 =
        [inputs.arm_manifest, inputs.arm_spec, inputs.preregistration, inputs.positions]
            .into_iter()
            .map(|bytes| bytes.len() as u64)
            .sum();
    // Include the selected metadata parser growth and the fixed parser allowance.
    let metadata_bound = 16 * raw_metadata + 4_096;
    FIXED_HOST_BYTES + ranges + metadata_bound + RESERVE.host
}

fn reject_short_host_ceiling(case: &Case, directory: &Path, host_ceiling: u64) {
    let path = directory.join("short-host-budget");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let issuer = case.issuer_with_host_ceiling(host_ceiling - 1);
    let fit = connect(&issuer).unwrap();
    assert!(matches!(
        case.launch(&auth, &fit, &path, false),
        Err(Error::Admission("simultaneous peak and reserve exceed live limits"))
    ));
    assert_eq!(issuer.surveys(), [json!("preflight")]);
    assert!(!path.exists());
}

#[derive(Debug, Eq, PartialEq)]
struct HeadState {
    progress: (u64, u64),
    weights: BTreeMap<String, Vec<u8>>,
    velocity: BTreeMap<String, Vec<u8>>,
}

fn frame_head(frame: &DraftCheckpoint) -> HeadState {
    let bytes = frame.draft_bytes().unwrap();
    let split = bytes.iter().position(|&byte| byte == b'\n').unwrap();
    let head: Value = serde_json::from_slice(&bytes[..split]).unwrap();
    let size = head["weights_bytes"].as_u64().unwrap() as usize;
    let (safetensors, mut remaining) = bytes[split + 1..bytes.len() - 32].split_at(size);
    let length = u64::from_le_bytes(safetensors[..8].try_into().unwrap()) as usize;
    let (directory, payload) = safetensors[8..].split_at(length);
    let directory: BTreeMap<String, Value> = serde_json::from_slice(directory).unwrap();
    let weights: BTreeMap<_, _> = directory
        .into_iter()
        .filter(|(name, _)| name != "__metadata__")
        .map(|(name, item)| {
            let start = item["data_offsets"][0].as_u64().unwrap() as usize;
            let stop = item["data_offsets"][1].as_u64().unwrap() as usize;
            (name, payload[start..stop].to_vec())
        })
        .collect();
    let mut velocity = BTreeMap::new();
    for entry in head["momentum"].as_array().unwrap() {
        let name = entry.as_str().unwrap();
        let (bits, rest) = remaining.split_at(weights[name].len());
        velocity.insert(name.into(), bits.to_vec());
        remaining = rest;
    }
    assert!(remaining.is_empty());
    assert_eq!(weights.len(), 4);
    assert_eq!(velocity.len(), 4);
    let progress = (head["updates"].as_u64().unwrap(), head["labels"].as_u64().unwrap());
    assert_eq!(frame.header.selected.as_ref().unwrap().active_steps, progress.0);
    HeadState { progress, weights, velocity }
}

#[test]
fn selected_draft_export_keeps_the_committed_target() {
    let config = TrainConfig { head: DraftConfig { vocab: 16, ..TRAIN.head }, ..TRAIN };
    let case = Case::small_draft(config);
    let directory = tempfile::tempdir().unwrap();
    let checkpoint = directory.path().join("admitted");
    let export = directory.path().join("dense.safetensors");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &checkpoint, false).unwrap();
    let train = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &train, &mut no_cost).unwrap();
    let frame = DraftCheckpoint::read(&checkpoint).unwrap();
    assert!(frame.header.state.work.auxiliary_targets > 0);
    let captured = trainer.checkpoint(&auth, &mut no_cost).unwrap();
    assert_eq!(captured.tensors, frame.tensors);
    let staged = case.stage(&mut trainer, &auth, Purpose::Evaluate).unwrap();
    let (index, prompt) = development_prompt(&case);
    let approved = trainer.evaluate(&auth, &staged, index, 1, None, &mut no_cost).unwrap();

    trainer.export_weights(&auth, &export, &mut no_cost).unwrap();
    let dense_digest = sha256(&fs::read(&export).unwrap());
    let device = Device::flex();
    let removed = LoopLm::load_checkpoint(&export, FloatDType::F32, &device).unwrap();
    assert_eq!(approved, crate::evaluation::decode(&removed, &prompt, 1, None).unwrap());
    reject_forged_evidence(&case, &checkpoint);
    replay_exported_head(
        &frame,
        &removed,
        &prompt,
        config,
        &device,
        &approved.generated,
        &dense_digest,
    );
}

fn development_prompt(case: &Case) -> (usize, Vec<usize>) {
    let (index, object) = case
        .plan
        .input()
        .token_shards
        .iter()
        .enumerate()
        .find(|(_, shard)| shard.partition == crate::manifest::Partition::Development)
        .unwrap();
    let bytes = &case.objects[index].bytes[object.range.start..object.range.end];
    let prompt = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(|id| u32::from_le_bytes(id) as usize)
        .collect();
    (index, prompt)
}

fn replay_exported_head(
    frame: &DraftCheckpoint,
    target: &LoopLm,
    prompt: &[usize],
    config: TrainConfig,
    device: &Device,
    approved: &[usize],
    dense_digest: &str,
) {
    let selected = frame.header.selected.as_ref().unwrap();
    let pin = frame.draft_payload().unwrap();
    let head = DraftTrial::resume(
        frame.draft_bytes().unwrap(),
        &pin.sha256,
        &selected.selection_sha256,
        config,
        device,
    )
    .unwrap();
    let identity = Identity {
        target: "synthetic-selected-draft-export".into(),
        model: "fixed-shared-middle".into(),
        layers: "full".into(),
        target_parameters: dense_digest.into(),
        tokenizer: "synthetic-literal-id-bytes".into(),
        head_parameters: pin.sha256.clone(),
        workload: "synthetic-development-shard".into(),
    };
    let request = Request {
        id: 4,
        max_positions: prompt.len() + 2,
        draft_limit: 1,
        sampling: Sampling::Greedy,
    };
    let control = Control::new(vec![true; target.config().vocab].into_boxed_slice(), None, None);
    let output = Verify { budget: 1, bonus: false };
    let expected = Binding { identity, request, control, prompt: prompt.to_vec(), output };
    let case = DraftCase {
        target: Target::Loop { model: target, schedule: target.config().full_schedule() },
        identity: &expected.identity,
        request,
        control: &expected.control,
        prompt,
        output,
    };
    let policy = Policy { horizon: 1, reject_after: NonZeroUsize::MIN };
    // Replay uses independently approved synthetic development input and published weights.
    let observed = draft_decode::measure(case, &head, policy, |ids| {
        Some(ids.iter().map(|&id| id as u8).collect())
    })
    .unwrap();
    let matched = observed.validate(&expected, policy).unwrap();
    assert!(matched.pair.arms().iter().all(|arm| arm.ids == approved));
    let active = &matched.pair.arms()[2];
    assert_eq!(active.decode.verification.examined, 1);
    assert_eq!(active.decode.accepted + active.decode.corrections, 1);
    assert_eq!(active.replay.committed.target.completed, 1);
}

fn withdraw_between_draft_phases(case: &Case, directory: &Path) {
    // The poll before replaying document two comes after the first document's
    // replay, head forward and backward. The optimizer poll follows all three
    // documents and dense Adam, before a head optimizer candidate is created.
    for (phase, polls, replay_macs, scores) in
        [("document", 8, 401_856, 191), ("head-optimizer", 15, 779_952, 399)]
    {
        let path = directory.join(phase);
        let grants = [case.grant()];
        let auth = case.authority(&grants);
        let issuer = case.issuer();
        let fit = connect(&issuer).unwrap();
        let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
        let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
        trainer.step(&auth, &staged, &mut no_cost).unwrap();
        assert_step(&trainer, 0, true);
        let prior = trainer.state().clone();
        let committed = fs::read(&path).unwrap();
        let mut live_polls = 0;
        let refused = trainer.step(&auth, &staged, &mut |phase| {
            if phase == ObservationPhase::Live {
                live_polls += 1;
                if live_polls == polls {
                    issuer.fault(Fault::Withdrawn);
                }
            }
            no_cost(phase)
        });
        assert!(matches!(refused, Err(Error::Admission(_)) | Err(Error::Stop(_))));
        let attempt = trainer.attempts().last().unwrap();
        assert!(!attempt.commits_step());
        let draft = trainer.draft_training(attempt.sequence).unwrap();
        assert_eq!((draft.target_replay_macs, draft.head_scores), (replay_macs, scores));
        assert!(!draft.prepared_update);
        assert!(attempt.cost.work_macs >= attempt.work.macs());
        assert_eq!(trainer.state(), &prior);
        assert_eq!(fs::read(&path).unwrap(), committed);
    }
}

fn reject_forged_evidence(case: &Case, path: &Path) {
    use crate::arms::DraftTrainingWork;

    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let approved = connect(&case.issuer()).unwrap();
    let log = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &approved, path).unwrap();
    let row = log.records().iter().find(|row| row.commits_step()).unwrap();
    assert!(log.draft_training(row.sequence).unwrap().head_starts > 0);
    let selected = case.selected_plan();
    let snapshot = LockedJournal::open(path, &selected, case.arm, case.shape, ExpectedFrame::Any)
        .unwrap()
        .journal
        .clone();

    for edit in [
        (|work: &mut DraftTrainingWork| work.head_starts = 0) as fn(&mut DraftTrainingWork),
        |work| work.head_forward_macs = 0,
        |work| work.head_backward_bound = 0,
    ] {
        let mut changed = snapshot.clone();
        changed.edit_draft_for_test(row.sequence, edit);
        changed.save_for_test(path, None).unwrap();
        assert!(matches!(
            SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &approved, path),
            Err(Error::Journal("attempt sequence, counters or outcome differ"))
        ));
        let denied = case.issuer();
        let fresh = connect(&denied).unwrap();
        assert!(matches!(
            case.launch(&auth, &fresh, path, true),
            Err(Error::Journal("attempt sequence, counters or outcome differ"))
        ));
        assert!(!denied.surveys().contains(&json!("allocation")));
    }

    let mut bytes = fs::read(path).unwrap();
    let footer = bytes.len() - 40;
    let header_len = u64::from_le_bytes(bytes[footer..footer + 8].try_into().unwrap()) as usize;
    bytes[footer - header_len - 1] ^= 1;
    let digest = sha256(&bytes[..bytes.len() - 32]);
    bytes.truncate(bytes.len() - 32);
    bytes.extend(hex::decode(&digest).unwrap());
    fs::write(path, bytes).unwrap();
    snapshot.save_for_test(path, Some(digest)).unwrap();
    assert!(matches!(
        SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &approved, path),
        Err(Error::Invalid("draft sidecar differs from its publication digest"))
    ));
    let denied = case.issuer();
    let fresh = connect(&denied).unwrap();
    assert!(matches!(
        case.launch(&auth, &fresh, path, true),
        Err(Error::Invalid("draft sidecar differs from its publication digest"))
    ));
    assert!(!denied.surveys().contains(&json!("allocation")));
}
