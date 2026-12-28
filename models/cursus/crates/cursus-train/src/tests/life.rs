use std::cell::Cell;
use std::path::Path;
use std::sync::Mutex;

use burn::module::Module;
use burn::tensor::Device;
use cursus_model::imported::{NativeControl, NativeStatus};
use cursus_model::looped::LoopLm;
use serde_json::json;

use super::fixtures::{Fixture, fixture};
use crate::admission::{Authority, AuthorityProvider, Plan, Purpose, StagedShards, TrustedGrant};
use crate::checkpoint::{Checkpoint, replace_atomic};
use crate::device::{FitApproval, FitCheck, FitInvocation, FitRequest, prepare_device};
use crate::evaluation::{DecodeRecord, decode};
use crate::ledger::MemoryLedger;
use crate::manifest::{ArmId, sha256};
use crate::trainer::{Observation, ObservationPhase, RunIo, StopReason, Trainer};

static SEEDING: Mutex<()> = Mutex::new(());
const ARM: ArmId = ArmId::FixedSharedMiddle;

pub(super) fn with_plan(f: &Fixture, run: impl FnOnce(Plan, Authority<'_>, StagedShards)) {
    let plan = f.plan().unwrap();
    let pins = f.pins();
    let grant = f.grant_bytes();
    let digest = sha256(&grant);
    let grants = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
    let auth = Authority { pins: &pins, grants: &grants, now_unix: 1 };
    let staged = plan.stage(&auth, Purpose::Train, |id, len| f.read(id, len)).unwrap();
    run(plan, auth, staged);
}

pub(super) struct FixtureFit;

impl FitCheck for FixtureFit {
    fn admit(&self, invocation: &FitInvocation<'_>) -> crate::Result<FitApproval> {
        Ok(FitApproval {
            fingerprint: invocation.fingerprint()?,
            expires_unix: 100,
            device_limit: invocation.budget.device_bytes,
        })
    }
}

pub(super) fn start(
    plan: &Plan,
    auth: &dyn AuthorityProvider,
    arm: ArmId,
    path: &Path,
) -> crate::Result<Trainer> {
    Trainer::start_cpu(
        plan,
        auth,
        arm,
        &FixtureFit,
        RunIo { checkpoint: path, observe: &mut no_cost },
        |_| Ok(()),
    )
}

pub(super) fn resume(
    plan: &Plan,
    auth: &dyn AuthorityProvider,
    arm: ArmId,
    path: &Path,
) -> crate::Result<Trainer> {
    Trainer::resume_cpu(
        plan,
        auth,
        arm,
        &FixtureFit,
        RunIo { checkpoint: path, observe: &mut no_cost },
        |_| Ok(()),
    )
}

pub(super) fn no_cost(_: ObservationPhase) -> crate::Result<Observation> {
    Ok(Observation::default())
}

pub(super) fn signal(
    mut observe: impl FnMut() -> Observation,
) -> impl FnMut(ObservationPhase) -> crate::Result<Observation> {
    move |_| Ok(observe())
}

fn fixture_step(trainer: &mut Trainer, auth: &Authority<'_>, shards: &StagedShards) {
    trainer.step(auth, shards, &mut no_cost).unwrap();
}

#[test]
fn baseline_only_path() {
    let _lock = SEEDING.lock().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let data = fixture();
    with_plan(&data, |plan, auth, _| {
        for arm in ArmId::ALL {
            let path = directory.path().join(format!("{arm:?}.train"));
            let mut trainer = start(&plan, &auth, arm, &path).unwrap();
            let staged = trainer
                .stage(&auth, Purpose::Train, |id, len| data.read(id, len), &mut no_cost)
                .unwrap();
            fixture_step(&mut trainer, &auth, &staged);
            let mut resumed = resume(&plan, &auth, arm, &path).unwrap();
            assert_eq!(resumed.state().step, 1);
            assert_eq!(
                resumed.checkpoint(&auth, &mut no_cost).unwrap(),
                trainer.checkpoint(&auth, &mut no_cost).unwrap()
            );
            let development = resumed
                .stage(&auth, Purpose::Evaluate, |id, len| data.read(id, len), &mut no_cost)
                .unwrap();
            let output = resumed.evaluate(&auth, &development, 3, 2, None, &mut no_cost).unwrap();
            assert_eq!(output.generated.len(), 2);
        }
    });
}

#[test]
fn ledger_complete() {
    let f = fixture();
    let plan = f.plan().unwrap();
    let ledger = MemoryLedger::calculate(plan.run().arm(ARM), 2, 16).unwrap();
    assert!(ledger.weights > 0 && ledger.trainable_tensors > 1);
    assert!(ledger.gradients > 0 && ledger.accumulation > 0 && ledger.optimizer > 0);
    assert!(ledger.activations > 0 && ledger.cache > 0 && ledger.projection > 0);
    assert!(ledger.evaluation > 0 && ledger.save > 0 && ledger.reload > 0);
    assert!(ledger.device_peak >= ledger.weights + ledger.optimizer);
    assert!(ledger.host_peak >= ledger.reload && ledger.ssd_peak >= ledger.save);
}

#[test]
fn no_admission_no_device() {
    with_plan(&fixture(), |plan, auth, _staged| {
        let allocated = Cell::new(false);
        let request = FitRequest {
            invocation: "fixture-launch",
            device_index: 0,
            batch: 2,
            tokens: 8,
            resume: false,
            purpose: Purpose::Train,
            extra_host_bytes: 0,
        };
        let result = prepare_device(
            &plan,
            &auth,
            ARM,
            &request,
            None,
            |_| Ok(()),
            || {
                allocated.set(true);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(!allocated.get());
        struct Check<'a>(&'a Cell<bool>);
        impl FitCheck for Check<'_> {
            fn admit(&self, invocation: &FitInvocation<'_>) -> crate::Result<FitApproval> {
                assert!(self.0.get());
                Ok(FitApproval {
                    fingerprint: invocation.fingerprint()?,
                    expires_unix: 10,
                    device_limit: invocation.budget.device_bytes,
                })
            }
        }
        let ledger_written = Cell::new(false);
        let rejected_probe = prepare_device(
            &plan,
            &auth,
            ARM,
            &request,
            Some(&Check(&ledger_written)),
            |ledger| {
                assert!(ledger.device_peak > 0);
                ledger_written.set(true);
                Ok(())
            },
            || {
                allocated.set(true);
                Err::<(), _>(crate::Error::Admission("fixture stops short of device allocation"))
            },
        );
        assert!(rejected_probe.is_err());
        assert!(allocated.get() && ledger_written.get());
    });
}

#[test]
fn checkpoint_contents() {
    let _lock = SEEDING.lock().unwrap();
    with_plan(&fixture(), |plan, auth, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state.train");
        let mut trainer = start(&plan, &auth, ARM, &path).unwrap();
        fixture_step(&mut trainer, &auth, &staged);
        let checkpoint = Checkpoint::read(&path).unwrap();
        assert_eq!(checkpoint.header.state.step, 1);
        assert_eq!(checkpoint.header.state.cursor, 2);
        assert_eq!(checkpoint.header.manifest_sha256, plan.digest());
        assert_eq!(checkpoint.header.arm, ARM);
        assert_eq!(checkpoint.header.state.rng.draws, 1);
        assert!(checkpoint.header.state.cost.work_macs > 0);
        assert!(checkpoint.tensors.iter().any(|t| t.moment_step == 1));
        assert!(checkpoint.tensors.iter().all(|t| !t.weight.is_empty()));
        let mut modified = std::fs::read(&path).unwrap();
        let index = modified.len() - 36;
        modified[index] ^= 1;
        std::fs::write(&path, &modified).unwrap();
        assert!(Checkpoint::read(&path).is_err());
    });
}

#[test]
fn torn_write() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("state");
    replace_atomic(&path, |file| std::io::Write::write_all(file, b"committed")).unwrap();
    assert!(
        replace_atomic(&path, |file| {
            std::io::Write::write_all(file, b"incomplete")?;
            Err(std::io::Error::other("synthetic interruption"))
        })
        .is_err()
    );
    assert_eq!(std::fs::read(&path).unwrap(), b"committed");
}

#[test]
fn manifest_mismatch() {
    let _lock = SEEDING.lock().unwrap();
    let mut f = fixture();
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("state");
    with_plan(&f, |plan, auth, staged| {
        let mut t = start(&plan, &auth, ARM, &path).unwrap();
        fixture_step(&mut t, &auth, &staged);
        let expired = Authority { now_unix: 100, ..auth };
        assert!(matches!(resume(&plan, &expired, ARM, &path), Err(crate::Error::Admission(_))));
    });
    f.run["seeds"]["data"] = json!(20);
    with_plan(&f, |plan, auth, _| assert!(resume(&plan, &auth, ARM, &path).is_err()));
}

#[test]
fn resume_parity() {
    let _lock = SEEDING.lock().unwrap();
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("split");
    let full = d.path().join("full");
    let mut data = fixture();
    data.run["accumulation"] = json!(2);
    with_plan(&data, |plan, auth, staged| {
        let mut first = start(&plan, &auth, ARM, &path).unwrap();
        fixture_step(&mut first, &auth, &staged);

        let mut resumed = resume(&plan, &auth, ARM, &path).unwrap();
        let mut continuous = start(&plan, &auth, ARM, &full).unwrap();
        fixture_step(&mut continuous, &auth, &staged);
        fixture_step(&mut resumed, &auth, &staged);
        fixture_step(&mut continuous, &auth, &staged);
        let split = resumed.checkpoint(&auth, &mut no_cost).unwrap();
        let mut uninterrupted = continuous.checkpoint(&auth, &mut no_cost).unwrap();
        let extra_setup = 3 * crate::accounting::JOURNAL_LIMIT + 32;
        uninterrupted.header.state.cost.reserved_write_bytes += extra_setup;
        uninterrupted.header.state.cost.write_debit_bytes += extra_setup;
        assert_eq!(split, uninterrupted);
        let actual: Vec<_> = first
            .attempts()
            .iter()
            .chain(resumed.attempts())
            .flat_map(|step| &step.samples)
            .collect();
        let expected: Vec<_> =
            continuous.attempts().iter().flat_map(|step| &step.samples).collect();
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), 8);
        let mut stale = resume(&plan, &auth, ARM, &path).unwrap();
        assert!(resumed.step(&auth, &staged, &mut no_cost).is_ok());
        assert!(stale.step(&auth, &staged, &mut no_cost).is_err());
        assert_eq!(stale.state().step, 2);
    });
}

#[test]
fn stop_reasons() {
    let _lock = SEEDING.lock().unwrap();
    with_plan(&fixture(), |plan, auth, staged| {
        let d = tempfile::tempdir().unwrap();
        for reason in [
            StopReason::Cancelled,
            StopReason::Wall,
            StopReason::Work,
            StopReason::Resource,
            StopReason::NonFiniteLoss,
            StopReason::DeviceLost,
        ] {
            let path = d.path().join(format!("{reason:?}"));
            let mut t = start(&plan, &auth, ARM, &path).unwrap();
            let before = t.state().clone();
            let polls = Cell::new(0);
            assert!(
                t.step(
                    &auth,
                    &staged,
                    &mut signal(|| {
                        polls.set(polls.get() + 1);
                        Observation {
                            stop: (polls.get() == 2).then_some(reason),
                            ..Observation::default()
                        }
                    })
                )
                .is_err()
            );
            assert_eq!(t.state(), &before);
            assert!(t.checkpoint(&auth, &mut no_cost).is_err());
            assert_eq!(t.attempts().len(), 1);
            assert_eq!(t.attempts()[0].reason, Some(reason));
        }
        assert!(start(&plan, &auth, ARM, &d.path().join("missing/state")).is_err());
    });
}

#[test]
fn evaluation_no_drift() {
    let _lock = SEEDING.lock().unwrap();
    let data = fixture();
    with_plan(&data, |plan, auth, _| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("evaluation");
        let mut t = start(&plan, &auth, ARM, &path).unwrap();
        let before = t.checkpoint(&auth, &mut no_cost).unwrap();
        let development =
            plan.stage(&auth, Purpose::Evaluate, |id, len| data.read(id, len)).unwrap();
        assert!(t.evaluate(&auth, &development, 3, 2, None, &mut no_cost).is_ok());
        let calls = Cell::new(0);
        assert!(
            t.evaluate(
                &auth,
                &development,
                3,
                9,
                Some(&mut |_| calls.set(calls.get() + 1)),
                &mut no_cost
            )
            .is_err()
        );
        assert_eq!(calls.get(), 0);
        assert_eq!(t.checkpoint(&auth, &mut no_cost).unwrap(), before);
    });
}

#[test]
fn trace_replay() {
    use super::scorer::{fixed_choice, refuses_substitution, scored};
    let model = fixed_choice(1);
    let mut seen = Vec::<DecodeRecord>::new();
    let yes = decode(&model, &[0], 1, Some(&mut |row| seen.push(row.clone()))).unwrap();
    let no = decode(&model, &[0], 1, None).unwrap();
    let negative = decode(&fixed_choice(2), &[0], 1, None).unwrap();
    assert_eq!(yes, no);
    assert_eq!(seen, yes.records);
    assert_eq!(yes.generated, [1]);
    assert_eq!(negative.generated, [2]);
    let positive = scored(1, true, false);
    assert_eq!(positive, scored(1, false, false));
    assert_eq!(positive["grade"]["final"], true);
    assert_eq!(positive["decode_mode"], "synthetic_greedy");
    assert_eq!(positive["copy_grade"]["verdict"], "correct");
    let lost = scored(2, false, false);
    assert_eq!(lost["grade"]["final"], false);
    assert_eq!(lost["copy_grade"]["verdict"], "incorrect");
    assert_eq!(lost["raw_probes"].as_object().unwrap().len(), 7);
    let discordant = scored(1, false, true);
    let challenge = &discordant["raw_probes"]["D7"];
    assert_eq!(challenge[0]["ids"], json!([1]));
    assert_eq!(challenge[1]["ids"], json!([2]));
    assert_eq!(challenge[1]["challenge"]["event"], "challenge");
    let within_output = &positive["raw_probes"]["D4"];
    assert_eq!(within_output[0]["claims"], json!([["lot", 0, 17], ["lot", 0, 25]]));
    assert_eq!(within_output[1]["claims"], json!([["lot", 0, 17]]));
    let workers = &discordant["raw_probes"]["D6"];
    assert_eq!(workers[0]["ids"], json!([1]));
    assert_eq!(workers[1]["ids"], json!([2]));
    refuses_substitution();
}

#[test]
fn work_and_effective_change_counts() {
    let _lock = SEEDING.lock().unwrap();
    with_plan(&fixture(), |plan, auth, staged| {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("state");
        let mut t = start(&plan, &auth, ARM, &path).unwrap();
        let before = t.state().clone();
        assert!(
            t.step(
                &auth,
                &staged,
                &mut signal(|| Observation {
                    stop: Some(StopReason::Cancelled),
                    ..Observation::default()
                })
            )
            .is_err()
        );
        assert_eq!(t.state(), &before);
        assert_eq!(t.attempts()[0].work.target_tokens, 0);
        let mut t = start(&plan, &auth, ARM, &path).unwrap();
        fixture_step(&mut t, &auth, &staged);
        let work = &t.state().work;
        assert!((5..=7).contains(&work.target_tokens));
        assert!(work.forward_macs > 0 && work.backward_macs > 0);
        assert!(
            work.applied_blocks > 0 && work.legal_attention_pairs > 0 && work.changed_values > 0
        );
        assert_eq!(work.replay_macs, 0);
    });
}

#[test]
fn trainable_mask_exact() {
    let _lock = SEEDING.lock().unwrap();
    let mut broad = fixture();
    broad.run["accumulation"] = json!(2);
    let dir = tempfile::tempdir().unwrap();
    let broad_work = std::cell::RefCell::new(None);
    with_plan(&broad, |plan, auth, staged| {
        let mut trainer = start(&plan, &auth, ARM, &dir.path().join("broad")).unwrap();
        fixture_step(&mut trainer, &auth, &staged);
        fixture_step(&mut trainer, &auth, &staged);
        *broad_work.borrow_mut() = Some(trainer.state().work);
    });
    broad.run["arms"][2]["mask"] = json!({"version":1,"selection":{"only":["norm.gamma"]}});
    with_plan(&broad, |plan, auth, staged| {
        let path = dir.path().join("selective");
        let mut t = start(&plan, &auth, ARM, &path).unwrap();
        let original = t.checkpoint(&auth, &mut no_cost).unwrap();
        fixture_step(&mut t, &auth, &staged);
        fixture_step(&mut t, &auth, &staged);
        let trained = t.checkpoint(&auth, &mut no_cost).unwrap();
        let reference = broad_work.borrow().unwrap();
        assert_eq!(trained.header.state.work.macs(), reference.macs());
        assert_eq!(trained.header.state.work.target_tokens, reference.target_tokens);
        assert!(trained.header.state.work.optimizer_states < reference.optimizer_states);
        for (before, after) in original.tensors.iter().zip(trained.tensors) {
            assert_eq!(before.name, after.name);
            if after.name == "norm.gamma" {
                assert_ne!(before.weight, after.weight);
                assert_eq!(after.moment_step, 2);
            } else {
                assert_eq!(*before, after);
            }
        }
    });
}

#[test]
fn loop_export_round_trip() {
    let _lock = SEEDING.lock().unwrap();
    with_plan(&fixture(), |plan, auth, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("loop.safetensors");
        let frame = dir.path().join("trainer");
        let mut trainer = start(&plan, &auth, ARM, &frame).unwrap();
        fixture_step(&mut trainer, &auth, &staged);
        let committed = std::fs::read(&frame).unwrap();
        assert!(trainer.export_weights(&auth, &frame, &mut no_cost).is_err());
        assert_eq!(std::fs::read(&frame).unwrap(), committed);
        trainer.export_weights(&auth, &path, &mut no_cost).unwrap();
        let trained = std::fs::read(&path).unwrap();
        assert!(trainer.export_weights(&auth, &path, &mut no_cost).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), trained);
        let _initialization = crate::parameters::MODEL_INITIALIZE.lock().unwrap();
        // Both edits target the actual tagged file, preserving its header and tensor extents.
        let broken = dir.path().join("broken.safetensors");
        for (needle, index, replacement) in
            [(&b"cursus-loop-v1"[..], 13, b'9'), (&b"\\\"width\\\":8"[..], 10, b'9')]
        {
            let mut altered = trained.clone();
            let offset = altered.windows(needle.len()).position(|window| window == needle).unwrap();
            altered[offset + index] = replacement;
            std::fs::write(&broken, altered).unwrap();
            assert!(
                LoopLm::load_checkpoint(&broken, burn::tensor::FloatDType::F32, &Device::flex())
                    .is_err()
            );
        }
        let config = plan.run().arm(ARM).model.clone();
        assert_eq!(LoopLm::read_checkpoint_config(&path).unwrap(), Some(config.clone()));
        let loaded =
            LoopLm::load_checkpoint(&path, burn::tensor::FloatDType::F32, &Device::flex()).unwrap();
        let tokens = &[1, 2, 3];
        let expected = trainer
            .model()
            .unwrap()
            .valid()
            .forward(tokens)
            .unwrap()
            .logits
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(
            loaded.forward(tokens).unwrap().logits.to_data().try_to_vec::<f32>().unwrap(),
            expected
        );
        let mut wrong = trainer.model().unwrap().save_weights().unwrap();
        let bad_config = cursus_model::looped::LoopConfig { ff: config.ff + 1, ..config.clone() };
        assert!(LoopLm::restore_weights(bad_config, wrong.clone(), &Device::flex()).is_err());
        wrong.version += 1;
        assert!(LoopLm::restore_weights(config, wrong, &Device::flex()).is_err());
    });
}

#[test]
fn native_import_mapping() {
    let device = Device::flex();
    let config = super::tiny(true);
    let m = crate::parameters::seeded_model(&config, &device, 1).unwrap();
    let _initialization = crate::parameters::MODEL_INITIALIZE.lock().unwrap();
    let weights = m.save_weights().unwrap();
    let native = NativeControl::restore(config.clone(), weights.clone(), &device).unwrap();
    assert_eq!(
        decode(&m, &[1, 2, 3], 2, None).unwrap(),
        decode(native.model(), &[1, 2, 3], 2, None).unwrap()
    );
    let reference = crate::parameters::weights(&m).unwrap();
    let mapped = crate::parameters::weights(native.model()).unwrap();
    assert_eq!(reference.keys().collect::<Vec<_>>(), mapped.keys().collect::<Vec<_>>());
    for (name, value) in reference {
        assert_eq!(
            value.to_data().try_to_vec::<f32>().unwrap(),
            mapped[&name].to_data().try_to_vec::<f32>().unwrap()
        );
    }
    let mut state = native.model().new_state(3, 8).unwrap();
    let schedule = config.full_schedule();
    native.model().step(&mut state, 1, schedule).unwrap();
    let snapshot = state.snapshot();
    let next = native.model().step(&mut state, 2, schedule).unwrap().logits;
    state.restore(&snapshot).unwrap();
    let rerun = native.model().step(&mut state, 2, schedule).unwrap().logits;
    assert_eq!(
        next.to_data().try_to_vec::<f32>().unwrap(),
        rerun.to_data().try_to_vec::<f32>().unwrap()
    );
    let incompatible = cursus_model::looped::LoopConfig { ff: config.ff + 1, ..config.clone() };
    assert!(NativeControl::restore(incompatible, weights.clone(), &device).is_err());
    let mut invalid = weights;
    invalid.tensors.truncate(invalid.tensors.len() / 2);
    assert!(NativeControl::restore(config, invalid, &device).is_err());
}

#[test]
fn native_control_labelled() {
    assert_ne!(NativeStatus::Initialized, NativeStatus::Pretrained);
    assert_ne!(NativeStatus::Unavailable, NativeStatus::Initialized);
    assert_eq!(NativeStatus::available(None), NativeStatus::Unavailable);
}

#[test]
fn cancellation_after_checkpoint_flush_preserves_frame_and_charge() {
    let _lock = SEEDING.lock().unwrap();
    with_plan(&fixture(), |plan, auth, staged| {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state");
        let mut t = start(&plan, &auth, ARM, &path).unwrap();
        fixture_step(&mut t, &auth, &staged);
        let committed = std::fs::read(&path).unwrap();
        let polls = Cell::new(0);
        let failure = t.step(
            &auth,
            &staged,
            &mut signal(|| {
                polls.set(polls.get() + 1);
                Observation {
                    stop: (polls.get() == 5).then_some(StopReason::Cancelled),
                    cost: crate::ledger::Cost { spend_microusd: 17, ..Default::default() },
                    ..Default::default()
                }
            }),
        );
        assert!(matches!(failure, Err(crate::Error::Stop(StopReason::Cancelled))));
        assert_eq!(committed, std::fs::read(&path).unwrap());
        assert_eq!(t.attempts().last().unwrap().work.changed_values, 0);
        assert_eq!(t.state().step, 1);
        let mut resumed = resume(&plan, &auth, ARM, &path).unwrap();
        fixture_step(&mut resumed, &auth, &staged);
        assert_eq!(resumed.state().cost.spend_microusd, 17);
    });
}

#[test]
fn old_fit_receipts_cannot_be_replayed_for_the_same_invocation_label() {
    struct Replay(std::cell::RefCell<Option<String>>);
    impl FitCheck for Replay {
        fn admit(&self, invocation: &FitInvocation<'_>) -> crate::Result<FitApproval> {
            let mut remembered = self.0.borrow_mut();
            let fingerprint = if let Some(old) = &*remembered {
                old.clone()
            } else {
                let fresh = invocation.fingerprint()?;
                *remembered = Some(fresh.clone());
                fresh
            };
            Ok(FitApproval {
                fingerprint,
                expires_unix: 100,
                device_limit: invocation.budget.device_bytes,
            })
        }
    }
    with_plan(&fixture(), |plan, authority, _| {
        let request = FitRequest {
            invocation: "duplicate-label",
            device_index: 0,
            batch: 2,
            tokens: 8,
            resume: false,
            purpose: Purpose::Train,
            extra_host_bytes: 0,
        };
        let check = Replay(std::cell::RefCell::new(None));
        let reached = Cell::new(0);
        for _ in 0..2 {
            assert!(
                prepare_device(
                    &plan,
                    &authority,
                    ARM,
                    &request,
                    Some(&check),
                    |_| Ok(()),
                    || {
                        reached.set(reached.get() + 1);
                        Err::<(), _>(crate::Error::Admission("fixture stops short of allocation"))
                    }
                )
                .is_err()
            );
        }
        assert_eq!(reached.get(), 1);
    });
}

#[test]
fn final_evaluation_charges_survive_restart_and_limit_next_evaluation() {
    let mut data = fixture();
    data.run["ceilings"]["fixed_shared_middle"]["spend_microusd"] = json!(50);
    with_plan(&data, |plan, auth, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("eval");
        let mut trainer = start(&plan, &auth, ARM, &path).unwrap();
        fixture_step(&mut trainer, &auth, &staged);
        let original = std::fs::read(&path).unwrap();
        let development = trainer
            .stage(&auth, Purpose::Evaluate, |id, len| data.read(id, len), &mut no_cost)
            .unwrap();
        trainer
            .evaluate(&auth, &development, 3, 2, None, &mut |phase| {
                Ok(Observation {
                    cost: crate::ledger::Cost {
                        spend_microusd: u64::from(phase == ObservationPhase::Terminal) * 37,
                        ..Default::default()
                    },
                    ..Observation::default()
                })
            })
            .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), original);
        let mut trainer = resume(&plan, &auth, ARM, &path).unwrap();
        let tokens = Cell::new(0);
        let result = trainer.evaluate(
            &auth,
            &development,
            3,
            2,
            Some(&mut |_| tokens.set(tokens.get() + 1)),
            &mut |_| {
                Ok(Observation {
                    cost: crate::ledger::Cost { spend_microusd: 14, ..Default::default() },
                    ..Observation::default()
                })
            },
        );
        assert!(matches!(result, Err(crate::Error::Stop(StopReason::Resource))));
        assert_eq!(tokens.get(), 0);
        let log =
            crate::ledger::evidence::AttemptLog::read(&plan, &auth, ARM, [2, 8], &path).unwrap();
        let evaluation: Vec<_> = log
            .records()
            .iter()
            .filter(|row| row.operation == crate::state::Operation::Evaluate)
            .collect();
        assert_eq!(evaluation.len(), 2);
        assert_eq!(evaluation[0].cost.spend_microusd, 37);
        assert!(evaluation[0].cost.work_macs > 0);
        assert_eq!(evaluation[1].cost.spend_microusd, 14);
        assert_eq!(evaluation[1].cost.work_macs, 0);
        assert!(evaluation[1].samples.is_empty());
        assert_eq!(std::fs::read(&path).unwrap(), original);
    });
}

#[test]
fn withdrawal_on_first_or_final_decode_token_disarms_session() {
    struct Revocable<'a> {
        live: &'a Cell<bool>,
        snapshot: Authority<'a>,
    }
    impl AuthorityProvider for Revocable<'_> {
        fn current(&self) -> crate::Result<Authority<'_>> {
            let grants = if self.live.get() { self.snapshot.grants } else { &[] };
            Ok(Authority { grants, ..self.snapshot })
        }
    }

    let data = fixture();
    for withdraw_after in [1, 4] {
        with_plan(&data, |plan, auth, staged| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("state");
            let mut trainer = start(&plan, &auth, ARM, &path).unwrap();
            fixture_step(&mut trainer, &auth, &staged);
            let development = trainer
                .stage(&auth, Purpose::Evaluate, |id, len| data.read(id, len), &mut no_cost)
                .unwrap();
            let live = Cell::new(true);
            let calls = Cell::new(0);
            let approval = Revocable { live: &live, snapshot: auth };
            let denied = trainer.evaluate(
                &approval,
                &development,
                3,
                2,
                Some(&mut |_| {
                    calls.set(calls.get() + 1);
                    if calls.get() == withdraw_after {
                        live.set(false);
                    }
                }),
                &mut no_cost,
            );
            assert!(matches!(denied, Err(crate::Error::Admission(_))));
            assert_eq!(calls.get(), withdraw_after);
            live.set(true);
            assert!(trainer.checkpoint(&approval, &mut no_cost).is_err());
            assert!(trainer.step(&approval, &staged, &mut no_cost).is_err());
            assert!(
                trainer
                    .export_weights(&approval, &dir.path().join("export"), &mut no_cost)
                    .is_err()
            );
            assert_eq!(trainer.state().step, 1);
        });
    }
}

#[test]
fn staging_charges_partial_reader_activity_without_delivering_a_range() {
    use std::io::Cursor;

    with_plan(&fixture(), |plan, auth, _| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stage");
        let mut train = start(&plan, &auth, ARM, &path).unwrap();
        let short =
            train.stage(&auth, Purpose::Train, |_, _| Ok(Cursor::new(vec![0; 4])), &mut no_cost);
        assert!(matches!(short, Err(crate::Error::Admission(_))));
        let log =
            crate::ledger::evidence::AttemptLog::read(&plan, &auth, ARM, [2, 8], &path).unwrap();
        let row = log.records().last().unwrap();
        assert_eq!(row.operation, crate::state::Operation::Stage);
        assert_eq!(row.cost.input_read_bytes, 4);
        assert_eq!(row.cost.staged_bytes, 4);
        assert!(row.samples.is_empty());
    });
}
