use std::cell::Cell;

use serde_json::json;

use crate::{
    Error,
    admission::{Authority, Plan, StagedShards},
    checkpoint::Checkpoint,
    ledger::Cost,
    manifest::ArmId,
    state::{Observation, StopReason},
    trainer::Trainer,
};

use super::{
    fixtures::fixture,
    life::{no_cost, resume, signal, start, with_plan},
};

const ARM: ArmId = ArmId::FixedSharedMiddle;

fn plain(trainer: &mut Trainer, auth: &Authority<'_>, staged: &StagedShards) -> crate::Result<()> {
    trainer.step(auth, staged, &mut no_cost)
}

#[test]
fn actual_ceilings_stop_without_retry() {
    for (name, value, signal, reason) in [
        ("work_macs", 1, Observation::default(), StopReason::Work),
        (
            "wall_ms",
            10,
            Observation { cost: Cost { wall_ms: 11, ..Cost::default() }, ..Observation::default() },
            StopReason::Wall,
        ),
        (
            "spend_microusd",
            10,
            Observation {
                cost: Cost { spend_microusd: 11, ..Cost::default() },
                ..Observation::default()
            },
            StopReason::Resource,
        ),
        (
            "host_bytes",
            12_000_000,
            Observation { host_bytes: 12_000_001, ..Observation::default() },
            StopReason::Resource,
        ),
    ] {
        let mut data = fixture();
        data.run["ceilings"]["fixed_shared_middle"][name] = json!(value);
        with_plan(&data, |plan, auth, staged| {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("state");
            let mut trainer = start(&plan, &auth, ARM, &path).unwrap();
            let result = trainer.step(&auth, &staged, &mut |_| Ok(signal));
            assert!(matches!(result,Err(Error::Stop(found)) if found == reason));
            assert!(!path.exists());
            assert_eq!(trainer.attempts()[0].work.changed_values, 0);
            assert_eq!(trainer.attempts()[0].work.macs(), 0);
            assert!(plain(&mut trainer, &auth, &staged).is_err());
            assert_eq!(trainer.attempts().len(), 1);
        });
    }
}

#[test]
fn charge_before_first_frame_is_included_in_late_success() {
    with_plan(&fixture(), |plan, auth, staged| {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state");
        let mut first = start(&plan, &auth, ARM, &path).unwrap();
        let denied = first.step(
            &auth,
            &staged,
            &mut signal(|| Observation {
                stop: Some(StopReason::Cancelled),
                cost: Cost { spend_microusd: 11, ..Cost::default() },
                ..Observation::default()
            }),
        );
        assert!(matches!(denied, Err(Error::Stop(StopReason::Cancelled))));
        assert!(!path.exists());
        let mut second = start(&plan, &auth, ARM, &path).unwrap();
        let polls = Cell::new(0);
        second
            .step(
                &auth,
                &staged,
                &mut signal(|| {
                    let now = polls.get() + 1;
                    polls.set(now);
                    Observation {
                        cost: Cost {
                            spend_microusd: if now == 5 { 17 } else { 0 },
                            ..Cost::default()
                        },
                        ..Observation::default()
                    }
                }),
            )
            .unwrap();
        assert_eq!(second.state().cost.spend_microusd, 28);
        assert_eq!(Checkpoint::read(&path).unwrap().header.state.cost.spend_microusd, 28);
        assert_eq!(second.attempts()[0].sequence, 4);
    });
}

#[test]
fn corrupt_history_refuses_without_touching_the_frame() {
    with_plan(&fixture(), |plan, auth, staged| {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state");
        let journal = directory.path().join("state.attempts.json");
        let mut trainer = start(&plan, &auth, ARM, &path).unwrap();
        plain(&mut trainer, &auth, &staged).unwrap();
        let original = std::fs::read(&path).unwrap();
        let history = std::fs::read(&journal).unwrap();
        std::fs::write(&journal, &history[..history.len() - 1]).unwrap();
        assert!(matches!(resume(&plan, &auth, ARM, &path), Err(Error::Journal(_))));
        assert_eq!(std::fs::read(&path).unwrap(), original);
        std::fs::write(&journal, &history).unwrap();
        assert!(resume(&plan, &auth, ARM, &path).is_ok());
    });
}

#[test]
fn frame_replacement_at_the_same_step_is_refused() {
    with_plan(&fixture(), |plan, auth, staged| {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state");
        let other = directory.path().join("other");
        let mut baseline = start(&plan, &auth, ARM, &path).unwrap();
        plain(&mut baseline, &auth, &staged).unwrap();
        let mut replacement = start(&plan, &auth, ARM, &other).unwrap();
        replacement
            .step(
                &auth,
                &staged,
                &mut signal(|| Observation {
                    cost: Cost { spend_microusd: 7, ..Cost::default() },
                    ..Observation::default()
                }),
            )
            .unwrap();
        std::fs::copy(&other, &path).unwrap();
        assert!(Checkpoint::read(&path).is_ok());
        assert!(plain(&mut baseline, &auth, &staged).is_err());
        assert!(baseline.attempts().iter().all(|attempt| attempt.reason.is_none()));
        assert!(matches!(resume(&plan, &auth, ARM, &path), Err(Error::Journal(_))));
    });
}

#[test]
fn cpu_memory_peaks_are_host_resident() {
    let data = fixture();
    let plan: Plan = data.plan().unwrap();
    let analytical = crate::ledger::MemoryLedger::calculate(plan.run().arm(ARM), 1, 1000).unwrap();
    let host = analytical.clone().on_host().unwrap();
    assert_eq!(host.device_peak, 0);
    assert!(host.host_peak >= analytical.host_peak + analytical.device_peak);
    let limit = crate::manifest::Budget {
        host_bytes: analytical.host_peak,
        device_bytes: analytical.device_peak,
        ..plan.run().budget(ARM)
    };
    assert!(!host.fits(limit));
}

#[test]
fn exhausted_write_ceiling_stops_before_checkpoint_work() {
    let mut data = fixture();
    let plan = data.plan().unwrap();
    let peak = crate::ledger::MemoryLedger::calculate(plan.run().arm(ARM), 2, 8).unwrap();
    data.run["ceilings"]["fixed_shared_middle"]["ssd_write_bytes"] =
        json!(peak.step_write_reservation().unwrap() + 3 * crate::accounting::JOURNAL_LIMIT + 32);
    with_plan(&data, |plan, auth, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state");
        let mut trainer = start(&plan, &auth, ARM, &path).unwrap();
        plain(&mut trainer, &auth, &staged).unwrap();
        let before = std::fs::read(&path).unwrap();
        let observations = Cell::new(0);
        assert!(matches!(
            trainer.step(
                &auth,
                &staged,
                &mut signal(|| {
                    observations.set(observations.get() + 1);
                    Observation::default()
                })
            ),
            Err(Error::Stop(StopReason::Resource))
        ));
        assert_eq!(observations.get(), 0);
        assert_eq!(trainer.state().step, 1);
        assert_eq!(trainer.attempts().len(), 1);
        assert_eq!(std::fs::read(&path).unwrap(), before);
    });
}

#[test]
fn valid_checksum_cannot_bypass_counter_or_second_moment_checks() {
    with_plan(&fixture(), |plan, auth, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("previous");
        let mut trainer = start(&plan, &auth, ARM, &path).unwrap();
        plain(&mut trainer, &auth, &staged).unwrap();
        let original = Checkpoint::read(&path).unwrap();
        let wrong = dir.path().join("forged");
        let mut counter = original.clone();
        counter.header.state.cursor += 1;
        counter.stage(&wrong).unwrap().seal(counter.header).unwrap().publish(&wrong).unwrap();
        assert!(Checkpoint::read_bound(&wrong, Some((&plan, ARM, [2, 8]))).is_err());

        let mut moment = original;
        moment.tensors.iter_mut().find(|item| !item.second.is_empty()).unwrap().second[0] =
            (-1.0f32).to_bits();
        moment.stage(&wrong).unwrap().seal(moment.header).unwrap().publish(&wrong).unwrap();
        assert!(Checkpoint::read_bound(&wrong, Some((&plan, ARM, [2, 8]))).is_err());
    });
}

#[test]
fn denied_publication_lock_does_not_append_history() {
    with_plan(&fixture(), |plan, auth, staged| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state");
        let mut trainer = start(&plan, &auth, ARM, &path).unwrap();
        let journal = dir.path().join("state.attempts.json");
        let before = std::fs::read(&journal).unwrap();
        let lock =
            std::fs::OpenOptions::new().write(true).open(dir.path().join("state.lock")).unwrap();
        lock.try_lock().unwrap();
        assert!(matches!(plain(&mut trainer, &auth, &staged), Err(Error::Admission(_))));
        assert!(trainer.attempts().is_empty());
        assert_eq!(std::fs::read(journal).unwrap(), before);
    });
}

#[test]
fn terminal_observer_panics_and_failed_sync_stops_without_losing_work() {
    use crate::state::ObservationPhase;
    use crate::trainer::TestFault;

    for terminal_available in [true, false] {
        with_plan(&fixture(), |plan, auth, staged| {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("state");
            let mut train = start(&plan, &auth, ARM, &path).unwrap();
            plain(&mut train, &auth, &staged).unwrap();
            let initial = std::fs::read(&path).unwrap();
            train.fault = Some(TestFault::Sync);
            let result = train.step(&auth, &staged, &mut |phase| {
                if phase == ObservationPhase::Terminal {
                    assert!(terminal_available, "fixture terminal observer panic");
                    return Ok(Observation {
                        cost: Cost { spend_microusd: 14, ..Cost::default() },
                        ..Observation::default()
                    });
                }
                no_cost(phase)
            });
            assert!(matches!(result, Err(Error::Stop(StopReason::DeviceLost))));
            assert_eq!(StopReason::DeviceLost.exit_code(), 88);
            assert!(train.attempts().last().unwrap().work.backward_macs > 0);
            assert_eq!(train.attempts().last().unwrap().work.changed_values, 0);
            assert_eq!(std::fs::read(&path).unwrap(), initial);
            assert!(train.checkpoint(&auth, &mut no_cost).is_err());
            let reopened = resume(&plan, &auth, ARM, &path);
            if terminal_available {
                let mut resumed = reopened.unwrap();
                plain(&mut resumed, &auth, &staged).unwrap();
                assert_eq!(resumed.state().cost.spend_microusd, 14);
            } else {
                assert!(matches!(reopened, Err(Error::Journal(_))));
                assert!(
                    crate::ledger::evidence::AttemptLog::read(&plan, &auth, ARM, [2, 8], &path)
                        .is_err()
                );
            }
        });
    }
}

#[test]
fn actual_nonfinite_second_batch_and_staging_io_leave_the_frame_intact() {
    use crate::state::ObservationPhase;
    use crate::trainer::TestFault;

    let mut data = fixture();
    data.run["accumulation"] = json!(2);
    for (fault, expected) in [
        (TestFault::NonfiniteSecond, StopReason::NonFiniteLoss),
        (TestFault::StageIo, StopReason::Checkpoint),
        (TestFault::Directory, StopReason::Checkpoint),
    ] {
        with_plan(&data, |plan, auth, staged| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("state");
            let mut train = start(&plan, &auth, ARM, &path).unwrap();
            plain(&mut train, &auth, &staged).unwrap();
            let before = std::fs::read(&path).unwrap();
            let ordinary_work = train.attempts()[0].work;
            train.fault = Some(fault);
            let result = train.step(&auth, &staged, &mut |phase| {
                let mut receipt = Observation::default();
                if phase == ObservationPhase::Terminal {
                    receipt.cost.spend_microusd = 19;
                }
                Ok(receipt)
            });
            let row = train.attempts().last().unwrap();
            if fault == TestFault::Directory {
                assert!(result.is_ok());
                assert_eq!(train.durability(), crate::checkpoint::Durability::DirectoryUnconfirmed);
                assert_eq!(train.state().step, 2);
                assert_ne!(std::fs::read(&path).unwrap(), before);
            } else {
                assert!(matches!(result, Err(Error::Stop(reason)) if reason == expected));
                assert_eq!(std::fs::read(&path).unwrap(), before);
                assert_eq!(row.work.changed_values, 0);
                if fault == TestFault::NonfiniteSecond {
                    assert!(row.work.forward_macs > 0);
                    assert!((0..ordinary_work.backward_macs).contains(&row.work.backward_macs));
                }
            }
            assert!(train.checkpoint(&auth, &mut no_cost).is_err());
            let mut resumed = resume(&plan, &auth, ARM, &path).unwrap();
            plain(&mut resumed, &auth, &staged).unwrap();
            assert_eq!(resumed.state().cost.spend_microusd, 19);
        });
    }
}
