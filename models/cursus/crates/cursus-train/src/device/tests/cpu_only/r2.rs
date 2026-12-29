use std::{
    cell::Cell,
    fs,
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    time::Duration,
};

use crate::{
    Error, Result,
    admission::{Authority, AuthorityProvider, Purpose},
    checkpoint::{Checkpoint, ExpectedFrame, LockedJournal},
    cpu_fit_control::{Fault as Control, take_boundary},
    device::{receiver::connect_pinned, session::CPU_ALLOCATIONS},
    state::{Observation, ObservationPhase, StopReason},
    trainer::{RunIo, Trainer, effects::effects},
};

use super::super::{signed, support::D4};
use super::{ARM, Case, Fault, data, no_cost, with_plan};

// The 12 MB capacities include 30 kB RAM and 40 kB storage reserve
// plus independent simultaneous worker pressure of 4096 bytes of RAM.
const RAM: u64 = 12_000_000 - 30_000 - 4096;
const STORAGE: u64 = 12_000_000 - 40_000;
const LOWER_CAPACITIES: [[u64; 2]; 2] = [[11_999_999, 12_000_000], [12_000_000, 11_999_999]];

fn exact_peak(_: ObservationPhase) -> Result<Observation> {
    Ok(Observation { host_bytes: RAM, ssd_bytes: STORAGE, ..Observation::default() })
}

#[test]
fn cpu_fit_live_and_terminal_peaks_respect_pressure_and_reserves() {
    for phase in [ObservationPhase::Live, ObservationPhase::Terminal] {
        for (ram, storage) in [(RAM, STORAGE), (RAM + 1, STORAGE), (RAM, STORAGE + 1)] {
            let case = Case::new();
            case.run(|plan, authority| {
                let fit = case.issuer.connect().unwrap();
                let mut trainer = case.open(plan, authority, &fit, false).unwrap();
                let stage = trainer
                    .stage(
                        authority,
                        Purpose::Train,
                        |digest, size| case.data.read(digest, size),
                        &mut no_cost,
                    )
                    .unwrap();
                let before = trainer.state().clone();
                let counts = effects();
                let mut reported_peak = false;
                let step = trainer.step(authority, &stage, &mut |at| {
                    Ok(if at == phase {
                        reported_peak = true;
                        Observation {
                            host_bytes: ram,
                            ssd_bytes: storage,
                            cost: crate::accounting::Cost {
                                ssd_write_bytes: 17,
                                ..Default::default()
                            },
                            ..Observation::default()
                        }
                    } else {
                        Observation::default()
                    })
                });
                assert!(reported_peak, "step did not reach the selected peak observation");
                let record = trainer.attempts().last().unwrap();
                assert_eq!(record.cost.ssd_write_bytes, 17);
                assert!(record.cost.write_debit_bytes >= record.cost.reserved_write_bytes);
                if ram == RAM && storage == STORAGE {
                    step.unwrap();
                    assert_eq!(effects().publish, counts.publish + 1);
                } else {
                    match step {
                        Err(Error::Stop(StopReason::Resource)) => {}
                        Err(error) => panic!("unrelated observed-peak denial: {error:?}"),
                        Ok(()) => {
                            assert_eq!(effects().publish, counts.publish + 1);
                            assert_eq!(trainer.state().step, before.step + 1);
                            panic!("{phase:?} peak at [{ram}, {storage}]");
                        }
                    }
                    assert_eq!(trainer.state(), &before);
                    assert_eq!(effects().publish, counts.publish);
                    if phase == ObservationPhase::Live {
                        assert_eq!(effects().forward, counts.forward);
                    }
                }
            });
        }
    }
}

fn settled_peak_dimension(available: [u64; 2]) -> Control {
    if available == LOWER_CAPACITIES[0] { Control::KeepRam } else { Control::KeepStorage }
}

fn after_settled_peak<T>(result: Result<T>, operation: &str, available: [u64; 2]) -> T {
    match result {
        Ok(value) => value,
        Err(error @ Error::Stop(StopReason::Resource))
            if take_boundary(settled_peak_dimension(available)) =>
        {
            panic!("{operation} at {available:?}: {error:?}");
        }
        Err(error) => panic!("unrelated {operation} failure after settlement: {error:?}"),
    }
}

#[test]
fn cpu_fit_checkpoints_after_settled_step_peaks() {
    for available in LOWER_CAPACITIES {
        let case = Case::new();
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            let mut trainer = case.open(plan, authority, &fit, false).unwrap();
            let ledger = trainer.memory_ledger();
            assert!(ledger.host_peak < RAM && ledger.ssd_peak < STORAGE);
            let stage = trainer
                .stage(
                    authority,
                    Purpose::Train,
                    |digest, size| case.data.read(digest, size),
                    &mut no_cost,
                )
                .unwrap();
            trainer.step(authority, &stage, &mut exact_peak).unwrap();
            let committed = fs::read(&case.path).unwrap();
            let published = effects().publish;

            case.issuer.edit(|state| state.available_bytes = Some(available));
            let _ = take_boundary(settled_peak_dimension(available));
            let checkpoint = after_settled_peak(
                trainer.checkpoint(authority, &mut no_cost),
                "checkpoint",
                available,
            );
            assert_eq!(&checkpoint.header.state, trainer.state());
            assert_eq!(checkpoint.header.state.step, 1);
            assert_eq!(effects().publish, published);
            assert_eq!(fs::read(&case.path).unwrap(), committed);
        });
    }
}

#[test]
fn cpu_fit_steps_after_settled_staging_peaks() {
    for available in LOWER_CAPACITIES {
        let case = Case::new();
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            let mut trainer = case.open(plan, authority, &fit, false).unwrap();
            let stage = trainer
                .stage(
                    authority,
                    Purpose::Train,
                    |digest, size| case.data.read(digest, size),
                    &mut exact_peak,
                )
                .unwrap();
            let published = effects().publish;

            case.issuer.edit(|state| state.available_bytes = Some(available));
            let _ = take_boundary(settled_peak_dimension(available));
            after_settled_peak(trainer.step(authority, &stage, &mut no_cost), "step", available);
            let checkpoint = Checkpoint::read(&case.path).unwrap();
            assert_eq!(&checkpoint.header.state, trainer.state());
            assert_eq!(checkpoint.header.state.step, 1);
            assert_eq!(effects().publish, published + 1);
        });
    }
}

#[test]
fn cpu_fit_refuses_lower_capacity_before_step_publication() {
    let [lower_ram, lower_storage] = LOWER_CAPACITIES;
    for (peak_phase, available) in [
        (ObservationPhase::Live, lower_ram),
        (ObservationPhase::Live, lower_storage),
        (ObservationPhase::Terminal, lower_ram),
        (ObservationPhase::Terminal, lower_storage),
    ] {
        let case = Case::new();
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            let mut trainer = case.open(plan, authority, &fit, false).unwrap();
            let stage = trainer
                .stage(
                    authority,
                    Purpose::Train,
                    |digest, size| case.data.read(digest, size),
                    &mut no_cost,
                )
                .unwrap();
            trainer.step(authority, &stage, &mut no_cost).unwrap();
            let before = trainer.state().clone();
            let committed = fs::read(&case.path).unwrap();
            let published = effects().publish;

            let mut surveys_at_terminal = None;
            let step = trainer.step(authority, &stage, &mut |at| {
                if at == ObservationPhase::Terminal {
                    // Meter this receipt against the previous survey. Only the next
                    // signed survey sees the lower capacity.
                    surveys_at_terminal = Some(case.issuer.edit(|state| {
                        state.available_bytes = Some(available);
                        state.surveys
                    }));
                }
                if at == peak_phase { exact_peak(at) } else { no_cost(at) }
            });
            let refreshed_surveys = case.issuer.edit(|state| state.surveys);
            assert!(refreshed_surveys > surveys_at_terminal.unwrap());
            match step {
                Err(Error::Stop(StopReason::Resource)) => {}
                Err(error) => panic!("unrelated lower-capacity denial: {error:?}"),
                Ok(()) => {
                    assert_eq!(effects().publish, published + 1);
                    assert_eq!(trainer.state().step, before.step + 1);
                    assert_ne!(fs::read(&case.path).unwrap(), committed);
                    panic!("{peak_phase:?} at {available:?}");
                }
            }
            assert_eq!(trainer.state(), &before);
            assert_eq!(effects().publish, published);
            assert_eq!(fs::read(&case.path).unwrap(), committed);
        });
    }
}

#[test]
fn cpu_fit_precharges_incremental_dense_work_above_the_observed_floor() {
    let control = Case::new();
    let batch = control.run(|plan, authority| {
        let fit = control.issuer.connect().unwrap();
        let mut trainer = control.open(plan, authority, &fit, false).unwrap();
        control.train_once(&mut trainer, authority).unwrap();
        control.train_once(&mut trainer, authority).unwrap();
        trainer.attempts()[1].work.macs()
    });
    assert!(batch > 1);
    for short in [0, 1] {
        let case = Case::new();
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            let mut trainer = case.open(plan, authority, &fit, false).unwrap();
            let stage = trainer
                .stage(
                    authority,
                    Purpose::Train,
                    |digest, size| case.data.read(digest, size),
                    &mut no_cost,
                )
                .unwrap();
            trainer.step(authority, &stage, &mut no_cost).unwrap();
            let prior = trainer.state().clone();
            let carried = prior.cost.work_macs;
            assert!(carried > 0);
            let limit = plan.run().budget(ARM).work_macs;
            let floor = limit - carried - batch + short;
            let counts = effects();
            let result = trainer.step(authority, &stage, &mut |_| {
                Ok(Observation {
                    cost: crate::accounting::Cost { work_macs: floor, ..Default::default() },
                    ..Observation::default()
                })
            });
            let record = trainer.attempts().last().unwrap();
            if short == 0 {
                result.unwrap();
                assert_eq!(effects().forward, counts.forward + 1);
                assert_eq!(record.cost.work_macs, limit - carried);
                assert_eq!(trainer.state().cost.work_macs, limit);
                assert!(matches!(
                    trainer.step(authority, &stage, &mut no_cost),
                    Err(Error::Stop(StopReason::Work))
                ));
                assert_eq!(effects().forward, counts.forward + 1);
            } else {
                assert!(matches!(result, Err(Error::Stop(StopReason::Work))));
                assert_eq!(effects().forward, counts.forward);
                assert_eq!(record.cost.work_macs, floor);
                assert!(record.cost.write_debit_bytes > 0);
                assert_eq!(trainer.state(), &prior);
            }
        });
    }
}

#[test]
fn cpu_fit_reconciles_lost_replies_without_duplicate_debits() {
    for (fault, applied, replay) in [
        (Fault::MissingStepSettlement, false, false),
        (Fault::LostAppliedSettlement, true, false),
        (Fault::PanicAfterSettlement, true, false),
        (Fault::WrongSettlementBinding, true, false),
        (Fault::ReplaySettlement, false, true),
    ] {
        let case = Case::new();
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            let mut trainer = case.open(plan, authority, &fit, false).unwrap();
            if replay {
                case.train_once(&mut trainer, authority).unwrap();
            }
            let previously_applied = case.issuer.edit(|state| state.steps);
            case.issuer.fault(fault);
            assert!(case.train_once(&mut trainer, authority).is_err());
            let lineage = case.issuer.edit(|state| state.lineage().to_owned());
            let counts = effects();
            assert!(trainer.checkpoint(authority, &mut no_cost).is_err());
            assert_eq!(effects(), counts);
            assert_eq!(
                case.issuer.edit(|state| state.steps),
                previously_applied + usize::from(applied)
            );
            assert_eq!(case.issuer.edit(|state| state.failures), 1);
            drop(trainer);

            let durable_frame = fs::read(&case.path).unwrap();
            let debit = LockedJournal::open_profile(
                &case.path,
                plan,
                ARM,
                [2, 8],
                ExpectedFrame::Any,
                Some(&lineage),
            )
            .unwrap()
            .journal
            .cost()
            .write_debit_bytes;

            case.issuer.rotate();
            case.issuer.edit(|state| state.defer_reconciliation = true);
            case.issuer.fault(Fault::None);
            let verifier = case.issuer.connect().unwrap();
            let allocations = CPU_ALLOCATIONS.with(Cell::get);
            assert!(case.open(plan, authority, &verifier, true).is_err());
            assert_eq!(case.issuer.edit(|state| state.restores.len()), 0);
            assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
            case.issuer.rotate();
            case.issuer.edit(|state| {
                state.defer_reconciliation = false;
                state.independently_resolved = true;
            });
            let new_verifier = case.issuer.connect().unwrap();
            let resumed = case.open(plan, authority, &new_verifier, true).unwrap();
            let history = case.issuer.edit(|state| state.reconciliations.last().unwrap().clone());
            assert_eq!(history["settled"]["write_debit_bytes"], debit);
            assert_eq!(resumed.state().step, (previously_applied + 1) as u64);
            assert_eq!(case.issuer.edit(|state| state.steps), previously_applied + 1);
            assert_eq!(fs::read(&case.path).unwrap(), durable_frame);
        });
    }
}

#[test]
fn cpu_fit_restricted_staging_cannot_be_transferred_to_v1() {
    let case = Case::new();
    let mut legacy_data = data();
    legacy_data.run = case.data.run.clone();
    legacy_data.grant = case.data.grant.clone();
    // V1 pins its reference set in the run. V2 pins producer positions in that slot.
    let legacy = signed::issuer(&mut legacy_data);
    assert_eq!(legacy_data.grant_bytes(), case.data.grant_bytes());
    let restricted = case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        trainer
            .stage(
                authority,
                Purpose::Train,
                |digest, bytes| case.data.read(digest, bytes),
                &mut no_cost,
            )
            .unwrap()
    });

    with_plan(&legacy_data, |plan, authority| {
        let start = |name| {
            let fit = connect_pinned(D4, legacy.clone(), legacy.anchor()).unwrap();
            Trainer::start_cpu(
                plan,
                authority,
                ARM,
                &fit,
                RunIo { checkpoint: &case.path.with_file_name(name), observe: &mut no_cost },
                |_| Ok(()),
            )
            .unwrap()
        };
        let mut refused = start("legacy-restricted.ckp");
        let counts = effects();
        let _ = take_boundary(Control::LegacyStaging);
        let crossed = match refused.step(authority, &restricted, &mut no_cost) {
            Err(Error::Admission("CPU FIT staging belongs to another session")) => false,
            Err(Error::Admission("staged plan or purpose differs"))
                if take_boundary(Control::LegacyStaging) =>
            {
                true
            }
            Err(error) => panic!("unrelated legacy staging denial: {error:?}"),
            Ok(()) => {
                assert!(effects().sample > counts.sample);
                assert_eq!(refused.state().step, 1);
                true
            }
        };
        assert!(!crossed, "legacy sampler crossed the CPU staging boundary");
        assert_eq!(effects().sample, counts.sample);
        assert_eq!(effects().forward, counts.forward);
        assert_eq!(refused.state().step, 0);

        let mut source = start("legacy-stage.ckp");
        let ordinary = source
            .stage(
                authority,
                Purpose::Train,
                |digest, bytes| case.data.read(digest, bytes),
                &mut no_cost,
            )
            .unwrap();
        drop(source);
        let mut recipient = start("legacy-reuse.ckp");
        recipient.step(authority, &ordinary, &mut no_cost).unwrap();
        assert_eq!(recipient.state().step, 1);
    });
}

#[test]
fn cpu_fit_rereads_the_exact_frame_after_reconciliation_before_allocation() {
    let case = Case::new();
    case.run(|plan, authority| {
        let fit = case.issuer.connect().unwrap();
        let mut trainer = case.open(plan, authority, &fit, false).unwrap();
        case.train_once(&mut trainer, authority).unwrap();
        let old = fs::read(&case.path).unwrap();
        case.train_once(&mut trainer, authority).unwrap();
        assert_eq!(Checkpoint::read(&case.path).unwrap().header.state.step, 2);
        drop(trainer);
        case.issuer.rotate();
        let fresh = case.issuer.connect().unwrap();
        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        let swapped = Cell::new(false);
        let result = Trainer::resume_cpu(
            plan,
            authority,
            ARM,
            &fresh,
            RunIo {
                checkpoint: &case.path,
                observe: &mut |phase| {
                    if phase == ObservationPhase::Live && !swapped.get() {
                        fs::write(&case.path, &old)?;
                        swapped.set(true);
                    }
                    no_cost(phase)
                },
            },
            |_| Ok(()),
        );
        assert!(swapped.get());
        match result {
            Err(Error::Admission("resume frame changed during its locked read")) => {}
            Err(error) => panic!("unrelated reread denial: {error:?}"),
            Ok(resumed) => {
                assert_eq!(resumed.state().step, 1);
                assert!(CPU_ALLOCATIONS.with(Cell::get) > allocations);
                panic!("restored the replaced frame");
            }
        }
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
        assert_eq!(case.issuer.edit(|state| state.restores.len()), 1);
    });
}

#[derive(Clone, Copy)]
enum Revocation {
    Sample,
    Apply,
    Publish,
}

struct WhileRevoking<'a> {
    inner: &'a dyn AuthorityProvider,
    remaining: Cell<Option<usize>>,
    triggered: Cell<bool>,
    request: SyncSender<()>,
    confirmed: Receiver<()>,
}

impl AuthorityProvider for WhileRevoking<'_> {
    fn current(&self) -> Result<Authority<'_>> {
        if let Some(remaining) = self.remaining.get() {
            if remaining == 1 {
                self.remaining.set(None);
                self.triggered.set(true);
                self.request.send(()).map_err(|_| Error::Admission("revocation barrier closed"))?;
                self.confirmed
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(|_| Error::Admission("revocation barrier timed out"))?;
            } else {
                self.remaining.set(Some(remaining - 1));
            }
        }
        self.inner.current()
    }
}

#[test]
fn cpu_fit_final_issuer_decision_observes_withdrawal_during_the_input_callback() {
    for point in [Revocation::Sample, Revocation::Apply, Revocation::Publish] {
        let case = Case::new();
        case.run(|plan, authority| {
            let fit = case.issuer.connect().unwrap();
            let mut trainer = case.open(plan, authority, &fit, false).unwrap();
            let stage = trainer
                .stage(
                    authority,
                    Purpose::Train,
                    |digest, size| case.data.read(digest, size),
                    &mut no_cost,
                )
                .unwrap();
            trainer.step(authority, &stage, &mut no_cost).unwrap();
            let prior = trainer.state().clone();
            let frame = fs::read(&case.path).unwrap();
            let counts = effects();
            let accepted = std::thread::scope(|scope| {
                let (request, ingress) = sync_channel(1);
                let (egress, confirmed) = sync_channel(1);
                let issuer = &case.issuer;
                let worker = scope.spawn(move || {
                    ingress.recv_timeout(Duration::from_secs(5)).unwrap();
                    issuer.edit(|state| state.withdraw = true);
                    egress.send(()).unwrap();
                });
                let authority = WhileRevoking {
                    inner: authority,
                    remaining: Cell::new(None),
                    triggered: Cell::new(false),
                    request,
                    confirmed,
                };
                let armed = Cell::new(false);
                let result = trainer.step(&authority, &stage, &mut |phase| {
                    let countdown = match (point, phase) {
                        // Step use, initial update, sampler use, partition check, last CPU FIT check.
                        (Revocation::Sample, ObservationPhase::Live) => Some(5),
                        (Revocation::Apply, ObservationPhase::Live)
                            if effects().forward > counts.forward =>
                        {
                            Some(2)
                        }
                        (Revocation::Publish, ObservationPhase::Terminal) => Some(2),
                        _ => None,
                    };
                    if let Some(countdown) = countdown
                        && !armed.replace(true)
                    {
                        authority.remaining.set(Some(countdown));
                    }
                    no_cost(phase)
                });
                worker.join().unwrap();
                assert!(authority.triggered.get());
                match result {
                    Err(Error::Admission("independent CPU FIT approval was withdrawn")) => false,
                    Err(error) => panic!("unrelated revocation denial: {error:?}"),
                    Ok(()) => true,
                }
            });
            if matches!(point, Revocation::Publish) && accepted {
                assert_eq!(effects().publish, counts.publish + 1);
                assert_eq!(trainer.state().step, prior.step + 1);
                assert_ne!(fs::read(&case.path).unwrap(), frame);
                panic!("published after withdrawal in the authority callback");
            }
            if matches!(point, Revocation::Sample) {
                assert_eq!(effects().sample, counts.sample);
            }
            if !matches!(point, Revocation::Publish) {
                assert_eq!(effects().apply, counts.apply);
            }
            assert!(!accepted, "unexpected completion after sample or apply withdrawal");
            assert_eq!(effects().publish, counts.publish);
            assert_eq!(trainer.state(), &prior);
            assert_eq!(fs::read(&case.path).unwrap(), frame);
        });
    }
}
