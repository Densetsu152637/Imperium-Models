use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use burn::backend::ExecutionError;

use crate::looped::MiddleWeights;
use crate::looped::offload::health::{PrimaryHealth, PrimaryOwned};
use crate::looped::offload::worker::RowKind;
use crate::looped::offload::{OffloadError, SplitExecution, VocabularyPlacement};

use super::Hooks;
use super::fixture::{Fixture, SUFFIX, close, values};

#[derive(Clone, Copy, Debug)]
enum Fault {
    Named,
    Numeric,
    Poisoned,
    NamedPanic,
    OrdinaryPanic,
    Recoverable,
}

impl Fault {
    fn report(self) -> Result<(), ExecutionError> {
        match self {
            Self::Named => {
                Err(ExecutionError::with_context("copy failed: CUDA_ERROR_ILLEGAL_ADDRESS"))
            }
            Self::Numeric => Err(ExecutionError::generic("copy failed with status 702")),
            Self::Poisoned => {
                Err(ExecutionError::device_poisoned("no driver status in this diagnostic"))
            }
            Self::NamedPanic => panic!("copy failed\nCUDA_ERROR_CONTEXT_IS_DESTROYED"),
            Self::OrdinaryPanic => panic!("ordinary primary assertion"),
            Self::Recoverable => Err(ExecutionError::generic("copy failed with status 701")),
        }
    }

    fn expected(self, worker_dies: bool) -> Severity {
        match self {
            Self::Named | Self::Numeric | Self::Poisoned | Self::NamedPanic => Severity::Lost,
            Self::OrdinaryPanic => Severity::Panicked,
            Self::Recoverable if worker_dies => Severity::Worker,
            Self::Recoverable => Severity::Recoverable,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Severity {
    Lost,
    Panicked,
    Worker,
    Recoverable,
}

fn severity(error: OffloadError) -> Severity {
    match error {
        OffloadError::DeviceLost(_) => Severity::Lost,
        OffloadError::PrimaryPanicked(_) => Severity::Panicked,
        OffloadError::WorkerStopped => Severity::Worker,
        OffloadError::Transfer(_) => Severity::Recoverable,
        other => panic!("unexpected classification: {other}"),
    }
}

#[test]
fn split_loss_classification() {
    let fixture = Fixture::new(MiddleWeights::Shared);
    for fault in [
        Fault::Named,
        Fault::Numeric,
        Fault::Poisoned,
        Fault::NamedPanic,
        Fault::OrdinaryPanic,
        Fault::Recoverable,
    ] {
        check_report(&fixture, fault, false);
    }
    check_report(&fixture, Fault::Named, true);
    check_report(&fixture, Fault::Recoverable, true);

    let health = PrimaryHealth::default();
    let drops = Cell::new(0);
    let guard = PrimaryOwned::new(DropProbe(&drops), &health);
    let error =
        health.sync_result(|| Err(ExecutionError::generic("scripted failed sync"))).unwrap_err();
    assert_eq!(severity(error), Severity::Lost);
    assert_no_device_use(&health, Severity::Lost);
    drop(guard);
    assert_eq!(drops.get(), 0);
}

fn check_report(fixture: &Fixture, fault: Fault, worker_dies: bool) {
    let armed = AtomicBool::new(true);
    let cpu_replies = Arc::new(AtomicUsize::new(0));
    let hooks = Hooks {
        primary_read: Some(Arc::new(move || {
            if armed.swap(false, Ordering::AcqRel) { fault.report() } else { Ok(()) }
        })),
        cpu_reply: Some(Arc::new({
            let cpu_replies = cpu_replies.clone();
            move |reply| {
                if reply.kind == RowKind::Logits {
                    cpu_replies.fetch_add(1, Ordering::Release);
                    assert!(!worker_dies, "injected CPU worker death");
                }
            }
        })),
        ..Hooks::default()
    };
    let mut model = fixture.mixed(
        VocabularyPlacement::Split { cpu_suffix: SUFFIX, execution: SplitExecution::Concurrent },
        hooks,
    );
    let cancel = AtomicBool::new(false);
    let mut state = model.new_state(12, 4).unwrap();
    model.step(&mut state, 0, false, &cancel).unwrap();
    let origin = state.inner.tokens().back().unwrap().lead.origin();
    let drops = Cell::new(0);
    let guard = PrimaryOwned::new(DropProbe(&drops), &model.health);

    let error = model.step(&mut state, 2, true, &cancel).unwrap_err();
    let expected = fault.expected(worker_dies);
    assert_eq!(severity(error), expected, "{fault:?}, CPU death {worker_dies}");
    assert_eq!(cpu_replies.load(Ordering::Acquire), 1);
    assert_eq!(model.stats().joins, 0);
    assert_eq!(state.position(), 1);
    assert!(state.inner.tokens().back().unwrap().lead.origin().matches(&origin));

    drop(guard);
    assert_eq!(drops.get(), if expected == Severity::Lost { 0 } else { 1 });
    if expected == Severity::Recoverable {
        let ordinary = fixture.ordinary();
        let mut reference = ordinary.new_state(12, 4).unwrap();
        ordinary.step(&mut reference, 0, fixture.schedule).unwrap();
        let expected_row = ordinary.step(&mut reference, 2, fixture.schedule).unwrap();
        let retry = model.step(&mut state, 2, true, &cancel).unwrap().unwrap();
        close(&retry, &values(&expected_row.logits));
        assert_eq!(state.position(), 2);
        return;
    }
    assert!(model.worker.is_none());
    if matches!(expected, Severity::Lost | Severity::Panicked) {
        assert_no_device_use(&model.health, expected);
    }
    let stats = model.stats();
    assert_eq!(severity(model.step(&mut state, 2, true, &cancel).unwrap_err()), expected);
    assert_eq!(model.stats(), stats);
    assert_eq!(state.position(), 1);
}

fn assert_no_device_use(health: &PrimaryHealth, expected: Severity) {
    let device_calls = Cell::new(0);
    let error = health
        .sync_result(|| {
            device_calls.set(device_calls.get() + 1);
            Ok(())
        })
        .unwrap_err();
    assert_eq!(device_calls.get(), 0);
    assert_eq!(severity(error), expected);
}

struct DropProbe<'a>(&'a Cell<usize>);

impl Drop for DropProbe<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}
