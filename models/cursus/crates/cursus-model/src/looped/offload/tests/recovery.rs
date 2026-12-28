use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use burn::backend::ExecutionError;

use crate::looped::MiddleWeights;
use crate::looped::offload::{OffloadError, SplitExecution, VocabularyPlacement};

use super::Hooks;
use super::fixture::{Fixture, SEAM, SUFFIX, close, values};
use crate::looped::offload::worker::RowKind;

const CPU_ENTERED: u8 = 1;
const PRIMARY_ENTERED: u8 = 2;
const CPU_FINISHED: u8 = 4;
const PRIMARY_FINISHED: u8 = 8;
const RELEASE_CPU: u8 = 16;
const WAIT: Duration = Duration::from_secs(5);

#[derive(Default)]
struct Rendezvous {
    flags: Mutex<u8>,
    changed: Condvar,
}

impl Rendezvous {
    fn mark(&self, flag: u8) {
        *self.flags.lock().unwrap() |= flag;
        self.changed.notify_all();
    }

    fn wait(&self, flag: u8) -> Result<(), OffloadError> {
        let flags = self.flags.lock().unwrap();
        let (flags, _) =
            self.changed.wait_timeout_while(flags, WAIT, |flags| *flags & flag == 0).unwrap();
        if *flags & flag == 0 {
            return Err(OffloadError::Reply("branch rendezvous timed out"));
        }
        Ok(())
    }
}

fn concurrent() -> VocabularyPlacement {
    VocabularyPlacement::Split { cpu_suffix: SUFFIX, execution: SplitExecution::Concurrent }
}

#[test]
fn split_overlap_and_recovery() {
    let fixture = Fixture::new(MiddleWeights::Shared);
    verify_overlap(&fixture, true);
    verify_overlap(&fixture, false);
    for injection in
        [Interrupt::Cancel, Interrupt::CancelPrefill, Interrupt::Transfer, Interrupt::Lost]
    {
        verify_interrupt(&fixture, injection);
    }
    for fault in [
        ReplyFault::StalePosition,
        ReplyFault::StaleSerial,
        ReplyFault::StaleRequest,
        ReplyFault::Pass,
        ReplyFault::Short,
        ReplyFault::Range,
        ReplyFault::Failed,
        ReplyFault::Panic,
    ] {
        verify_reply_fault(&fixture, fault);
    }
}

fn verify_overlap(fixture: &Fixture, cpu_first: bool) {
    let gate = Arc::new(Rendezvous::default());
    let hooks = Hooks {
        cpu_compute: Some(Arc::new({
            let gate = gate.clone();
            move || {
                gate.mark(CPU_ENTERED);
                gate.wait(PRIMARY_ENTERED)?;
                if !cpu_first {
                    gate.wait(PRIMARY_FINISHED)?;
                }
                Ok(())
            }
        })),
        primary_compute: Some(Arc::new({
            let gate = gate.clone();
            move || {
                gate.mark(PRIMARY_ENTERED);
                gate.wait(CPU_ENTERED)?;
                if cpu_first {
                    gate.wait(CPU_FINISHED)?;
                }
                Ok(())
            }
        })),
        cpu_reply: Some(Arc::new({
            let gate = gate.clone();
            move |_| gate.mark(CPU_FINISHED)
        })),
        primary_complete: Some(Arc::new({
            let gate = gate.clone();
            move || {
                gate.mark(PRIMARY_FINISHED);
                Ok(())
            }
        })),
        ..Hooks::default()
    };
    let mut model = fixture.mixed(concurrent(), hooks);
    let mut state = model.new_state(1, 4).unwrap();
    let scores = model.step(&mut state, 0, true, &AtomicBool::new(false)).unwrap().unwrap();
    let ordinary = fixture.ordinary();
    let mut reference = ordinary.new_state(1, 4).unwrap();
    let expected = ordinary.step(&mut reference, 0, fixture.schedule).unwrap();
    close(&scores, &values(&expected.logits));
    assert_eq!(state.position(), 1);
    assert_eq!(model.stats().joins, 1);
    assert_eq!(
        *gate.flags.lock().unwrap(),
        CPU_ENTERED | PRIMARY_ENTERED | CPU_FINISHED | PRIMARY_FINISHED
    );
}

#[derive(Clone, Copy, Debug)]
enum Interrupt {
    Cancel,
    CancelPrefill,
    Transfer,
    Lost,
}

fn verify_interrupt(fixture: &Fixture, injection: Interrupt) {
    let gate = Arc::new(Rendezvous::default());
    let cancel = Arc::new(AtomicBool::new(false));
    let armed = Arc::new(AtomicBool::new(true));
    let hooks = Hooks {
        cpu_compute: Some(Arc::new({
            let gate = gate.clone();
            move || {
                gate.mark(CPU_ENTERED);
                gate.wait(RELEASE_CPU)
            }
        })),
        primary_read: Some(Arc::new({
            let gate = gate.clone();
            let cancel = cancel.clone();
            move || {
                if !armed.swap(false, Ordering::AcqRel) {
                    return Ok(());
                }
                gate.wait(CPU_ENTERED)
                    .map_err(|error| ExecutionError::generic(error.to_string()))?;
                // The real hidden transfer and the primary logit read occurred.
                // The worker still holds the pending job and cannot complete until released.
                let result = match injection {
                    Interrupt::Cancel | Interrupt::CancelPrefill => {
                        cancel.store(true, Ordering::Release);
                        Ok(())
                    }
                    Interrupt::Transfer => {
                        Err(ExecutionError::generic("injected readback failure"))
                    }
                    Interrupt::Lost => {
                        Err(ExecutionError::generic("cuMemcpy failed with status 702"))
                    }
                };
                gate.mark(RELEASE_CPU);
                result
            }
        })),
        ..Hooks::default()
    };
    let mut model = fixture.mixed(concurrent(), hooks);
    let mut state = model.new_state(7, 4).unwrap();
    assert!(model.step(&mut state, 0, false, &cancel).unwrap().is_none());
    let snapshot = model.snapshot(&state).unwrap();
    cancel.store(true, Ordering::Release);
    let prior = model.stats();
    assert!(matches!(model.step(&mut state, 1, true, &cancel), Err(OffloadError::Cancelled)));
    assert_eq!(prior, model.stats());
    cancel.store(false, Ordering::Release);
    let prefill = matches!(injection, Interrupt::CancelPrefill);
    let error = if prefill {
        model.prefill(&mut state, &[SEAM - 1, SEAM], &cancel).unwrap_err()
    } else {
        model.step(&mut state, SEAM, true, &cancel).unwrap_err()
    };
    match injection {
        Interrupt::Cancel | Interrupt::CancelPrefill => {
            assert!(matches!(error, OffloadError::Cancelled))
        }
        Interrupt::Transfer => assert!(matches!(error, OffloadError::Transfer(_))),
        Interrupt::Lost => assert!(matches!(error, OffloadError::DeviceLost(_))),
    }
    assert_eq!(state.position(), if prefill { 2 } else { 1 });
    assert_eq!(model.stats().cpu_projections, 1);
    assert_eq!(model.stats().joins, 0);
    if matches!(injection, Interrupt::Lost) {
        assert!(model.worker.is_none());
        assert!(matches!(model.restore(&mut state, &snapshot), Err(OffloadError::DeviceLost(_))));
        let stats = model.stats();
        assert!(matches!(
            model.step(&mut state, 2, true, &cancel),
            Err(OffloadError::DeviceLost(_))
        ));
        assert_eq!(stats, model.stats());
        return;
    }
    cancel.store(false, Ordering::Release);
    let prefix: &[usize] = if prefill { &[0, SEAM - 1] } else { &[0] };
    assert_retry(fixture, &mut model, &mut state, prefix, SEAM);
    assert_eq!(model.stats().joins, 1);
}

#[derive(Clone, Copy)]
enum ReplyFault {
    StalePosition,
    StaleSerial,
    StaleRequest,
    Pass,
    Short,
    Range,
    Failed,
    Panic,
}

fn verify_reply_fault(fixture: &Fixture, fault: ReplyFault) {
    let once = AtomicBool::new(true);
    let hooks = Hooks {
        cpu_reply: Some(Arc::new(move |reply| {
            if reply.kind != RowKind::Logits || !once.swap(false, Ordering::AcqRel) {
                return;
            }
            match fault {
                ReplyFault::StalePosition => reply.ticket.position -= 1,
                ReplyFault::StaleSerial => reply.ticket.serial -= 1,
                ReplyFault::StaleRequest => reply.ticket.request += 1,
                ReplyFault::Pass => reply.ticket.schedule.readout += 1,
                ReplyFault::Short => {
                    reply.result.as_mut().unwrap().values.pop();
                }
                ReplyFault::Range => reply.result.as_mut().unwrap().first_id += 1,
                ReplyFault::Failed => {
                    reply.result = Err(OffloadError::Reply("injected CPU failure"))
                }
                ReplyFault::Panic => panic!("injected worker panic"),
            }
        })),
        ..Hooks::default()
    };
    let mut model = fixture.mixed(concurrent(), hooks);
    let mut state = model.new_state(7, 4).unwrap();
    let cancel = AtomicBool::new(false);
    assert!(model.step(&mut state, 0, false, &cancel).unwrap().is_none());
    let result = model.step(&mut state, 2, true, &cancel);
    assert_eq!(state.position(), 1);
    assert_eq!(state.request(), 7);
    assert_eq!(model.stats().committed_tokens, 1);
    assert_eq!(model.stats().joins, 0);
    if matches!(fault, ReplyFault::Panic) {
        assert!(matches!(result, Err(OffloadError::WorkerStopped)));
        assert!(model.worker.is_none());
        assert!(matches!(
            model.step(&mut state, 2, false, &cancel),
            Err(OffloadError::WorkerStopped)
        ));
    } else {
        assert!(matches!(result, Err(OffloadError::Reply(_))));
        assert_retry(fixture, &mut model, &mut state, &[0], 2);
    }
}

fn assert_retry(
    fixture: &Fixture,
    model: &mut crate::looped::offload::OffloadLm,
    state: &mut crate::looped::offload::OffloadState,
    prefix: &[usize],
    token: usize,
) {
    let ordinary = fixture.ordinary();
    let mut reference = ordinary.new_state(7, 4).unwrap();
    ordinary.prefill(&mut reference, prefix, fixture.schedule).unwrap();
    let expected = ordinary.step(&mut reference, token, fixture.schedule).unwrap();
    let actual = model.step(state, token, true, &AtomicBool::new(false)).unwrap().unwrap();
    close(&actual, &values(&expected.logits));
    assert_eq!(state.position(), prefix.len() + 1);
}
