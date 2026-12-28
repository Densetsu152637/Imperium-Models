use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use serde_json::{Value, json};

use crate::{
    Error, Result,
    admission::{Authority, AuthorityProvider, Plan, TrustedGrant},
    manifest::{ArmId, sha256},
    state::StopReason,
    tests::fixtures::{Fixture, fixture},
    trainer::{Observation, ObservationPhase, RunIo, Trainer},
};

use super::super::{
    Backend, FitApproval, FitCheck, FitInvocation, FitRoute, ProbeObservation, ProbePhase,
    ProbeShape, VerifiedFit,
    policy::{Audit, Binding, Boundary, Live, Monitor, Permit, Policy, Window},
    reference::{Driver, Reference, ReferenceSet, canonical},
    resources::{Bytes, Pressure, Workload},
    schedule::ScheduleLimits,
    trials::{PhaseReceipt, TrialStep},
};

pub(super) const ARM: ArmId = ArmId::FixedSharedMiddle;
pub(super) const TRAIN: ProbeShape = ProbeShape { batch: 2, tokens: 8 };
pub(super) const D4: &str = "4444444444444444444444444444444444444444444444444444444444444444";
pub(super) const D5: &str = "5555555555555555555555555555555555555555555555555555555555555555";
const D6: &str = "6666666666666666666666666666666666666666666666666666666666666666";
pub(super) const RESERVE: Bytes = Bytes { device: 10, host: 20, storage: 30 };

pub(super) fn data() -> Fixture {
    fixture()
}

pub(super) fn reference(
    fixture: &Fixture,
    route: FitRoute,
    backend: Backend,
    shape: ProbeShape,
    resume: bool,
    workload: &Workload,
) -> Reference {
    // Read the frozen synthetic control before installing the preregistration. The expected case
    // is constructed independently of FitInvocation and its production projection.
    let source = fixture.plan().unwrap();
    let run = source.run();
    Reference {
        version: 1,
        protocol_revision: "pilot-1".into(),
        protocol_sha256: "1".repeat(64),
        code_revision: "code-1".into(),
        driver: driver(),
        control_sha256: "3".repeat(64),
        arm_sha256: canonical(run.arm(ARM)).unwrap(),
        schedule_sha256: canonical(&(
            run.schedule,
            1usize,
            run.optimizer,
            run.precision,
            8usize,
            3usize,
        ))
        .unwrap(),
        work_revision: "cursus-baseline-macs-v1".into(),
        seeds_sha256: canonical(&crate::manifest::Seeds { weights: 14, data: 17, timing: 23 })
            .unwrap(),
        case_sha256: canonical(&crate::manifest::Trial {
            task: "literal-copy".into(),
            source: "synthetic-pack".into(),
            length: 5,
            repeat: 0,
        })
        .unwrap(),
        input_sha256: run.input_sha256.clone(),
        evidence_sha256: run.evidence_sha256.clone(),
        receipt_sha256: run.receipt_sha256.clone(),
        route,
        backend,
        batch: shape.batch,
        tokens: shape.tokens,
        resume,
        workload_sha256: canonical(workload).unwrap(),
        trial_step: None,
    }
}

pub(super) fn driver() -> Driver {
    Driver { executable_sha256: D4.into(), driver_sha256: D5.into(), tolerances_sha256: D6.into() }
}

pub(super) fn install(data: &mut Fixture, references: &[Reference]) -> Vec<u8> {
    let bytes =
        serde_json::to_vec(&ReferenceSet { version: 1, cases: references.to_vec() }).unwrap();
    pin(data, &bytes);
    bytes
}

pub(super) fn pin(data: &mut Fixture, references: &[u8]) {
    data.run["preregistration_sha256"] = json!(sha256(references));
}

pub(super) fn steps(
    data: &Fixture,
    route: FitRoute,
    shapes: &[ProbeShape],
    workload: &Workload,
) -> Vec<Reference> {
    let series_sha256 = canonical(&(route, shapes)).unwrap();
    shapes
        .iter()
        .enumerate()
        .map(|(index, &shape)| {
            let mut case = reference(data, route, Backend::Cuda, shape, false, workload);
            case.trial_step = Some(TrialStep { series_sha256: series_sha256.clone(), index });
            case
        })
        .collect()
}

#[derive(Clone)]
pub(super) struct Clock(Arc<AtomicU64>);

impl Clock {
    fn new(seconds: u64) -> Self {
        Self(Arc::new(AtomicU64::new(seconds)))
    }

    pub(super) fn set(&self, seconds: u64) {
        self.0.store(seconds, Ordering::Relaxed);
    }

    pub(super) fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

pub(super) struct Source<'a> {
    snapshot: Authority<'a>,
    pub now: Clock,
    pub withdrew: Cell<bool>,
}

impl AuthorityProvider for Source<'_> {
    fn current(&self) -> Result<Authority<'_>> {
        let grants = if self.withdrew.get() { &[] } else { self.snapshot.grants };
        Ok(Authority { grants, now_unix: self.now.get(), ..self.snapshot })
    }
}

pub(super) fn with_plan<T>(data: &Fixture, f: impl FnOnce(&Plan, &Source<'_>) -> T) -> T {
    let plan = data.plan().unwrap();
    let mut pins = data.pins();
    pins.preregistration_sha256 = plan.run().preregistration_sha256.clone();
    pins.protocol_sha256 = plan.run().protocol_sha256.clone();
    pins.code_revision = plan.run().code_revision.clone();
    let grant = data.grant_bytes();
    let digest = sha256(&grant);
    let grants = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
    let authority = Source {
        snapshot: Authority { pins: &pins, grants: &grants, now_unix: 5 },
        now: Clock::new(5),
        withdrew: Cell::new(false),
    };
    f(&plan, &authority)
}

pub(super) fn no_cost(_: ObservationPhase) -> Result<Observation> {
    Ok(Observation::default())
}

pub(super) fn open(
    plan: &Plan,
    auth: &Source<'_>,
    fit: &Fit,
    file: &Path,
    resume: bool,
) -> Result<Trainer> {
    let io = RunIo { checkpoint: file, observe: &mut no_cost };
    if resume {
        Trainer::resume_cpu(plan, auth, ARM, fit, io, |_| Ok(()))
    } else {
        Trainer::start_cpu(plan, auth, ARM, fit, io, |_| Ok(()))
    }
}

pub(super) struct Fit(VerifiedFit);

impl FitCheck for Fit {
    fn admit(&self, _: &FitInvocation<'_>) -> Result<FitApproval> {
        panic!("strict path invoked caller-authored legacy hook")
    }

    fn verified_fit(&self) -> Option<&VerifiedFit> {
        Some(&self.0)
    }
}

pub(super) fn pressure() -> Pressure {
    Pressure {
        transfers: Bytes::default(),
        pinned_buffers: Bytes::default(),
        fragmentation: Bytes::default(),
        cache_churn: Bytes::default(),
        interrupted_writes: Bytes::default(),
        harness: Bytes::default(),
        workers: vec![],
        simultaneous_workers: 0,
    }
}

pub(super) fn monitor() -> Arc<Sim> {
    Arc::new(Sim(Mutex::new(Events {
        live: Live {
            window: Window {
                lease_sha256: D4.into(),
                device_sha256: D6.into(),
                starts_unix: 4,
                ends_unix: 25,
                generation: 1,
            },
            observed_unix: 5,
            driver: driver(),
            clocks: Some([0, 0]),
            available: Some(Bytes { device: u64::MAX, host: u64::MAX, storage: u64::MAX }),
            observed: Some(Bytes::default()),
            pressure: Some(pressure()),
            required_spill: false,
            exclusive: true,
            monitored: true,
            cancelled: false,
            device_lost: false,
            withdrawn: false,
            update_allowed: true,
        },
        allocations: 0,
        phases: vec![],
        faults: None,
        failure_signals: vec![],
        wire_cap_ms: None,
        after_warmup: None,
        warmup_ms: 1,
        measured_fault: None,
        crossing: None,
        loss_at: None,
        audit: vec![],
        last: None,
        replay: false,
        used: BTreeSet::new(),
        failed: BTreeSet::new(),
        poisoned: None,
        completed: BTreeMap::new(),
    })))
}

pub(super) fn policy(sim: &Arc<Sim>, references: Vec<u8>, workload: Workload) -> Policy {
    let window = sim.edit(|events| events.live.window.clone());
    Policy {
        references,
        driver: driver(),
        workload,
        reserve: RESERVE,
        window,
        ceiling: Bytes { device: u64::MAX, host: u64::MAX, storage: u64::MAX },
        schedule: ScheduleLimits {
            resumes: 2,
            stages: 4,
            evaluations: 1,
            captures: 1,
            exports: 1,
            failed_steps: 1,
        },
        savings: vec![],
        enabled: vec![],
        monitor: sim.clone(),
        selected: None,
    }
}

pub(super) fn seal(policy: Policy) -> Fit {
    Fit(VerifiedFit::from_policy(policy))
}

pub(super) struct Sim(Mutex<Events>);

impl Sim {
    pub(super) fn completed_probes(&self) -> usize {
        self.edit(|state| state.completed.values().sum())
    }

    pub(super) fn edit<T>(&self, f: impl FnOnce(&mut Events) -> T) -> T {
        f(&mut self.0.lock().unwrap())
    }

    pub(super) fn recover(&self) {
        self.edit(|state| {
            state.live.window.generation += 1;
            state.live.window.lease_sha256 = D5.into();
            state.live.device_lost = false;
            state.poisoned = None;
        });
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum MeasuredFault {
    AboveLimit,
    TimedOut,
}

pub(super) struct Events {
    pub live: Live,
    pub allocations: usize,
    pub phases: Vec<ProbePhase>,
    pub faults: Option<StopReason>,
    pub failure_signals: Vec<bool>,
    pub wire_cap_ms: Option<u64>,
    pub after_warmup: Option<Bytes>,
    pub warmup_ms: u64,
    pub measured_fault: Option<MeasuredFault>,
    pub crossing: Option<(Boundary, Clock, u64, bool)>,
    pub loss_at: Option<Boundary>,
    pub audit: Vec<Audit>,
    pub last: Option<Binding>,
    pub replay: bool,
    used: BTreeSet<String>,
    failed: BTreeSet<String>,
    poisoned: Option<u64>,
    completed: BTreeMap<String, usize>,
}

impl Monitor for Sim {
    fn survey(&self, _: &Binding, boundary: Boundary) -> Result<Live> {
        Ok(self.edit(|state| {
            let mut live = state.live.clone();
            live.device_lost |= state.poisoned.is_some() || state.loss_at == Some(boundary);
            if state.loss_at == Some(boundary) {
                state.loss_at = None;
            }
            if state.crossing.as_ref().is_some_and(|(at, ..)| *at == boundary) {
                let (_, clock, now, refresh) = state.crossing.take().unwrap();
                clock.set(now);
                if refresh {
                    live.observed_unix = now;
                    state.live.observed_unix = now;
                }
            }
            live
        }))
    }

    fn consume(&self, binding: &Binding) -> Result<Permit> {
        self.edit(|state| {
            if state.failed.contains(&binding.configuration)
                || !state.used.insert(binding.invocation.clone())
            {
                return Err(Error::Admission("failed shape or consumed invocation"));
            }
            if let Some(step) = &binding.trial_step
                && state
                    .completed
                    .get(binding.series_scope_sha256.as_ref().unwrap())
                    .copied()
                    .unwrap_or(0)
                    != step.index
            {
                return Err(Error::Admission("previous probe has not completed"));
            }
            let approved = if state.replay { state.last.clone().unwrap() } else { binding.clone() };
            state.last = Some(approved.clone());
            Ok(Permit { binding: approved, expires_unix: 24 })
        })
    }

    fn journal(&self, result: Audit) -> Result<()> {
        self.edit(|state| state.audit.push(result));
        Ok(())
    }

    fn failed(&self, binding: &Binding, poison: bool) {
        self.edit(|state| {
            state.failed.insert(binding.configuration.clone());
            state.failure_signals.push(poison);
            if poison {
                state.poisoned = Some(binding.window.generation);
            }
        });
    }

    fn probe(&self, _: &Binding, phase: ProbePhase, sent_ms: u64, _: u64) -> Result<PhaseReceipt> {
        Ok(self.edit(|state| {
            state.phases.push(phase);
            if phase == ProbePhase::Warmup
                && let Some(available) = state.after_warmup.take()
            {
                state.live.available = Some(available);
            }
            let sent_ms = sent_ms.min(state.wire_cap_ms.unwrap_or(u64::MAX));
            let sent_ms = if phase == ProbePhase::Measured && state.measured_fault.is_some() {
                sent_ms.min(100)
            } else {
                sent_ms
            };
            let (elapsed_ms, timed_out) = match phase {
                ProbePhase::Warmup => (state.warmup_ms, false),
                ProbePhase::Measured => match state.measured_fault {
                    Some(MeasuredFault::AboveLimit) => (sent_ms + 1, false),
                    Some(MeasuredFault::TimedOut) => (1, true),
                    None => (1, false),
                },
            };
            let observed = ProbeObservation {
                device_peak: 1,
                host_peak: 1,
                storage_peak: 1,
                elapsed_ms,
                spilled: false,
                stop: state.faults.take(),
            };
            PhaseReceipt { observed, sent_ms, timed_out }
        }))
    }

    fn complete_probe(&self, binding: &Binding) -> Result<()> {
        self.edit(|state| {
            *state
                .completed
                .entry(binding.series_scope_sha256.as_ref().unwrap().clone())
                .or_default() += 1;
        });
        Ok(())
    }

    fn allocate(&self) -> Result<()> {
        self.edit(|state| state.allocations += 1);
        Ok(())
    }
}

pub(super) fn exported<T>(
    name: &str,
    boundary: &str,
    presented: Value,
    result: &Result<T>,
    audit: &[Audit],
    effects: Value,
) {
    println!(
        "{}",
        json!({
            "version": 1, "record": "princeps_fit_case", "case": name, "boundary": boundary,
            "presented": presented,
            "observed": { "allowed": result.is_ok(), "refusal": result.as_ref().err().map(ToString::to_string) },
            "receipts": audit, "effects": effects,
        })
    );
}
