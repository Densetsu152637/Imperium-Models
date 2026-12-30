use std::sync::{Arc, Mutex};

use ring::signature::{Ed25519KeyPair, KeyPair};
use serde_json::{Value, json};

use crate::{
    Error, Result,
    admission::Purpose,
    manifest::sha256,
    trainer::{RunIo, Trainer},
};

use super::{
    super::{
        Backend, FitReply, FitRoute, FitTransport, ProbeShape, TrialPlan,
        policy::{Binding, Live},
        receiver::{Configuration, connect_pinned},
        resources::Workload,
    },
    support::{ARM, D4, D5, TRAIN, data, install, monitor, no_cost, policy, reference, with_plan},
};

#[derive(Clone, Copy)]
pub(super) enum Fault {
    None,
    WrongSelector,
    ExpiredResponse,
    Disconnected,
    ReplayPermit,
    Withdrawn,
    LostAtUse,
    DeniedUpdate,
    DeniedRestore,
    LostAtSample,
    WithdrawAtPublication,
    WithdrawAfterAllocations(usize),
    WithdrawAfterSamples(usize),
}

pub(super) struct AuthorityFixture {
    key: Ed25519KeyPair,
    configuration: Value,
    selected: bool,
    telemetry: Live,
    mode: Mutex<Mode>,
}

struct Mode {
    fault: Fault,
    permit: Option<Binding>,
    grants: usize,
    failures: Vec<(String, bool)>,
    restores: Vec<Value>,
    surveys: Vec<Value>,
}

impl AuthorityFixture {
    fn new(configuration: Configuration, telemetry: Live) -> Arc<Self> {
        Self::configured(serde_json::to_value(configuration).unwrap(), telemetry, false)
    }

    pub(super) fn selected(configuration: Value, telemetry: Live) -> Arc<Self> {
        Self::configured(configuration, telemetry, true)
    }

    fn configured(configuration: Value, telemetry: Live, selected: bool) -> Arc<Self> {
        Arc::new(Self {
            key: Ed25519KeyPair::from_seed_unchecked(&[17u8; 32]).unwrap(),
            configuration,
            selected,
            telemetry,
            mode: Mutex::new(Mode {
                fault: Fault::None,
                permit: None,
                grants: 0,
                failures: vec![],
                restores: vec![],
                surveys: vec![],
            }),
        })
    }

    pub(super) fn anchor(&self) -> [u8; 32] {
        self.key.public_key().as_ref().try_into().unwrap()
    }

    pub(super) fn fault(&self, fault: Fault) {
        self.mode.lock().unwrap().fault = fault;
    }

    pub(super) fn restores(&self) -> Vec<Value> {
        self.mode.lock().unwrap().restores.clone()
    }

    pub(super) fn surveys(&self) -> Vec<Value> {
        self.mode.lock().unwrap().surveys.clone()
    }
}

impl FitTransport for AuthorityFixture {
    fn exchange(&self, bytes: &[u8]) -> Result<FitReply> {
        let request: Value = serde_json::from_slice(bytes).unwrap();
        assert_eq!(request["version"], 1);
        assert_eq!(request["process"], std::process::id());
        assert_eq!(request["selector"], D4);
        let value = &request["payload"];
        let mut mode = self.mode.lock().unwrap();
        let payload = match request["operation"].as_str().unwrap() {
            "configure" if !self.selected => self.configuration.clone(),
            "configure_selected" if self.selected => self.configuration.clone(),
            "survey" => {
                let withdraw = match mode.fault {
                    Fault::WithdrawAfterAllocations(accepted) => {
                        mode.surveys
                            .iter()
                            .filter(|boundary| boundary.as_str() == Some("allocation"))
                            .count()
                            >= accepted
                    }
                    Fault::WithdrawAfterSamples(accepted) => {
                        mode.surveys
                            .iter()
                            .filter(|boundary| boundary.as_str() == Some("sample"))
                            .count()
                            >= accepted
                    }
                    _ => false,
                };
                mode.surveys.push(value[1].clone());
                if matches!(mode.fault, Fault::Disconnected) {
                    return Err(Error::Admission("operator connection withdrawn"));
                }
                let mut telemetry = self.telemetry.clone();
                telemetry.withdrawn = withdraw
                    || (matches!(mode.fault, Fault::Withdrawn) && value[1] == "use")
                    || (matches!(mode.fault, Fault::WithdrawAtPublication)
                        && value[1] == "publication");
                telemetry.device_lost = (matches!(mode.fault, Fault::LostAtUse)
                    && value[1] == "use")
                    || (matches!(mode.fault, Fault::LostAtSample) && value[1] == "sample");
                telemetry.update_allowed = !matches!(mode.fault, Fault::DeniedUpdate);
                serde_json::to_value(telemetry).unwrap()
            }
            "consume" => {
                let binding: Binding = serde_json::from_value(value.clone()).unwrap();
                let binding = if matches!(mode.fault, Fault::ReplayPermit) {
                    mode.permit.clone().unwrap()
                } else {
                    mode.grants += 1;
                    mode.permit = Some(binding.clone());
                    binding
                };
                json!({ "binding": binding, "expires_unix": 24 })
            }
            "restore" if self.selected => {
                mode.restores.push(value.clone());
                json!({ "accepted": !matches!(mode.fault, Fault::DeniedRestore) })
            }
            "journal" => json!({ "accepted": true }),
            "failed" => {
                let (binding, poison): (Binding, bool) =
                    serde_json::from_value(value.clone()).unwrap();
                mode.failures.push((binding.invocation, poison));
                json!({ "accepted": true })
            }
            op => panic!("unexpected operator action {op}"),
        };
        let now =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        let (request_sha256, issued_unix) = match mode.fault {
            Fault::WrongSelector => {
                let mut altered = request.clone();
                altered["selector"] = json!(D5);
                (sha256(&serde_json::to_vec(&altered).unwrap()), now)
            }
            Fault::ExpiredResponse => (sha256(bytes), now - 120),
            _ => (sha256(bytes), now),
        };
        let body = serde_json::to_vec(&json!({
            "version": 1,
            "challenge": request["challenge"],
            "request_sha256": request_sha256,
            "issued_unix": issued_unix,
            "payload": payload
        }))
        .unwrap();
        let signature =
            self.key.sign(&[b"CURSUS-FIT-REPLY-V1\0".as_slice(), body.as_slice()].concat());
        Ok(FitReply { body, signature: signature.as_ref().try_into().unwrap() })
    }
}

pub(super) fn issuer(fixture: &mut crate::tests::fixtures::Fixture) -> Arc<AuthorityFixture> {
    let start = reference(fixture, FitRoute::Train, Backend::Cpu, TRAIN, false, &Workload::Dense);
    build_issuer(fixture, &[start])
}

fn build_issuer(
    fixture: &mut crate::tests::fixtures::Fixture,
    approved: &[super::super::reference::Reference],
) -> Arc<AuthorityFixture> {
    let references = install(fixture, approved);
    let sim = monitor();
    let configuration = policy(&sim, references, Workload::Dense);
    let telemetry = sim.edit(|events| events.live.clone());
    AuthorityFixture::new(
        Configuration {
            references: configuration.references,
            driver: configuration.driver,
            workload: configuration.workload,
            reserve: configuration.reserve,
            ceiling: configuration.ceiling,
            window: configuration.window,
            schedule: configuration.schedule,
            savings: configuration.savings,
            enabled: configuration.enabled,
        },
        telemetry,
    )
}

#[test]
fn signed_fit_receiver_checks_key_selector_and_expiry() {
    let mut fixture = data();
    let service = issuer(&mut fixture);
    assert!(matches!(
        connect_pinned(D4, service.clone(), [7; 32]),
        Err(Error::Admission("independent fit signature is invalid"))
    ));
    for fault in [Fault::WrongSelector, Fault::ExpiredResponse] {
        service.fault(fault);
        assert!(matches!(
            connect_pinned(D4, service.clone(), service.anchor()),
            Err(Error::Admission("signed fit response is stale or for a different challenge"))
        ));
    }
    service.fault(Fault::None);
    assert!(connect_pinned(D4, service.clone(), service.anchor()).is_ok());
}

#[test]
fn signed_fit_receiver_controls_real_start_and_update() {
    let mut fixture = data();
    let service = issuer(&mut fixture);
    let fit = connect_pinned(D4, service.clone(), service.anchor()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("signed");
    let refused_path = dir.path().join("denied");
    let denied_fit = connect_pinned(D4, service.clone(), service.anchor()).unwrap();
    let replay_fit = connect_pinned(D4, service.clone(), service.anchor()).unwrap();
    with_plan(&fixture, |plan, auth| {
        let denied = |isolated: &super::super::VerifiedFit| {
            Trainer::start_cpu(
                plan,
                auth,
                ARM,
                isolated,
                RunIo { checkpoint: &refused_path, observe: &mut |_| panic!("performed startup") },
                |_| panic!("wrote ledger before signed approval"),
            )
        };
        service.fault(Fault::Disconnected);
        assert!(denied(&denied_fit).is_err());
        service.fault(Fault::Withdrawn);
        assert!(denied(&denied_fit).is_err());
        assert!(!refused_path.exists());
        service.fault(Fault::None);
        let mut trainer = Trainer::start_cpu(
            plan,
            auth,
            ARM,
            &fit,
            RunIo { checkpoint: &path, observe: &mut no_cost },
            |_| Ok(()),
        )
        .unwrap();
        let staged = trainer
            .stage(auth, Purpose::Train, |digest, size| fixture.read(digest, size), &mut no_cost)
            .unwrap();
        trainer.step(auth, &staged, &mut no_cost).unwrap();
        assert_eq!(trainer.state().step, 1);
        service.fault(Fault::ReplayPermit);
        assert!(matches!(
            denied(&replay_fit),
            Err(Error::Admission("fit permit is stale or refers to another invocation"))
        ));
        service.fault(Fault::DeniedUpdate);
        assert!(matches!(
            trainer.step(auth, &staged, &mut no_cost),
            Err(Error::Admission("this optimizer update lacks independent permission"))
        ));
        assert_eq!(trainer.state().step, 1);
        assert!(trainer.attempts().last().unwrap().samples.is_empty());
        assert!(trainer.model().is_err());
    });
}

#[test]
fn signed_receiver_deduplicates_each_failure_and_upgrades_to_loss() {
    use crate::trainer::{Observation, ObservationPhase, StopReason};
    let mut fixture = data();
    let service = issuer(&mut fixture);
    let fit = connect_pinned(D4, service.clone(), service.anchor()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    with_plan(&fixture, |plan, auth| {
        let start = |name: &str| {
            Trainer::start_cpu(
                plan,
                auth,
                ARM,
                &fit,
                RunIo { checkpoint: &dir.path().join(name), observe: &mut no_cost },
                |_| Ok(()),
            )
            .unwrap()
        };
        drop(start("earlier"));
        let earlier = service.mode.lock().unwrap().permit.clone().unwrap();
        let mut trainer = start("loss");
        let lost = service.mode.lock().unwrap().permit.clone().unwrap();
        assert_ne!(earlier.invocation, lost.invocation);
        let staged = trainer
            .stage(auth, Purpose::Train, |digest, size| fixture.read(digest, size), &mut no_cost)
            .unwrap();
        let result = trainer.step(auth, &staged, &mut |phase| {
            let reason = if phase == ObservationPhase::Terminal {
                StopReason::DeviceLost
            } else {
                StopReason::Cancelled
            };
            Ok(Observation { stop: Some(reason), ..Observation::default() })
        });
        assert!(matches!(result, Err(Error::Stop(StopReason::DeviceLost))));
        let for_loss = [(lost.invocation.clone(), false), (lost.invocation.clone(), true)];
        assert_eq!(service.mode.lock().unwrap().failures.as_slice(), &for_loss);

        fit.submit_fixture_failure(&lost, true);
        fit.submit_fixture_failure(&lost, false);
        for poison in [false, false, true, true, false] {
            fit.submit_fixture_failure(&earlier, poison);
        }
        let expected = [
            for_loss[0].clone(),
            for_loss[1].clone(),
            (earlier.invocation.clone(), false),
            (earlier.invocation, true),
        ];
        assert_eq!(service.mode.lock().unwrap().failures.as_slice(), &expected);
    });
}

#[test]
fn signed_cuda_survey_loss_poisoned_before_warmup() {
    use crate::state::StopReason;
    let mut fixture = data();
    let route = FitRoute::DenseProbe;
    let shape = ProbeShape { batch: 1, tokens: 8 };
    let approved = super::support::steps(&fixture, route, &[shape], &Workload::Dense);
    let service = build_issuer(&mut fixture, &approved);
    let fit = connect_pinned(D4, service.clone(), service.anchor()).unwrap();
    with_plan(&fixture, |plan, auth| {
        let mut first = TrialPlan::new(route, vec![shape]).unwrap();
        service.fault(Fault::LostAtUse);
        assert!(matches!(
            first.probe(plan, auth, ARM, Backend::Cuda, &fit, shape),
            Err(Error::Stop(StopReason::DeviceLost))
        ));
        assert!(first.verdicts()[0].warmup.is_none());
        assert_eq!(service.mode.lock().unwrap().grants, 1);
        service.fault(Fault::None);
        let fresh = connect_pinned(D4, service.clone(), service.anchor()).unwrap();
        let mut denied = TrialPlan::new(route, vec![shape]).unwrap();
        assert!(matches!(
            denied.probe(plan, auth, ARM, Backend::Cuda, &fresh, shape),
            Err(Error::Stop(StopReason::DeviceLost))
        ));
        assert!(denied.verdicts()[0].warmup.is_none());
        assert_eq!(service.mode.lock().unwrap().grants, 1);
    });
}
