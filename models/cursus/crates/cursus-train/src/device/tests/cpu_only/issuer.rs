use std::{
    sync::{Arc, Mutex, OnceLock},
    time::{SystemTime, UNIX_EPOCH},
};

use ring::signature::{Ed25519KeyPair, KeyPair};
use serde_json::{Value, json};

use crate::{
    Error, Result,
    admission::{Authority, AuthorityProvider, Plan, Purpose},
    manifest::sha256,
    tests::fixtures::Fixture,
    trainer::{RunIo, Trainer},
};

use super::super::support::{ARM, D4, D5, Source, data, no_cost, with_plan};
use crate::cpu_fit_control::{Fault as Control, active};
use crate::device::{FitReply, FitTransport, VerifiedFit, receiver::connect_cpu_only_fixture};

#[derive(Clone, Default)]
pub(super) enum Fault {
    #[default]
    None,
    BadSignature,
    StaleEnvelope,
    OldVersion,
    Replay,
    ExpiredPermit,
    MismatchedPermit,
    OverWindowPermit,
    StaleSample,
    BadThreads,
    Nonexclusive,
    Unmonitored,
    UnknownPressure,
    OverflowPressure,
    AbsentStorage,
    ThinRam,
    WrongLease,
    Withdraw {
        boundary: Value,
        accept: usize,
    },
    MissingStepSettlement,
    LostAppliedSettlement,
    PanicAfterSettlement,
    WrongSettlementBinding,
    ReplaySettlement,
}

#[derive(Default)]
pub(super) struct IssuerState {
    pub(super) configuration: Value,
    pub(super) latest: Option<Value>,
    pub(super) fault: Fault,
    pub(super) restores: Vec<Value>,
    pub(super) reconciliations: Vec<Value>,
    pub(super) defer_reconciliation: bool,
    pub(super) independently_resolved: bool,
    pub(super) withdraw: bool,
    pub(super) available_bytes: Option<[u64; 2]>,
    pub(super) denied: usize,
    pub(super) surveys: usize,
    pub(super) consumes: usize,
    pub(super) samples: usize,
    pub(super) failures: usize,
    pub(super) steps: usize,
    window_issued: bool,
    active: Option<Value>,
    pending: Option<(Value, Value, Value)>,
    first_consume: Option<(Vec<u8>, [u8; 64])>,
    prior_step_receipt: Option<(Vec<u8>, [u8; 64])>,
    withheld: Option<Value>,
    reconciled: Option<Value>,
}

pub(super) struct Issuer {
    key: Ed25519KeyPair,
    state: Mutex<IssuerState>,
}

impl Issuer {
    fn new(configuration: Value) -> Arc<Self> {
        Arc::new(Self {
            key: Ed25519KeyPair::from_seed_unchecked(&[31; 32]).unwrap(),
            state: Mutex::new(IssuerState { configuration, ..IssuerState::default() }),
        })
    }

    pub(super) fn edit<T>(&self, update: impl FnOnce(&mut IssuerState) -> T) -> T {
        update(&mut self.state.lock().unwrap())
    }

    pub(super) fn fault(&self, fault: Fault) {
        self.edit(|state| state.fault = fault);
    }

    pub(super) fn rotate(&self) {
        self.edit(IssuerState::rotate_window);
    }

    pub(super) fn connect(self: &Arc<Self>) -> Result<VerifiedFit> {
        connect_cpu_only_fixture(
            D4,
            self.clone(),
            self.key.public_key().as_ref().try_into().unwrap(),
        )
    }
}

impl FitTransport for Issuer {
    fn exchange(&self, bytes: &[u8]) -> Result<FitReply> {
        let request: Value = serde_json::from_slice(bytes).unwrap();
        assert_eq!(request["version"], 2);
        assert_eq!(request["selector"], D4);
        assert_eq!(request["process"], std::process::id());
        let operation = request["operation"].as_str().unwrap();
        let value = &request["payload"];
        let mut state = self.state.lock().unwrap();
        let payload = match operation {
            "configure_cpu_only" => state.configure_at(now()),
            "survey" => state.observe(&value[0], &value[1]),
            "consume" => {
                state.consumes += 1;
                assert_eq!(value["scope"], state.configuration["scope"]);
                assert_eq!(value["window"], state.configuration["window"]);
                if state.active.is_some() || (state.pending.is_some() && value["resume"] != true) {
                    return Err(Error::Admission("synthetic issuer already owns an open grant"));
                }
                if matches!(state.fault, Fault::Replay)
                    && let Some((body, signature)) = &state.first_consume
                {
                    return Ok(FitReply { body: body.clone(), signature: *signature });
                }
                let expires_unix = state.permit_expiry(now())?;
                state.active = Some(value.clone());
                let mut binding = value.clone();
                if matches!(state.fault, Fault::MismatchedPermit) {
                    binding["invocation"] = json!(D5);
                }
                json!({"binding": binding, "expires_unix": expires_unix})
            }
            "begin" | "restore" => json!({"accepted": state.begin(operation, value)}),
            "reconcile" => json!({"accepted": state.reconcile(&value[0], &value[1])}),
            "settle" => {
                let step = value["operation"] == "step";
                if step && matches!(state.fault, Fault::MissingStepSettlement) {
                    state.withheld = Some(value.clone());
                    return Err(Error::Admission(
                        "synthetic issuer request was lost before application",
                    ));
                }
                if step
                    && matches!(state.fault, Fault::ReplaySettlement)
                    && let Some((body, signature)) = state.prior_step_receipt.clone()
                {
                    state.withheld = Some(value.clone());
                    return Ok(FitReply { body, signature });
                }
                let applied = state.settle(value);
                if step && applied {
                    match state.fault {
                        Fault::LostAppliedSettlement => {
                            return Err(Error::Admission(
                                "synthetic issuer reply was lost after application",
                            ));
                        }
                        Fault::PanicAfterSettlement => {
                            drop(state);
                            panic!("synthetic settlement transport panicked after application");
                        }
                        _ => {}
                    }
                }
                json!({"accepted": applied})
            }
            "failed" => {
                state.failures += 1;
                json!({"accepted": true})
            }
            _ => panic!("unexpected CPU FIT operation {operation}"),
        };
        let issued = if matches!(state.fault, Fault::StaleEnvelope) { now() - 30 } else { now() };
        let version = if matches!(state.fault, Fault::OldVersion) { 1 } else { 2 };
        let request_hash = if operation == "settle"
            && value["operation"] == "step"
            && matches!(state.fault, Fault::WrongSettlementBinding)
        {
            D5.to_owned()
        } else {
            sha256(bytes)
        };
        let body = serde_json::to_vec(&json!({
            "version": version, "challenge": request["challenge"],
            "request_sha256": request_hash, "issued_unix": issued, "payload": payload,
        }))
        .unwrap();
        let signed = self.key.sign(&[b"CURSUS-FIT-REPLY-V2\0".as_slice(), &body].concat());
        let mut signature: [u8; 64] = signed.as_ref().try_into().unwrap();
        if matches!(state.fault, Fault::BadSignature) {
            signature[0] ^= 1;
        }
        if operation == "consume" && state.first_consume.is_none() {
            state.first_consume = Some((body.clone(), signature));
        }
        if operation == "settle" && value["operation"] == "step" && payload["accepted"] == true {
            state.prior_step_receipt = Some((body.clone(), signature));
        }
        Ok(FitReply { body, signature })
    }
}

impl IssuerState {
    fn configure_at(&mut self, unix: u64) -> Value {
        if !self.window_issued {
            assert!(self.active.is_none());
            let window = &mut self.configuration["window"];
            window["starts_unix"] = json!(unix.saturating_sub(3));
            window["ends_unix"] = json!(unix.saturating_add(120));
            self.window_issued = true;
        }
        self.configuration.clone()
    }

    fn rotate_window(&mut self) {
        let window = &mut self.configuration["window"];
        let next = window["generation"].as_u64().unwrap() + 1;
        window["generation"] = json!(next);
        self.active = None;
        self.reconciled = None;
        if !active(Control::ReuseIssuedWindow) {
            self.window_issued = false;
        }
    }

    fn permit_expiry(&self, unix: u64) -> Result<u64> {
        assert!(self.window_issued);
        let window = &self.configuration["window"];
        let start = window["starts_unix"].as_u64().unwrap();
        let end = window["ends_unix"].as_u64().unwrap();
        let current =
            (start..end).contains(&unix) || (active(Control::IncludeWindowEnd) && unix == end);
        if !current {
            return Err(Error::Admission("synthetic CPU FIT host window is not current"));
        }
        Ok(match self.fault {
            Fault::ExpiredPermit => unix,
            Fault::OverWindowPermit => {
                end.checked_add(1).ok_or(Error::Admission("synthetic CPU FIT permit overflow"))?
            }
            _ if active(Control::UnclippedPermit) => unix.saturating_add(55),
            _ => unix.saturating_add(55).min(end),
        })
    }

    pub(super) fn lineage(&self) -> &str {
        self.active.as_ref().unwrap()["lineage"].as_str().unwrap()
    }
    fn observe(&mut self, binding: &Value, boundary: &Value) -> Value {
        assert_eq!(binding["scope"], self.configuration["scope"]);
        if boundary != "preflight" {
            assert_eq!(self.active.as_ref(), Some(binding));
        }
        self.surveys += 1;
        if boundary == "sample" {
            self.samples += 1;
        }
        let withdrawn = if let Fault::Withdraw { boundary: wanted, accept } = &mut self.fault {
            if boundary == &*wanted && *accept == 0 {
                true
            } else {
                if boundary == &*wanted {
                    *accept -= 1;
                }
                false
            }
        } else {
            false
        };
        let withdrawn = withdrawn || self.withdraw;
        self.denied += usize::from(withdrawn);
        let zero = json!({"host": 0, "storage": 0});
        let [available_ram, available_storage] = self.available_bytes.unwrap_or([12_000_000; 2]);
        let mut observation = json!({
            "window": self.configuration["window"], "observed_unix": now(),
            "enforced_threads": 2, "active_threads": 1,
            "available": {"host": available_ram, "storage": available_storage},
            "observed": {"host": 1024, "storage": 2048},
            "pressure": {
                "fragmentation": zero, "cache_churn": zero, "interrupted_writes": zero,
                "collector": zero, "workers": [{"host": 4096, "storage": 0}],
                "simultaneous_workers": 1,
            },
            "exclusive": true, "monitored": true, "cancelled": false,
            "withdrawn": withdrawn, "required_spill": false, "update_allowed": true,
        });
        match self.fault {
            Fault::StaleSample => observation["observed_unix"] = json!(now() - 30),
            Fault::BadThreads => observation["active_threads"] = json!(3),
            Fault::Nonexclusive => observation["exclusive"] = json!(false),
            Fault::Unmonitored => observation["monitored"] = json!(false),
            Fault::UnknownPressure => observation["pressure"]["simultaneous_workers"] = json!(2),
            Fault::OverflowPressure => {
                observation["pressure"]["fragmentation"]["host"] = json!(u64::MAX)
            }
            Fault::AbsentStorage => {
                observation["available"].as_object_mut().unwrap().remove("storage");
            }
            Fault::ThinRam => observation["available"]["host"] = json!(1),
            Fault::WrongLease => observation["window"]["lease_sha256"] = json!(D5),
            _ => {}
        }
        observation
    }

    fn begin(&mut self, action: &str, value: &Value) -> bool {
        let operation = &value["operation"];
        let history = &value["history"];
        let binding = &value["binding"];
        if action == "restore" {
            self.restores.push(history.clone());
        }
        let permitted = self.active.as_ref() == Some(binding)
            && self.pending.is_none()
            && value["sequence"].as_u64() == history["rows"].as_u64().map(|rows| rows + 1)
            && match &self.latest {
                None => {
                    operation == "start"
                        && history["rows"] == 0
                        && history["frame_sha256"].is_null()
                }
                Some(latest) => same_history(latest, history) && operation != "start",
            }
            && (action != "restore"
                || (operation == "resume"
                    && binding["resume"] == true
                    && self.reconciled.as_ref() == Some(binding)));
        if permitted {
            self.pending = Some((binding.clone(), operation.clone(), value["sequence"].clone()));
        }
        permitted
    }

    fn reconcile(&mut self, binding: &Value, history: &Value) -> bool {
        self.reconciliations.push(history.clone());
        if self.active.as_ref() != Some(binding)
            || self.defer_reconciliation
            || binding["resume"] != true
        {
            return false;
        }
        let had_pending = self.pending.is_some();
        if had_pending && self.independently_resolved {
            let Some(approved) = self.withheld.clone() else { return false };
            if approved["history"] != *history
                || approved["binding"]["lineage"] != binding["lineage"]
                || !self.settle(&approved)
            {
                return false;
            }
            self.withheld = None;
        }
        let exact = self.pending.is_none()
            && self.latest.as_ref().is_some_and(|latest| same_history(latest, history));
        if exact {
            self.reconciled = Some(binding.clone());
            if !had_pending
                && self.independently_resolved
                && history["cpu_settlement"]["operation"] == "step"
                && active(Control::DuplicateDebit)
            {
                // Reapply the acknowledged synthetic step while retaining its sealed history.
                self.steps += 1;
            }
        }
        exact
    }

    fn settle(&mut self, value: &Value) -> bool {
        let history = &value["history"];
        let actual = (&value["binding"], &value["operation"], &value["sequence"]);
        let expected = self
            .pending
            .as_ref()
            .map(|(binding, operation, sequence)| (binding, operation, sequence));
        let receipt = &history["cpu_settlement"];
        if expected != Some(actual)
            || actual.2 != &history["rows"]
            || actual.2 != &receipt["sequence"]
            || actual.1 != &receipt["operation"]
            || actual.0["invocation"] != receipt["invocation"]
        {
            return false;
        }
        if actual.1 == "step" {
            self.steps += 1;
        }
        self.pending = None;
        self.latest = Some(history.clone());
        true
    }
}

fn same_history(latest: &Value, presented: &Value) -> bool {
    if active(Control::HistoryDigest)
        && let (Some(latest), Some(presented)) = (latest.as_object(), presented.as_object())
    {
        latest.len() == presented.len()
            && latest.iter().all(|(field, value)| {
                presented
                    .get(field)
                    .is_some_and(|actual| field == "history_sha256" || actual == value)
            })
    } else {
        latest == presented
    }
}

pub(super) struct LiveSource<'a, 'b>(pub(super) &'a Source<'b>);

impl AuthorityProvider for LiveSource<'_, '_> {
    fn current(&self) -> Result<Authority<'_>> {
        Ok(Authority { now_unix: now(), ..self.0.current()? })
    }
}

pub(super) struct Case {
    pub(super) data: Fixture,
    pub(super) issuer: Arc<Issuer>,
    pub(super) path: std::path::PathBuf,
    pub(super) preregistration: Vec<u8>,
    pub(super) positions: Vec<u8>,
    _dir: tempfile::TempDir,
}

impl Case {
    pub(super) fn new() -> Self {
        let mut data = data();
        let timestamp = now();
        data.grant["expires_unix"] = json!(timestamp + 600);
        data.run["ceilings"]["fixed_shared_middle"]["wall_ms"] = json!(120_000);
        let (preregistration, positions) = pin_positions(&mut data, |_| {});
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().canonicalize().unwrap().join("cpu-fit.ckp");
        let issuer = Issuer::new(json!({
            "scope": {
                "manifest_sha256": sha256(&data.run_bytes()), "executable_sha256": executable(),
                "storage_sha256": sha256(path.as_os_str().as_encoded_bytes()),
                "grants_sha256": sha256(&serde_json::to_vec(&[sha256(&data.grant_bytes())]).unwrap()),
                "checked_input_sha256": data.checked_input_sha256,
                "route": "train", "backend": "cpu", "purpose": "train",
                "arm": "fixed_shared_middle", "shape": [2, 8],
            },
            "window": {"lease_sha256": "b".repeat(64), "host_sha256": "c".repeat(64), "generation": 1},
            "limits": {
                "threads": 2, "session_ms": 60_000, "reserve": {"host": 30000, "storage": 40000},
                "ceiling": {"host": 12000000, "storage": 12000000},
                "schedule": {"resumes": 3, "stages": 4, "evaluations": 0, "captures": 3,
                    "exports": 0, "failed_steps": 1},
            },
        }));
        Self { data, issuer, path, preregistration, positions, _dir: dir }
    }

    pub(super) fn set_positions(&mut self, edit: impl FnOnce(&mut Value)) {
        (self.preregistration, self.positions) = pin_positions(&mut self.data, edit);
        self.issuer.rotate();
        self.issuer.edit(|state| {
            state.configuration["scope"]["manifest_sha256"] = json!(sha256(&self.data.run_bytes()));
        });
    }

    pub(super) fn checked_layout(&self, plan: &Plan) -> Result<Plan> {
        plan.with_cpu_layout(&self.preregistration, &self.positions)
    }

    pub(super) fn run<T>(&self, work: impl FnOnce(&Plan, &LiveSource<'_, '_>) -> T) -> T {
        with_plan(&self.data, |plan, authority| {
            work(&self.checked_layout(plan).unwrap(), &LiveSource(authority))
        })
    }

    pub(super) fn open(
        &self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        fit: &VerifiedFit,
        resume: bool,
    ) -> Result<Trainer> {
        let io = RunIo { checkpoint: &self.path, observe: &mut no_cost };
        if resume {
            Trainer::resume_cpu(plan, authority, ARM, fit, io, |_| Ok(()))
        } else {
            Trainer::start_cpu(plan, authority, ARM, fit, io, |_| Ok(()))
        }
    }

    pub(super) fn train_once(
        &self,
        trainer: &mut Trainer,
        authority: &dyn AuthorityProvider,
    ) -> Result<()> {
        let staged = trainer.stage(
            authority,
            Purpose::Train,
            |digest, bytes| self.data.read(digest, bytes),
            &mut no_cost,
        )?;
        trainer.step(authority, &staged, &mut no_cost)
    }

    pub(super) fn journal_path(&self) -> std::path::PathBuf {
        let mut journal = self.path.as_os_str().to_owned();
        journal.push(".attempts.json");
        journal.into()
    }
}

fn pin_positions(data: &mut Fixture, edit: impl FnOnce(&mut Value)) -> (Vec<u8>, Vec<u8>) {
    let plan = data.plan().unwrap();
    let train: Vec<_> = plan
        .training_shards()
        .map(|index| {
            let shard = &plan.input().token_shards[index];
            let tokens = (shard.range.end - shard.range.start) / 4;
            json!({
                "shard_index": index, "object_sha256": shard.sha256, "range": shard.range,
                "tokens": tokens, "segment_starts": [], "observed": vec![true; tokens - 1],
            })
        })
        .collect();
    let mut positions = json!({
        "version": "princeps-pilot-positions/1",
        "input_sha256": plan.run().input_sha256,
        "checked_input_sha256": data.checked_input_sha256,
        "evidence_sha256": plan.run().evidence_sha256,
        "train": train,
    });
    edit(&mut positions);
    let positions = serde_json::to_vec(&positions).unwrap();
    let preregistration = serde_json::to_vec(&json!({
        "version": "princeps-pilot-input-preregistration/1",
        "checked_input_sha256": data.checked_input_sha256,
        "positions_sha256": sha256(&positions),
        "grant_ids": plan.run().grant_ids,
    }))
    .unwrap();
    data.run["preregistration_sha256"] = json!(sha256(&preregistration));
    (preregistration, positions)
}

pub(super) fn assert_permit_window_timing() {
    let settled = json!({"rows": 4, "settled": {"wall_ms": 17}});
    let mut state = IssuerState {
        configuration: json!({"window": {"lease_sha256": D4, "host_sha256": D5, "generation": 1}}),
        latest: Some(settled.clone()),
        ..IssuerState::default()
    };

    let first = state.configure_at(1_000);
    assert_eq!(
        first["window"],
        json!({"lease_sha256": D4, "host_sha256": D5, "generation": 1,
            "starts_unix": 997, "ends_unix": 1_120})
    );
    for (unix, expected) in [(997, 1_052), (1_065, 1_120), (1_066, 1_120), (1_119, 1_120)] {
        assert_eq!(state.permit_expiry(unix).unwrap(), expected, "permit expiry at {unix}");
    }
    for unix in [996, 1_120, 1_121] {
        assert!(
            matches!(
                state.permit_expiry(unix),
                Err(Error::Admission("synthetic CPU FIT host window is not current"))
            ),
            "closed synthetic window at {unix}"
        );
    }

    state.active = Some(json!({"window": first["window"]}));
    assert_eq!(state.configure_at(1_119), first);
    assert_eq!(state.configure_at(1_120), first);
    state.rotate_window();
    assert!(state.active.is_none());
    let renewed = state.configure_at(1_121);
    assert_eq!(
        renewed["window"],
        json!({"lease_sha256": D4, "host_sha256": D5, "generation": 2,
            "starts_unix": 1_118, "ends_unix": 1_241}),
        "fresh generation has a new signed window"
    );
    assert_eq!(state.permit_expiry(1_121).unwrap(), 1_176);
    assert_eq!(state.latest, Some(settled));
}

pub(super) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn executable() -> &'static str {
    static EXECUTABLE: OnceLock<String> = OnceLock::new();
    EXECUTABLE.get_or_init(|| {
        let path = std::env::current_exe().unwrap();
        sha256(&std::fs::read(path).unwrap())
    })
}
