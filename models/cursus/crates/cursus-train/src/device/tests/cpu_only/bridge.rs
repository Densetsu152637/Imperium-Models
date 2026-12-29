use std::{
    cell::Cell,
    env, fs,
    io::{self, Cursor, Read},
    path::PathBuf,
    sync::Arc,
};

use serde_json::{Value, json};

use crate::{
    Error, Result,
    admission::{
        Authority, AuthorityProvider, GrantRecord, GrantUse, ManifestPins, Plan, Purpose,
        TrustedGrant,
    },
    checkpoint::Checkpoint,
    device::session::CPU_ALLOCATIONS,
    ledger::MemoryLedger,
    manifest::{Partition, Stage, sha256},
    state::{AttemptRecord, ObservationPhase},
    trainer::{RunIo, Trainer, accelerator::Tripwire, effects::effects},
};

use super::{
    ARM,
    issuer::{Fault as IssuerFault, Issuer, now},
    no_cost,
};
use crate::device::tests::selected::fixture::Bundle;

const SESSION_MS: u64 = 9_000;
const ORIGINAL_BASE: f64 = 10_000_000.0;
const CHANGED_BASE: f64 = 10_000.0;

#[derive(Clone, Copy, Eq, PartialEq)]
enum Fault {
    None,
    SourceObject,
    PackedLayout,
    PackedObservation,
    DevelopmentRead,
    Sample,
    Targets,
    Padding,
    Attention,
    Update,
    Settlement,
    Restore,
    BaseDispatch,
}

impl Fault {
    fn selected() -> Self {
        match env::var("CURSUS_CPU_FIT_BRIDGE_FAULT").as_deref() {
            Ok("none") => Self::None,
            Ok("source-object") => Self::SourceObject,
            Ok("packed-layout") => Self::PackedLayout,
            Ok("packed-observation") => Self::PackedObservation,
            Ok("development-read") => Self::DevelopmentRead,
            Ok("sample") => Self::Sample,
            Ok("targets") => Self::Targets,
            Ok("padding") => Self::Padding,
            Ok("attention") => Self::Attention,
            Ok("update") => Self::Update,
            Ok("settlement") => Self::Settlement,
            Ok("restore") => Self::Restore,
            Ok("base-dispatch") => Self::BaseDispatch,
            _ => panic!("select an explicit synthetic CPU bridge mode"),
        }
    }
}

pub(super) fn run() {
    let fault = Fault::selected();
    let trace = Tripwire::arm();
    let packed = Bundle::verified();
    let ordinary = Bundle::ordinary(
        &env::var("CURSUS_CPU_FIT_BRIDGE_SCRATCH").unwrap(),
        &env::var("CURSUS_CPU_FIT_BRIDGE_SHA256").unwrap(),
    );
    check_source_objects(&packed, &ordinary, fault);
    let refused = if fault == Fault::PackedLayout { &ordinary } else { &packed };
    BridgeRun::new(refused).check_packed_refusal(fault);

    let accepted = BridgeRun::new(&ordinary);
    let committed = accepted.update(&ordinary, fault);
    let latest = accepted.issuer.edit(|state| state.latest.clone().unwrap());
    accepted.reject_base_drift(&ordinary, &latest, fault);
    accepted.check_restore(&committed, &latest, fault);
    assert_eq!(trace.calls(), 0);
    println!("cpu-fit bridge transaction complete");
}

fn check_source_objects(packed: &Bundle, ordinary: &Bundle, fault: Fault) {
    let plan = ordinary.checked_plan(ordinary.run_json.as_bytes());
    let [first, second, development] = plan.input().token_shards.as_slice() else {
        panic!("expected two training objects and one development object");
    };
    assert_eq!(
        [first.partition, second.partition, development.partition],
        [Partition::Train, Partition::Train, Partition::Development]
    );
    assert_ne!(first.sha256, second.sha256);
    assert_ne!(development.sha256, first.sha256);
    assert_ne!(development.sha256, second.sha256);
    let [train_records, development_records] = plan.input().record_shards.as_slice() else {
        panic!("expected disjoint checked record objects");
    };
    assert_eq!(train_records.partition, Partition::Train);
    assert_eq!(development_records.partition, Partition::Development);
    for source in &development_records.source_ids {
        assert!(!train_records.source_ids.contains(source));
    }

    let positions: Value = serde_json::from_str(&packed.positions_json).unwrap();
    let boundary = positions["train"][0]["segment_starts"][0].as_u64().unwrap() as usize * 4;
    let first_export_index = usize::from(fault == Fault::SourceObject);
    assert_eq!(
        ordinary.staged_objects[first_export_index].bytes.as_slice(),
        &packed.staged_objects[0].bytes[boundary..],
        "cpu-fit bridge: training source object"
    );
    for index in [1, 2] {
        assert_eq!(ordinary.staged_objects[index].bytes, packed.staged_objects[index].bytes);
    }
    assert_ne!(first.bytes, second.bytes);
    assert_eq!(plan.run().accumulation, 1);
}

struct LiveAuthority<'a> {
    pins: &'a ManifestPins,
    grants: [TrustedGrant<'a>; 1],
}

impl AuthorityProvider for LiveAuthority<'_> {
    fn current(&self) -> Result<Authority<'_>> {
        Ok(Authority { pins: self.pins, grants: &self.grants, now_unix: now() })
    }
}

struct BridgeRun {
    plan: Plan,
    pins: ManifestPins,
    grant: Vec<u8>,
    grant_sha256: String,
    grant_expires_unix: u64,
    path: PathBuf,
    issuer: Arc<Issuer>,
    _scratch: tempfile::TempDir,
}

impl BridgeRun {
    fn new(bundle: &Bundle) -> Self {
        let plan = bundle.checked_plan(bundle.run_json.as_bytes());
        let plan = plan
            .with_cpu_layout(
                bundle.preregistration_json.as_bytes(),
                bundle.positions_json.as_bytes(),
            )
            .unwrap();
        assert_eq!(plan.run().stage, Stage::Synthetic);
        assert_eq!(plan.run().budget(ARM).wall_ms, 10_000);
        let pins = bundle.manifest_pins();
        let original_sha256 = sha256(bundle.grant_json.as_bytes());
        let historical = Authority {
            pins: &pins,
            grants: &[TrustedGrant {
                bytes: bundle.grant_json.as_bytes(),
                expected_sha256: &original_sha256,
            }],
            now_unix: bundle.now_unix,
        };
        plan.authorize(&historical, Purpose::Train).unwrap();
        let mut grant: GrantRecord = serde_json::from_str(&bundle.grant_json).unwrap();
        assert_eq!(grant.uses, [GrantUse { purpose: Purpose::Train, partition: Partition::Train }]);

        let grant_expires_unix = now() + 120;
        grant.expires_unix = grant_expires_unix;
        let grant = serde_json::to_vec(&grant).unwrap();
        let grant_sha256 = sha256(&grant);
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().canonicalize().unwrap().join("cpu-bridge.ckp");
        let [first, second, _] = plan.input().token_shards.as_slice() else {
            panic!("the synthetic CPU bridge expects exactly two train lanes");
        };
        let width = (first.bytes.max(second.bytes) / 4).max(plan.run().max_eval_positions);
        let issuer = Issuer::for_run(
            &pins,
            &grant_sha256,
            &path,
            [2, width],
            Some(grant_expires_unix),
            SESSION_MS,
        );
        Self {
            plan,
            pins,
            grant,
            grant_sha256,
            grant_expires_unix,
            path,
            issuer,
            _scratch: scratch,
        }
    }

    fn authority<'a>(&'a self, pins: &'a ManifestPins) -> LiveAuthority<'a> {
        LiveAuthority {
            pins,
            grants: [TrustedGrant { bytes: &self.grant, expected_sha256: &self.grant_sha256 }],
        }
    }

    fn assert_issued_window(&self, generation: u64) {
        let time = now();
        self.issuer.edit(|state| {
            let window = &state.configuration["window"];
            assert_eq!(window["generation"], generation);
            assert_eq!(window["ends_unix"], self.grant_expires_unix);
            let starts = window["starts_unix"].as_u64().unwrap();
            assert!(
                (starts..self.grant_expires_unix).contains(&time),
                "synthetic bridge window expired"
            );
        });
    }

    fn journal_path(&self) -> PathBuf {
        self.path.with_file_name("cpu-bridge.ckp.attempts.json")
    }

    fn check_packed_refusal(&self, fault: Fault) {
        let fit = self.issuer.connect().unwrap();
        self.assert_issued_window(1);
        let writes = Cell::new(0);
        let mut observations = 0;
        let mut observe = |phase| {
            observations += 1;
            no_cost(phase)
        };
        if fault == Fault::PackedObservation {
            observe(ObservationPhase::Live).unwrap();
        }
        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        let earlier_effects = effects();
        let refusal = Trainer::start_cpu(
            &self.plan,
            &self.authority(&self.pins),
            ARM,
            &fit,
            RunIo { checkpoint: &self.path, observe: &mut observe },
            |_: &MemoryLedger| {
                writes.set(writes.get() + 1);
                Ok(())
            },
        );
        expect_admission(
            refusal,
            "CPU FIT does not support packed documents",
            "packed layout refusal",
        );
        assert_eq!((writes.get(), observations), (0, 0), "cpu-fit bridge: packed effects");
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
        assert_eq!(effects(), earlier_effects);
        self.issuer.edit(|state| {
            assert_eq!((state.surveys, state.consumes, state.samples), (0, 0, 0));
            assert!(state.latest.is_none());
        });
        assert!(!self.path.exists());
        assert!(!self.journal_path().exists());
    }

    fn update(&self, bundle: &Bundle, fault: Fault) -> Checkpoint {
        let fit = self.issuer.connect().unwrap();
        self.assert_issued_window(1);
        let authority = self.authority(&self.pins);
        let io = RunIo { checkpoint: &self.path, observe: &mut no_cost };
        let mut trainer =
            Trainer::start_cpu(&self.plan, &authority, ARM, &fit, io, |_| Ok(())).unwrap();
        let initial = trainer.checkpoint(&authority, &mut no_cost).unwrap();
        let mut reads = Vec::new();
        let staged = {
            let mut read = |digest: &str, bytes| {
                reads.push((digest.to_owned(), bytes));
                let object = bundle
                    .staged_objects
                    .iter()
                    .find(|object| object.sha256 == digest && object.bytes.len() == bytes)
                    .ok_or_else(|| io::Error::other("missing checked synthetic object"))?;
                Ok::<_, io::Error>(Cursor::new(object.bytes.as_slice()))
            };
            let staged =
                trainer.stage(&authority, Purpose::Train, &mut read, &mut no_cost).unwrap();
            if fault == Fault::DevelopmentRead {
                let dev = &bundle.staged_objects[2];
                read(&dev.sha256, dev.bytes.len()).unwrap().read_exact(&mut [0]).unwrap();
            }
            staged
        };
        let expected = bundle.staged_objects[..2]
            .iter()
            .map(|object| (object.sha256.clone(), object.bytes.len()))
            .collect::<Vec<_>>();
        assert_eq!(reads, expected, "cpu-fit bridge: staged training reads");
        if fault == Fault::Settlement {
            self.issuer.fault(IssuerFault::MissingStepSettlement);
        }
        let step = if fault == Fault::Update {
            Ok(())
        } else {
            trainer.step(&authority, &staged, &mut no_cost)
        };
        assert_eq!(trainer.state().step, 1, "cpu-fit bridge: effective update");
        if fault == Fault::Settlement {
            assert!(matches!(
                &step,
                Err(Error::Admission("synthetic issuer request was lost before application"))
            ));
        }
        assert!(step.is_ok(), "cpu-fit bridge: step settlement\n{step:?}");
        let attempt = trainer.attempts().last().unwrap();
        check_measurements(&self.plan, bundle, attempt, fault);

        let committed = Checkpoint::read(&self.path).unwrap();
        assert_update(&initial, &committed);
        assert_eq!(committed.header.manifest_sha256, self.pins.run_sha256);
        assert_eq!(&committed.header.state, trainer.state());
        self.issuer.edit(|state| {
            assert_eq!(state.steps, 1);
            let history = state.latest.as_ref().unwrap();
            assert_eq!(history["step"], 1);
            assert_eq!(history["cpu_settlement"]["operation"], "step");
            assert_eq!(history["cpu_settlement"]["sequence"], attempt.sequence);
            assert!(history["settled"]["write_debit_bytes"].as_u64().unwrap() > 0);
        });
        committed
    }

    fn resume(&self, plan: &Plan, pins: &ManifestPins) -> Result<Trainer> {
        let generation =
            self.issuer.edit(|state| state.configuration["window"]["generation"].as_u64().unwrap());
        self.issuer.rotate();
        self.issuer
            .edit(|state| state.configuration["scope"]["manifest_sha256"] = json!(pins.run_sha256));
        let fit = self.issuer.connect()?;
        self.assert_issued_window(generation + 1);
        Trainer::resume_cpu(
            plan,
            &self.authority(pins),
            ARM,
            &fit,
            RunIo { checkpoint: &self.path, observe: &mut no_cost },
            |_| Ok(()),
        )
    }

    fn reject_base_drift(&self, bundle: &Bundle, latest: &Value, fault: Fault) {
        let frame = fs::read(&self.path).unwrap();
        let journal = fs::read(self.journal_path()).unwrap();
        let allocations = CPU_ALLOCATIONS.with(Cell::get);
        let mut run: Value = serde_json::from_str(&bundle.run_json).unwrap();
        let original = run.clone();
        let arm = &mut run["arms"][2];
        assert_eq!(arm["id"], "fixed_shared_middle");
        assert_eq!(arm["model"]["rope_base"], ORIGINAL_BASE);
        assert_eq!(arm["model"]["rope_scale"], 1.0);
        arm["model"]["rope_base"] = json!(CHANGED_BASE);
        let changed_run = serde_json::to_vec(&run).unwrap();
        let changed = bundle
            .checked_plan(&changed_run)
            .with_cpu_layout(
                bundle.preregistration_json.as_bytes(),
                bundle.positions_json.as_bytes(),
            )
            .unwrap();
        assert_eq!(changed.run().arm(ARM).model.rope_base, CHANGED_BASE);
        run["arms"][2]["model"]["rope_base"] = json!(ORIGINAL_BASE);
        assert_eq!(run, original);
        assert_eq!(serde_json::to_vec(&run).unwrap(), bundle.run_json.as_bytes());

        let mut pins = self.pins.clone();
        pins.run_sha256 = sha256(&changed_run);
        assert_ne!(pins.run_sha256, self.pins.run_sha256);
        let refusal = if fault == Fault::BaseDispatch {
            self.resume(&self.plan, &self.pins)
        } else {
            self.resume(&changed, &pins)
        };
        expect_admission(
            refusal,
            "training checkpoint manifest or sampling shape differs",
            "base-only resume refusal",
        );
        assert_eq!(CPU_ALLOCATIONS.with(Cell::get), allocations);
        assert_eq!(fs::read(&self.path).unwrap(), frame);
        assert_eq!(fs::read(self.journal_path()).unwrap(), journal);
        self.issuer.edit(|state| {
            assert_eq!(state.latest.as_ref(), Some(latest));
            assert!(state.reconciliations.is_empty());
            assert!(state.restores.is_empty());
        });
    }

    fn check_restore(&self, committed: &Checkpoint, latest: &Value, fault: Fault) {
        if fault == Fault::Restore {
            self.issuer.edit(|state| state.defer_reconciliation = true);
        }
        let result = self.resume(&self.plan, &self.pins);
        if fault == Fault::Restore {
            assert!(matches!(
                &result,
                Err(Error::Admission("fit verifier refused the transition"))
            ));
        }
        let mut resumed =
            result.unwrap_or_else(|error| panic!("cpu-fit bridge: fresh restore\n{error}"));
        assert_eq!(resumed.state(), &committed.header.state);
        self.issuer.edit(|state| {
            assert_eq!(state.reconciliations.as_slice(), std::slice::from_ref(latest));
            assert_eq!(state.restores.as_slice(), std::slice::from_ref(latest));
            assert_eq!(state.consumes, 3);
        });
        let snapshot = resumed.checkpoint(&self.authority(&self.pins), &mut no_cost).unwrap();
        assert_eq!(snapshot.header.manifest_sha256, committed.header.manifest_sha256);
        assert_eq!(snapshot.tensors, committed.tensors);
    }
}

fn expect_admission(result: Result<Trainer>, expected: &str, marker: &str) {
    match result {
        Err(Error::Admission(actual)) if actual == expected => {}
        Err(other) => panic!("unexpected synthetic CPU FIT bridge refusal: {other:?}"),
        Ok(_) => panic!("cpu-fit bridge: {marker}"),
    }
}

fn assert_update(initial: &Checkpoint, committed: &Checkpoint) {
    let old = initial.tensors.iter().find(|tensor| tensor.name == "emb.weight").unwrap();
    let new = committed.tensors.iter().find(|tensor| tensor.name == "emb.weight").unwrap();
    assert_ne!(new.weight, old.weight);
    assert_eq!(new.moment_step, 1);
    assert!(new.first.iter().any(|&bits| f32::from_bits(bits) != 0.0));
    assert!(new.second.iter().any(|&bits| f32::from_bits(bits) > 0.0));
}

fn check_measurements(plan: &Plan, bundle: &Bundle, attempt: &AttemptRecord, fault: Fault) {
    let lengths =
        [bundle.staged_objects[0].bytes.len() / 4, bundle.staged_objects[1].bytes.len() / 4];
    let mut samples: Vec<_> =
        attempt.samples.iter().map(|sample| (sample.index, sample.tokens)).collect();
    samples.sort_unstable();
    if fault == Fault::Sample {
        samples[0].1 -= 1;
    }
    assert_eq!(samples, [(0, lengths[0]), (1, lengths[1])], "cpu-fit bridge: sampled lane lengths");
    let positions: Value = serde_json::from_str(&bundle.positions_json).unwrap();
    let train = positions["train"].as_array().unwrap();
    assert_eq!(train.len(), lengths.len());
    let mut eligible = 0;
    for (position, length) in train.iter().zip(lengths) {
        assert_eq!(position["tokens"], length);
        assert_eq!(position["segment_starts"], json!([]));
        let flags = position["observed"].as_array().unwrap();
        assert_eq!(flags.len(), length - 1);
        assert!(flags.iter().all(|flag| flag.as_bool() == Some(true)));
        eligible += flags.len() as u128;
    }
    let config = &plan.run().arm(ARM).model;
    let per_head: usize = lengths
        .iter()
        .flat_map(|&length| 1..=length)
        .map(|query| query.min(config.window.unwrap()))
        .sum();
    let targets = attempt.work.target_tokens - u128::from(fault == Fault::Targets);
    let padding = attempt.work.padded_positions - u128::from(fault == Fault::Padding);
    let attention = attempt.work.legal_attention_pairs - u128::from(fault == Fault::Attention);
    assert_eq!(targets, eligible, "cpu-fit bridge: measured targets");
    assert_eq!(
        padding,
        (2 * lengths[0].max(lengths[1])) as u128,
        "cpu-fit bridge: measured padding"
    );
    assert_eq!(
        attention,
        (per_head * config.heads * (config.middle_passes + 2)) as u128,
        "cpu-fit bridge: measured attention"
    );
}
