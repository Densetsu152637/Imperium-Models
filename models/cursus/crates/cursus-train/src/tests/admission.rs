use std::cell::Cell;
use std::io::Cursor;

use serde_json::json;

use crate::admission::{Authority, AuthorityProvider, ManifestPins, Purpose, TrustedGrant};
use crate::manifest::{InputManifest, RunManifest, sha256};

use super::fixtures::{D2, D3, fixture, scoped_fixture};

#[test]
fn manifest_strict() {
    let f = fixture();
    assert!(RunManifest::parse(&f.run_bytes()).is_ok());
    for key in f.run.as_object().unwrap().keys() {
        let mut incomplete = f.run.clone();
        incomplete.as_object_mut().unwrap().remove(key);
        assert!(RunManifest::parse(incomplete.to_string().as_bytes()).is_err(), "{key}");
    }
    let mut missing_window = f.run.clone();
    missing_window["arms"][0]["model"].as_object_mut().unwrap().remove("window");
    assert!(RunManifest::parse(missing_window.to_string().as_bytes()).is_err());
    let duplicate = f.run.to_string().replacen('{', r#"{"version":1,"#, 1);
    assert!(RunManifest::parse(duplicate.as_bytes()).is_err());
}

#[test]
fn input_manifest_schema() {
    assert!(InputManifest::parse(include_bytes!("../../fixtures/input-v1.json")).is_ok());
    let f = fixture();
    assert!(f.plan().is_ok());
    for key in [
        "lineage_sha256",
        "record_shards",
        "sources",
        "tokenizer",
        "partitions",
        "token_shards",
        "control_sha256",
    ] {
        let mut input = f.input.clone();
        input.as_object_mut().unwrap().remove(key);
        assert!(InputManifest::parse(input.to_string().as_bytes()).is_err(), "{key}");
    }
    for (key, value) in [("tokenizer_sha256", json!(D3)), ("range", json!({"start":1,"end":16}))] {
        let mut input = f.input.clone();
        input["token_shards"][0][key] = value;
        assert!(InputManifest::parse(input.to_string().as_bytes()).is_err());
    }
    for key in [
        "shards",
        "lineage",
        "splits",
        "exclusion_digest",
        "checker_revision",
        "records",
        "receipt",
    ] {
        let mut changed = fixture();
        changed.receipt.as_object_mut().unwrap().remove(key);
        assert!(changed.plan().is_err(), "{key}");
    }
    let mut reordered = fixture();
    reordered.input["record_shards"].as_array_mut().unwrap().swap(0, 1);
    assert!(reordered.plan().is_err());
    let mut stale = fixture();
    stale.receipt["lineage"] = json!(D2);
    assert!(stale.plan().is_err());
}

#[test]
fn admission_vectors() {
    let f = fixture();
    let plan = f.plan().unwrap();
    let pins = f.pins();
    let grant = f.grant_bytes();
    let digest = sha256(&grant);
    let trusted = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
    let accepted = Authority { pins: &pins, grants: &trusted, now_unix: 1 };
    assert!(plan.authorize(&accepted, Purpose::Train).is_ok());
    assert!(plan.authorize(&Authority { now_unix: 100, ..accepted }, Purpose::Train).is_err());
    assert!(plan.authorize(&Authority { grants: &[], ..accepted }, Purpose::Train).is_err());
    let incorrect = ManifestPins { exclusion_sha256: D3.into(), ..f.pins() };
    assert!(plan.authorize(&Authority { pins: &incorrect, ..accepted }, Purpose::Train).is_err());

    for category in [
        "unknown",
        "teacher",
        "teacher_labels",
        "distilled",
        "ratio",
        "quarantined",
        "unverified_model_written",
    ] {
        let mut changed = fixture();
        changed.input["sources"][1]["origin"] = json!(category);
        assert!(changed.plan().is_err(), "{category}");
    }
    let mut altered: serde_json::Value = serde_json::from_slice(&grant).unwrap();
    altered["sources"][1]["revision"] = json!("changed-revision");
    let bytes = serde_json::to_vec(&altered).unwrap();
    let altered_digest = sha256(&bytes);
    let trusted = [TrustedGrant { bytes: &bytes, expected_sha256: &altered_digest }];
    assert!(matches!(
        plan.authorize(&Authority { grants: &trusted, ..accepted }, Purpose::Train),
        Err(crate::Error::Admission("grant identity, provenance, stage or validity differs"))
    ));

    let mut unauthorized_model_text = fixture();
    unauthorized_model_text.input["sources"][0]["origin"] = json!("open_model_written");
    assert!(unauthorized_model_text.plan().is_err());
}

struct ChangingAuthority<'a> {
    base: Authority<'a>,
    now: &'a Cell<u64>,
}

impl AuthorityProvider for ChangingAuthority<'_> {
    fn current(&self) -> crate::Result<Authority<'_>> {
        Ok(Authority { now_unix: self.now.get(), ..self.base })
    }
}

#[test]
fn refusal_reads_nothing() {
    let f = fixture();
    let plan = f.plan().unwrap();
    let pins = f.pins();
    let grant = f.grant_bytes();
    let digest = sha256(&grant);
    let trusted = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
    let reads = Cell::new(0);
    let stage_reads = Cell::new(0);
    let expired = Authority { pins: &pins, grants: &trusted, now_unix: 100 };
    let current = Authority { now_unix: 1, ..expired };
    let open = |digest: &str, len| {
        stage_reads.set(stage_reads.get() + 1);
        f.read(digest, len)
    };
    assert!(plan.stage(&expired, Purpose::Train, open).is_err());
    assert_eq!(stage_reads.get(), 0);
    let staged = plan.stage(&current, Purpose::Train, open).unwrap();
    assert!(
        plan.sample(&expired, Purpose::Train, &staged, 0, |_| reads.set(reads.get() + 1)).is_err()
    );
    plan.sample(&current, Purpose::Train, &staged, 0, |actual| {
        reads.set(reads.get() + 1);
        assert_eq!(actual, f.objects[0].as_slice());
    })
    .unwrap();
    assert_eq!(reads.get(), 1);
    assert!(
        plan.sample_metered(
            &current,
            Purpose::Train,
            (&staged).into(),
            0,
            || Err(crate::Error::Admission("live fit withdrawn")),
            |_| reads.set(reads.get() + 1)
        )
        .is_err()
    );
    assert_eq!(reads.get(), 1);
    assert!(plan.stage(&current, Purpose::Train, |_, len| Ok(Cursor::new(vec![0; len]))).is_err());
    let now = Cell::new(1);
    let authority = ChangingAuthority { base: current, now: &now };
    stage_reads.set(0);
    let refused = plan.stage(&authority, Purpose::Train, |digest, len| {
        stage_reads.set(stage_reads.get() + 1);
        now.set(100);
        f.read(digest, len)
    });
    assert!(refused.is_err());
    assert_eq!(stage_reads.get(), 1);
}

#[test]
fn permissions_are_separate() {
    let mut f = fixture();
    f.grant["uses"] = json!([{"purpose":"train","partition":"train"}]);
    let plan = f.plan().unwrap();
    let pins = f.pins();
    let grant = f.grant_bytes();
    let digest = sha256(&grant);
    let grants = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
    let authority = Authority { pins: &pins, grants: &grants, now_unix: 1 };
    assert!(plan.authorize(&authority, Purpose::Train).is_ok());
    for purpose in [Purpose::Tune, Purpose::Tokenizer, Purpose::Evaluate] {
        assert!(plan.authorize(&authority, purpose).is_err());
    }
    for (purpose, partition) in [(Purpose::Tune, "development"), (Purpose::Tokenizer, "train")] {
        let mut issued: serde_json::Value = serde_json::from_slice(&grant).unwrap();
        issued["uses"] = json!([{"purpose":purpose,"partition":partition}]);
        let bytes = serde_json::to_vec(&issued).unwrap();
        let expected = sha256(&bytes);
        let approved = [TrustedGrant { bytes: &bytes, expected_sha256: &expected }];
        let separate = Authority { grants: &approved, ..authority };
        assert!(plan.authorize(&separate, purpose).is_ok());
        assert!(plan.authorize(&separate, Purpose::Train).is_err());
    }
    for partition in ["confirmation", "final"] {
        f.input["token_shards"][0]["partition"] = json!(partition);
        assert!(f.plan().is_err());
    }
}

#[test]
fn scoped_model_text_requires_both_independent_pins() {
    use super::fixtures::scoped_fixture;
    use super::life::{no_cost, resume, start};
    use crate::manifest::ArmId;

    for model_text in [false, true] {
        let f = scoped_fixture(model_text);
        let plan = f.plan().unwrap();
        let pins = f.pins();
        let grant = f.grant_bytes();
        let digest = sha256(&grant);
        let approved = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
        let authority = Authority { pins: &pins, grants: &approved, now_unix: 1 };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checked");
        let arm = ArmId::FixedSharedMiddle;

        let staged = plan.stage(&authority, Purpose::Train, |id, len| f.read(id, len)).unwrap();
        assert_eq!(
            plan.sample(&authority, Purpose::Train, &staged, 0, |bytes| bytes.len()).unwrap(),
            16
        );
        let mut trainer = start(&plan, &authority, arm, &path).unwrap();
        trainer.step(&authority, &staged, &mut no_cost).unwrap();
        let committed = std::fs::read(&path).unwrap();
        assert_eq!(resume(&plan, &authority, arm, &path).unwrap().state().step, 1);

        let substituted = ManifestPins { open_text: None, ..pins.clone() };
        let wrong_scope = Authority { pins: &substituted, ..authority };
        let stage_reads = Cell::new(0);
        let samples = Cell::new(0);
        assert!(plan.sample(&wrong_scope, Purpose::Train, &staged, 0, |_| samples.set(1)).is_err());
        assert!(
            plan.stage(&wrong_scope, Purpose::Train, |id, len| {
                stage_reads.set(1);
                f.read(id, len)
            })
            .is_err()
        );
        assert_eq!(samples.get(), 0);
        assert_eq!(stage_reads.get(), 0);
        assert!(
            trainer
                .step(&wrong_scope, &staged, &mut |_| panic!("observer called on refusal"))
                .is_err()
        );
        assert!(resume(&plan, &wrong_scope, arm, &path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), committed);

        for (field, value) in [
            ("stage", json!("pilot")),
            ("uses", json!([{"purpose":"tokenizer","partition":"train"}])),
            ("expires_unix", json!(1)),
        ] {
            let mut record: serde_json::Value = serde_json::from_slice(&grant).unwrap();
            record[field] = value;
            let bytes = serde_json::to_vec(&record).unwrap();
            let digest = sha256(&bytes);
            let issued = [TrustedGrant { bytes: &bytes, expected_sha256: &digest }];
            let wrong_grant = Authority { grants: &issued, ..authority };
            assert!(plan.authorize(&wrong_grant, Purpose::Train).is_err(), "{field}");
            assert!(resume(&plan, &wrong_grant, arm, &path).is_err(), "{field}");
        }

        for change in 0..5 {
            let mut presented = scoped_fixture(model_text);
            match change {
                0 => presented.input["record_shards"][0]["source_ids"][0] = json!("source-current"),
                1 => presented.input["sources"][2]["ancestry"] = json!([]),
                2 => presented.input["sources"][2]["clearance_sha256"] = json!(D3),
                3 => presented.input["sources"][2]["rights"] = json!("mit"),
                4 => {
                    presented.input["tokenizer"]["merges_sha256"] = json!(D2);
                    presented.run["tokenizer"] = presented.input["tokenizer"].clone();
                }
                _ => unreachable!(),
            }
            let changed_plan = presented.plan().unwrap();
            let envelope = presented.pins();
            let authority = Authority { pins: &envelope, ..authority };
            let result = changed_plan.stage(
                &authority,
                Purpose::Train,
                |_, _| -> std::io::Result<Cursor<Vec<u8>>> {
                    panic!("opened a source with an altered checker-to-input binding");
                },
            );
            assert!(matches!(
                result,
                Err(crate::Error::Admission("independently checked input binding differs"))
            ));
        }
    }
}

#[test]
fn checker_binding_wire_examples() {
    use crate::admission::test_evidence_digest;

    let mut example =
        json!({"receipt":"fictional","input":{"source":"café/😀\"\n","record_ids":["B","A"]}});
    let digest = "d11cc935c2c07fc65d334cdfa88f3a077365dcb049d57fc7379950ed3c318277";
    assert_eq!(test_evidence_digest(&example).unwrap(), digest);
    example["input"]["record_ids"].as_array_mut().unwrap().swap(0, 1);
    assert_ne!(test_evidence_digest(&example).unwrap(), digest);
}

#[test]
fn fit_recheck_validates_time_and_grants_from_one_snapshot() {
    struct Withdraw<'a> {
        approval: Authority<'a>,
        calls: Cell<usize>,
    }
    impl AuthorityProvider for Withdraw<'_> {
        fn current(&self) -> crate::Result<Authority<'_>> {
            let calls = self.calls.get();
            self.calls.set(calls + 1);
            let grants = if calls == 0 { self.approval.grants } else { &[] };
            Ok(Authority { grants, ..self.approval })
        }
    }

    let fixture = scoped_fixture(true);
    let plan = fixture.plan().unwrap();
    let bytes = fixture.grant_bytes();
    let digest = sha256(&bytes);
    let pins = fixture.pins();
    let grants = [TrustedGrant { bytes: &bytes, expected_sha256: &digest }];
    let provider = Withdraw {
        approval: Authority { pins: &pins, grants: &grants, now_unix: 1 },
        calls: Cell::new(0),
    };
    assert!(crate::device::check_session(&plan, &provider, Purpose::Train, 100, None).is_ok());
    assert_eq!(provider.calls.get(), 1);
    assert!(crate::device::check_session(&plan, &provider, Purpose::Train, 100, None).is_err());
    assert_eq!(provider.calls.get(), 2);
}
