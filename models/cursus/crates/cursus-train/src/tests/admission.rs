use std::cell::Cell;
use std::io::Cursor;

use serde_json::json;

use crate::admission::{Authority, AuthorityProvider, ManifestPins, Purpose, TrustedGrant};
use crate::manifest::{InputManifest, RunManifest, sha256};

use super::fixtures::{D2, D3, fixture};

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
    let mut altered = f.grant.clone();
    altered["sources"] = f.input["sources"].clone();
    altered["sources"][1]["revision"] = json!("changed-revision");
    let bytes = serde_json::to_vec(&altered).unwrap();
    let trusted = [TrustedGrant { bytes: &bytes, expected_sha256: &digest }];
    assert!(plan.authorize(&Authority { grants: &trusted, ..accepted }, Purpose::Train).is_err());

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
    f.input["token_shards"][0]["partition"] = json!("final");
    assert!(f.plan().is_err());
}

#[test]
fn scoped_model_text_requires_both_independent_pins() {
    use crate::admission::test_evidence_digest;
    use std::collections::BTreeMap;

    // Wire-contract fixture only. It deliberately uses a different source object and the two
    // scoped fields. Ordinary checker issuance is exercised separately; N-3b owns scoped issuance.
    let mut f = fixture();
    f.input["sources"][0]["origin"] = json!("open_model_written");
    f.input["sources"][0]["sha256"] = json!(sha256(b"synthetic model-authored passage"));
    let shard = json!(sha256(b"independent open-text wire fixture"));
    f.receipt["shards"][0] = shard.clone();
    f.input["record_shards"][0]["sha256"] = shard.clone();
    f.input["token_shards"][0]["records"][0] = shard;
    f.receipt["grant_sha256"] = json!(D2);
    f.receipt["tokenizer_binding_sha256"] = json!(D3);
    let body = f
        .receipt
        .as_object()
        .unwrap()
        .iter()
        .filter(|(key, _)| key.as_str() != "receipt")
        .map(|(key, val)| (key.clone(), val.clone()))
        .collect::<BTreeMap<_, _>>();
    f.receipt["receipt"] = json!(test_evidence_digest(&body).unwrap());
    let plan = f.plan().unwrap();
    let pins = f.pins();
    let grant = f.grant_bytes();
    let digest = sha256(&grant);
    let approved = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
    let authority = Authority { pins: &pins, grants: &approved, now_unix: 1 };
    let staged = plan.stage(&authority, Purpose::Train, |id, len| f.read(id, len)).unwrap();
    assert_eq!(
        plan.sample(&authority, Purpose::Train, &staged, 0, |bytes| bytes.len()).unwrap(),
        16
    );

    let substituted = ManifestPins { open_text: None, ..pins.clone() };
    let denied = Authority { pins: &substituted, ..authority };
    let calls = Cell::new(0);
    assert!(plan.sample(&denied, Purpose::Train, &staged, 0, |_| calls.set(1)).is_err());
    assert_eq!(calls.get(), 0);
    assert!(
        plan.stage(&denied, Purpose::Train, |id, len| {
            calls.set(1);
            f.read(id, len)
        })
        .is_err()
    );
    assert_eq!(calls.get(), 0);
    f.receipt.as_object_mut().unwrap().remove("tokenizer_binding_sha256");
    assert!(f.plan().is_err());
}
