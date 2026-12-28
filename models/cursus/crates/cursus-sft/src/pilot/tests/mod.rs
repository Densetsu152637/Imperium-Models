mod expiry;
mod export;
mod fixture;
mod positions;
mod wire;

use cursus_data::long_context::{Form, GrantRecord, Origin, Partition, Stage, Storage};
use cursus_train::manifest::sha256;
use serde_json::{Value, json};

use super::{Build, Mode, Operation, PilotError, TrustedPermit, build, produce, projection};
use fixture::{
    CONFIRMATION, EXPIRY, Fixture, MODEL, Origins, SHORT, TOKENIZER, TRAIN, TRANSFORMS, oracle,
};
use wire::{Wire, assert_round_trip};

const GOLDEN: &str = "150c38c4015779f4a76a236e0366dd86841566c6e9aea18ba4869e7e0cd38c2b";

#[test]
fn pilot_manifest_accepted_by_trainer() {
    for origins in [Origins::Human, Origins::Mixed, Origins::ModelWritten] {
        let fixture = Fixture::new(origins);
        let pilot = fixture.build().unwrap();
        let mut wire = Wire::new(&pilot);
        assert_scoped_projection(&wire, origins);
        assert_round_trip(&wire, &pilot);
        let input = pilot.manifest_bytes().to_vec();
        let positions = pilot.positions_bytes().to_vec();
        let positions_sha256 = pilot.positions_sha256().to_owned();
        let checkpoint = pilot.into_private_checkpoint();

        let verified = oracle(&json!({
            "collision": checkpoint.collision, "input": wire.input, "receipt": wire.receipt,
            "tokenizer": std::str::from_utf8(TOKENIZER).unwrap(),
            "ordinary": origins == Origins::Human, "exclusion": fixture.exclusion,
            "exclusion_sha256": fixture.exclusion_sha256,
        }));
        assert_canonical_golden(verified["golden"].as_str());
        assert_eq!(verified["tokenizer"], wire.input["tokenizer"]);
        assert_eq!(verified["checked"].as_str(), Some(wire.checked_pin.as_str()));

        let permit = fixture.permit(Operation::Resume, Some(&checkpoint));
        let resumed = fixture.resume(&checkpoint, &permit).unwrap();
        let resumed_wire = Wire::new(&resumed);
        assert_scoped_projection(&resumed_wire, origins);
        assert_round_trip(&resumed_wire, &resumed);
        assert_eq!(resumed.manifest_bytes(), input);
        assert_eq!(resumed.positions_bytes(), positions);
        assert_eq!(resumed.positions_sha256(), positions_sha256);
        resumed.verify_positions_bytes(&positions).unwrap();
        assert_eq!(resumed.checked_input_sha256(), wire.checked_pin);
        assert_eq!(resumed.receipt_bytes(), serde_json::to_vec(&wire.receipt).unwrap());

        if origins == Origins::ModelWritten {
            assert_eq!(checkpoint.collision.lineage[MODEL]["model_corpus"]["licence"], "CC0-1.0");
            refusal_cases(&mut wire);
        } else if origins == Origins::Human {
            wire.receipt = verified["ordinary"].clone();
            wire.checked_pin = verified["ordinary_pin"].as_str().unwrap().into();
            assert!(wire.receipt.get("grant_sha256").is_none());
            assert!(wire.receipt.get("tokenizer_binding_sha256").is_none());
            assert_round_trip(&wire, &resumed);
        }
    }
}

fn assert_canonical_golden(python_digest: Option<&str>) {
    let escaped =
        br#"{"evidence_sha256":"fictional","input":{"a":["\u00e9","\ud83e\udd80","\u007f"]},"z":{"a":1,"b":2}}"#;
    let exact_digest = sha256(escaped);
    let rust_digest = projection::canonical_digest(&json!({
        "z": {"b": 2, "a": 1}, "input": {"a": ["é", "🦀", "\u{7f}"]},
        "evidence_sha256": "fictional",
    }))
    .unwrap();
    assert_eq!(
        (exact_digest.as_str(), rust_digest.as_str(), python_digest),
        (GOLDEN, GOLDEN, Some(GOLDEN)),
        "golden digests from the exact escaped bytes, Rust, and Python, in that order"
    );
}

fn assert_scoped_projection(wire: &Wire, origins: Origins) {
    let sources = wire.input["sources"].as_array().unwrap();
    let model = sources.iter().find(|source| source["id"] == MODEL).unwrap();
    for source in sources {
        let expected = match (origins, source["id"].as_str().unwrap()) {
            (Origins::ModelWritten, MODEL) => "open_model_written",
            (Origins::Mixed | Origins::ModelWritten, "dev-d") => "independent_synthetic",
            _ => "open_human_written",
        };
        assert_eq!(source["origin"], expected);
    }
    assert_eq!(model["rights"], "cc0-1.0");
    assert_eq!(model["transform"], serde_json::to_string(&TRANSFORMS).unwrap());
    assert_eq!(model["ancestry"], json!([TRAIN]));
    assert_eq!(model["clearance_sha256"], wire.receipt["grant_sha256"]);
    assert_eq!(wire.input["lineage_sha256"], wire.receipt["lineage"]);
    assert_eq!(wire.input["record_shards"][0]["record_ids"], json!([TRAIN, MODEL, SHORT]));
    assert_eq!(wire.input["record_shards"][0]["source_ids"], json!([TRAIN, MODEL, SHORT]));
    assert_eq!(wire.input["token_shards"][0]["records"], json!([wire.receipt["shards"][0]]));
    assert_eq!(wire.input["token_shards"][2]["records"], json!([wire.receipt["shards"][1]]));
    assert!(wire.receipt.get("tokenizer_binding_sha256").is_some());
}

fn refusal_cases(wire: &mut Wire) {
    let original = wire.input.clone();
    wire.input.as_object_mut().unwrap().remove("lineage_sha256");
    assert!(matches!(wire.plan(), Err(cursus_train::Error::Json(_))));

    wire.input = original.clone();
    wire.input["record_shards"][0]["record_ids"].as_array_mut().unwrap().swap(0, 1);
    assert!(matches!(wire.plan(), Err(cursus_train::Error::Admission(_))));

    // Keep the independently checked receipt and input pin. Renew the presented run, raw
    // input checksum, and trainer grant so the swapped association reaches the independent pin.
    wire.input = original.clone();
    wire.input["record_shards"][0]["source_ids"].as_array_mut().unwrap().swap(0, 1);
    assert_checked_pin_refuses(wire);

    wire.input = original.clone();
    wire.input["token_shards"].as_array_mut().unwrap().swap(0, 1);
    assert_checked_pin_refuses(wire);

    for (field, changed) in [
        ("origin", json!("open_human_written")),
        ("rights", json!("mit")),
        ("ancestry", json!([])),
        ("provenance_sha256", json!("f".repeat(64))),
        ("clearance_sha256", json!("b".repeat(64))),
    ] {
        wire.input = original.clone();
        let sources = wire.input["sources"].as_array_mut().unwrap();
        let model = sources.iter_mut().find(|source| source["id"] == MODEL).unwrap();
        model[field] = changed;
        assert_checked_pin_refuses(wire);
    }
    wire.input = original;
    wire.receipt["receipt"] = json!("0".repeat(64));
    assert!(matches!(wire.plan(), Err(cursus_train::Error::Admission(_))));
}

fn assert_checked_pin_refuses(wire: &Wire) {
    assert!(matches!(
        wire.refusal(),
        cursus_train::Error::Admission("independently checked input binding differs")
    ));
}

#[test]
fn pilot_permissions_refuse_before_source_io() {
    let mut fixture = Fixture::new(Origins::ModelWritten);
    let permit = fixture.permit(Operation::Build, None);
    assert!(matches!(
        build(&fixture.request(), &fixture.trusted(), None, &fixture.reader, &fixture.checker),
        Err(PilotError::Refused("pilot input permit required"))
    ));
    let untrusted = TrustedPermit { bytes: &permit, expected_sha256: &"a".repeat(64) };
    denied_before_io(
        &fixture,
        produce(
            &fixture.request(),
            &fixture.trusted(),
            Some(untrusted),
            &fixture.reader,
            &fixture.checker,
            Build::New(Mode::Synthetic),
        ),
        "pilot permit differs",
    );
    let expired = |changed| {
        let mut permit: Value = serde_json::from_slice(&permit).unwrap();
        permit["expires_unix"] = json!(changed);
        serde_json::to_vec(&permit).unwrap()
    };
    denied_before_io(&fixture, fixture.build_with(&expired(10)), "permit expiry");
    let production = serde_json::to_vec(&{
        let mut record: Value = serde_json::from_slice(&permit).unwrap();
        record["expires_unix"] = json!(u64::MAX);
        record
    })
    .unwrap();
    denied_before_io(
        &fixture,
        build(
            &fixture.request(),
            &fixture.trusted(),
            Some(TrustedPermit { bytes: &production, expected_sha256: &sha256(&production) }),
            &fixture.reader,
            &fixture.checker,
        ),
        "pinned 32k tokenizer",
    );
    let mut unresolved: Value = serde_json::from_slice(&permit).unwrap();
    unresolved["independently_disjoint"] = json!(false);
    denied_before_io(
        &fixture,
        fixture.build_with(&serde_json::to_vec(&unresolved).unwrap()),
        "independent provenance",
    );

    fixture.plan.shards.swap(0, 1);
    denied_before_io(&fixture, fixture.build_with(&permit), "pilot request");
    fixture.plan.shards.swap(0, 1);
    fixture.plan.tokenizer.path = "renamed-tokenizer.json".into();
    denied_before_io(&fixture, fixture.build_with(&permit), "pilot request");
    fixture.plan.tokenizer.path = "tokenizer.json".into();
    fixture.plan.materials.get_mut(TRAIN).unwrap().storage =
        Storage::File { path: "renamed-source.txt".into(), inputs: vec![] };
    denied_before_io(&fixture, fixture.build_with(&permit), "pilot request");
    fixture.plan.materials.get_mut(TRAIN).unwrap().storage =
        Storage::File { path: "a.txt".into(), inputs: vec![] };
    fixture.plan.shards[0].records[0].weight = 2;
    denied_before_io(&fixture, fixture.build(), "unit sampling weights");
    fixture.plan.shards[0].records[0].weight = 1;

    let wrong_stage = fixture.permit(Operation::Resume, None);
    denied_before_io(&fixture, fixture.build_with(&wrong_stage), "operation");
    let baseline = fixture.build().unwrap().into_private_checkpoint();
    let resume = fixture.permit(Operation::Resume, Some(&baseline));
    fixture.reader.reads.set(0);
    let mut changed = baseline.clone();
    changed.receipt.as_mut().unwrap().receipt = "0".repeat(64);
    denied_before_io(&fixture, fixture.resume(&changed, &resume), "resume checkpoint");
    fixture.clock = || EXPIRY;
    denied_before_io(&fixture, fixture.resume(&baseline, &resume), "source grant expired");
}

#[test]
fn pilot_rejects_unverified_origins_and_changed_model_approval_before_io() {
    for origin in [
        Origin::TeacherOutput,
        Origin::DistillationTarget,
        Origin::ModelWritten,
        Origin::Ratio,
        Origin::TokenEra,
        Origin::LegacyEmperor,
        Origin::Unknown,
    ] {
        let mut fixture = Fixture::new(Origins::Human);
        fixture.plan.materials.get_mut(TRAIN).unwrap().origin = origin;
        fixture.approve_sources();
        denied_before_io(&fixture, fixture.build(), "ineligible");
    }
    let mut missing = Fixture::new(Origins::Human);
    missing.plan.materials.get_mut(MODEL).unwrap().storage =
        Storage::File { path: "b.txt".into(), inputs: vec!["unproven-parent".into()] };
    denied_before_io(&missing, missing.build(), "missing lineage");

    let mut fixture = Fixture::new(Origins::ModelWritten);
    fixture.plan.materials.get_mut(MODEL).unwrap().form = Form::Workflow {
        ops: [("generic".into(), "fictional-check".into())].into(),
        edges: vec![],
    };
    fixture.approve_sources();
    denied_before_io(&fixture, fixture.build(), "plain text only");
    fixture.plan.materials.get_mut(MODEL).unwrap().form = Form::PlainText;
    fixture.approve_sources();
    fixture.plan.materials.get_mut(MODEL).unwrap().licence = String::new();
    fixture.approve_sources();
    denied_before_io(&fixture, fixture.build(), "open rights");
    fixture.plan.materials.get_mut(MODEL).unwrap().licence = "MIT".into();
    denied_before_io(&fixture, fixture.build(), "stale fingerprint");

    let mut fixture = Fixture::new(Origins::ModelWritten);
    let mut grants: GrantRecord = serde_json::from_slice(&fixture.grants).unwrap();
    let entry = grants.entries.iter_mut().find(|grant| grant.model_corpus.is_some()).unwrap();
    entry.model_corpus.as_mut().unwrap().source = "forged-origin".into();
    fixture.grants = serde_json::to_vec(&grants).unwrap();
    fixture.grants_sha256 = sha256(&fixture.grants);
    denied_before_io(&fixture, fixture.build(), "model corpus identity");

    let mut fixture = Fixture::new(Origins::ModelWritten);
    let child = fixture.plan.materials.get_mut(TRAIN).unwrap();
    child.storage = Storage::File { path: "a.txt".into(), inputs: vec![MODEL.into()] };
    let parent = fixture.plan.materials.get_mut(MODEL).unwrap();
    parent.storage = Storage::File { path: "b.txt".into(), inputs: vec![] };
    fixture.approve_sources();
    denied_before_io(&fixture, fixture.build(), "open model corpus ancestry");
}

#[test]
fn pilot_checker_excludes_direct_and_transformed_held_out_material() {
    let mut direct = Fixture::new(Origins::Human);
    direct.replace_text(TRAIN, CONFIRMATION);
    direct.approve_sources();
    assert!(direct.build().err().unwrap().to_string().contains("held-out source"));

    let mut transformed = Fixture::new(Origins::Human);
    transformed.plan.materials.get_mut(MODEL).unwrap().form = Form::Workflow {
        ops: [
            ("renamed-one".into(), "fictional-parse-r".into()),
            ("renamed-two".into(), "fictional-score-r".into()),
        ]
        .into(),
        edges: vec![["renamed-one".into(), "renamed-two".into()]],
    };
    transformed.approve_sources();
    assert!(transformed.build().err().unwrap().to_string().contains("workflow"));

    let mut undisclosed = Fixture::new(Origins::Human);
    let old = undisclosed.permit(Operation::Build, None);
    undisclosed.plan.families.get_mut("train").unwrap().partition = Partition::Confirmation;
    denied_before_io(&undisclosed, undisclosed.build_with(&old), "pilot request");

    let mut changed_seal = Fixture::new(Origins::Human);
    changed_seal.exclusion["version"] = json!("substitution");
    denied_before_io(&changed_seal, changed_seal.build(), "exclusion");
    let mut fallback = Fixture::new(Origins::Human);
    fallback.plan.training_stage = Stage::Pretraining;
    denied_before_io(&fallback, fallback.build(), "pilot stages");
}

#[test]
fn pilot_requires_complete_independently_reviewed_exclusions_before_source_io() {
    let valid = Fixture::new(Origins::Human);
    assert!(valid.build().is_ok());

    let mut empty = Fixture::new(Origins::Human);
    empty.exclusion["entries"] = json!([]);
    let mut inventory = reseal(&mut empty);
    repin_review(&mut empty, &inventory);
    denied_before_io(&empty, empty.build(), "exclusion seal must contain");

    // Retain the complete reviewed inventory. Renew just the owner's exact seal pin and permit.
    // Intact entry membership is insufficient when the presented seal order has changed.
    let mut reordered = Fixture::new(Origins::Human);
    reordered.exclusion["entries"].as_array_mut().unwrap().swap(0, 1);
    reordered.exclusion_sha256 = projection::canonical_digest(&reordered.exclusion).unwrap();
    denied_before_io(&reordered, reordered.build(), "seal differs from the reviewed inventory");

    let mut subset = Fixture::new(Origins::Human);
    subset.exclusion["entries"].as_array_mut().unwrap().remove(1);
    inventory = reseal(&mut subset);
    repin_review(&mut subset, &inventory);
    denied_before_io(&subset, subset.build(), "complete reviewed exclusion inventory");

    let mut substituted = Fixture::new(Origins::Human);
    substituted.exclusion["entries"][0]["family"] = json!("0".repeat(64));
    inventory = reseal(&mut substituted);
    repin_review(&mut substituted, &inventory);
    denied_before_io(&substituted, substituted.build(), "complete reviewed exclusion inventory");

    let mut missing_partition = Fixture::new(Origins::Human);
    inventory = serde_json::from_slice(&missing_partition.reviewed_exclusion).unwrap();
    inventory.as_object_mut().unwrap().remove("reserved");
    repin_review(&mut missing_partition, &inventory);
    denied_before_io(&missing_partition, missing_partition.build(), "missing field");

    let mut empty_partition = Fixture::new(Origins::Human);
    inventory = serde_json::from_slice(&empty_partition.reviewed_exclusion).unwrap();
    inventory["reserved"] = json!([]);
    repin_review(&mut empty_partition, &inventory);
    denied_before_io(&empty_partition, empty_partition.build(), "exclusion partition is empty");

    let mut reclassified = Fixture::new(Origins::Human);
    inventory = serde_json::from_slice(&reclassified.reviewed_exclusion).unwrap();
    let confirmation = std::mem::take(&mut inventory["confirmation"]);
    let final_set = std::mem::replace(&mut inventory["final"], confirmation);
    inventory["confirmation"] = final_set;
    reclassified.reviewed_exclusion = serde_json::to_vec(&inventory).unwrap();
    denied_before_io(&reclassified, reclassified.build(), "independent pin");
}

// Model a proposed new seal carrying a fresh digest but the original reviewed membership.
fn reseal(fixture: &mut Fixture) -> Value {
    fixture.exclusion_sha256 = projection::canonical_digest(&fixture.exclusion).unwrap();
    let mut inventory: Value = serde_json::from_slice(&fixture.reviewed_exclusion).unwrap();
    inventory["seal_sha256"] = json!(fixture.exclusion_sha256);
    inventory
}

fn repin_review(fixture: &mut Fixture, inventory: &Value) {
    fixture.reviewed_exclusion = serde_json::to_vec(inventory).unwrap();
    fixture.reviewed_exclusion_sha256 = sha256(&fixture.reviewed_exclusion);
}

fn denied_before_io(fixture: &Fixture, result: super::Result<super::CheckedPilot>, reason: &str) {
    let error = result.err().expect("the pilot must fail closed");
    assert!(error.to_string().contains(reason), "{reason}: {error}");
    assert_eq!(fixture.reader.reads.get(), 0);
}
