use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};

use cursus_train::manifest::sha256;
use serde_json::{Value, json};

use super::super::CheckedPilot;
use super::fixture::{Fixture, Origins};
use super::wire::Wire;

const SCHEMA: &str = "princeps-pilot-fixture/1";
const SCRATCH: &str = "CURSUS_PILOT_SYNTHETIC_SCRATCH";

fn bundle() -> Vec<u8> {
    let fixture = Fixture::new(Origins::ModelWritten);
    let pilot = fixture.build().unwrap();
    let mut wire = Wire::new(&pilot);
    let positions = synthetic_positions(&pilot);
    let checkpoint = pilot.into_private_checkpoint();
    let positions_sha256 = sha256(positions.as_bytes());
    let preregistration = json!({
        "version": "princeps-pilot-input-preregistration/1",
        "checked_input_sha256": wire.checked_pin,
        "positions_sha256": positions_sha256,
        "grant_ids": ["fictional-grant"],
    })
    .to_string();
    wire.preregistration_sha256 = sha256(preregistration.as_bytes());
    let plan = wire.plan().unwrap();
    let pins = wire.pins(&plan);
    let grant = wire.grant_bytes(&pins);
    let open_text = pins.open_text.as_ref().unwrap();
    let staged_objects = plan
        .input()
        .token_shards
        .iter()
        .zip(&checkpoint.token_shards)
        .map(|(shard, bytes)| json!({"sha256": shard.sha256, "bytes": bytes}))
        .collect::<Vec<_>>();
    serde_json::to_vec(&json!({
        "schema": SCHEMA,
        "now_unix": 10,
        "run_json": String::from_utf8(wire.run_bytes()).unwrap(),
        "input_json": String::from_utf8(wire.input_bytes()).unwrap(),
        "receipt_json": String::from_utf8(wire.receipt_bytes()).unwrap(),
        "preregistration_json": preregistration,
        "positions_json": positions,
        "grant_json": String::from_utf8(grant.clone()).unwrap(),
        "staged_objects": staged_objects,
        "pins": {
            "run_sha256": pins.run_sha256,
            "protocol_sha256": pins.protocol_sha256,
            "exclusion_sha256": pins.exclusion_sha256,
            "preregistration_sha256": pins.preregistration_sha256,
            "receipt_sha256": pins.receipt_sha256,
            "evidence_sha256": pins.evidence_sha256,
            "checker_revision": pins.checker_revision,
            "code_revision": pins.code_revision,
            "control_sha256": pins.control_sha256,
            "input_sha256": pins.input_sha256,
            "checked_input_sha256": pins.checked_input_sha256,
            "open_text": {
                "grant_sha256": open_text.grant_sha256,
                "tokenizer_binding_sha256": open_text.tokenizer_binding_sha256,
            },
            "grant_sha256": sha256(&grant),
            "positions_sha256": positions_sha256,
        },
    }))
    .unwrap()
}

fn synthetic_positions(pilot: &CheckedPilot) -> String {
    let mut positions: Value = serde_json::from_slice(pilot.positions_bytes()).unwrap();
    let original = serde_json::to_vec(&positions).unwrap();
    assert_eq!(original.as_slice(), pilot.positions_bytes());
    pilot.verify_positions_bytes(&original).unwrap();
    let first = &mut positions["train"][0];
    let boundary = first["segment_starts"][0].as_u64().unwrap();
    assert!(boundary > 2);
    assert_eq!(first["observed"][1].as_bool(), Some(true));
    // This fixture-only exclusion is additional to the producer's mandatory boundary mask.
    first["observed"][1] = json!(false);
    let overlay = positions.to_string();
    assert_ne!(overlay.as_bytes(), original.as_slice());
    assert!(pilot.verify_positions_bytes(overlay.as_bytes()).is_err());
    overlay
}

#[test]
fn pilot_fixture_bundle_reproduces_exact_bytes_and_binds_positions() {
    let bytes = bundle();
    assert_eq!(bytes, bundle());
    let artifact: Value = serde_json::from_slice(&bytes).unwrap();
    let position_bytes = artifact["positions_json"].as_str().unwrap();
    let preregistration: Value =
        serde_json::from_str(artifact["preregistration_json"].as_str().unwrap()).unwrap();
    assert_eq!(sha256(position_bytes.as_bytes()), artifact["pins"]["positions_sha256"]);
    assert_eq!(preregistration["version"], "princeps-pilot-input-preregistration/1");
    assert_eq!(preregistration["positions_sha256"], artifact["pins"]["positions_sha256"]);
    assert_eq!(
        sha256(artifact["preregistration_json"].as_str().unwrap().as_bytes()),
        artifact["pins"]["preregistration_sha256"]
    );
    let positions: Value = serde_json::from_str(position_bytes).unwrap();
    let input_bytes = artifact["input_json"].as_str().unwrap().as_bytes();
    assert_eq!(sha256(input_bytes), positions["input_sha256"]);
    assert_eq!(positions["input_sha256"], artifact["pins"]["input_sha256"]);
    assert_eq!(serde_json::to_vec(&positions).unwrap().as_slice(), position_bytes.as_bytes());
    let train = positions["train"].as_array().unwrap();
    assert_eq!(train.len(), 2);
    assert_ne!(train[0]["tokens"], train[1]["tokens"]);
    let boundary = train[0]["segment_starts"][0].as_u64().unwrap() as usize;
    assert_eq!(train[0]["observed"][1].as_bool(), Some(false));
    assert_eq!(train[0]["observed"][boundary - 1].as_bool(), Some(false));
    assert_ne!(eligible_count(&train[0]), eligible_count(&train[1]));

    let mut changed_boundary = positions.clone();
    changed_boundary["train"][0]["segment_starts"][0] = json!(boundary + 1);
    let mut changed_mask = positions;
    changed_mask["train"][0]["observed"][1] = json!(true);
    for substituted in [changed_boundary, changed_mask] {
        assert_ne!(
            sha256(substituted.to_string().as_bytes()),
            artifact["pins"]["positions_sha256"]
        );
    }
}

fn eligible_count(shard: &Value) -> usize {
    shard["observed"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|value| value.as_bool() == Some(true))
        .count()
}

#[test]
#[ignore = "explicit synthetic fixture export into a fresh scratch directory for hosted integration"]
fn export_pilot_fixture_bundle() {
    let name = std::env::var(SCRATCH).expect("set the explicit scratch directory name");
    let bytes = bundle();
    let root = std::env::temp_dir().canonicalize().unwrap();
    let path =
        write_bundle(&root, &name, &bytes).expect("create a fresh private pilot scratch file");
    println!("princeps pilot fixture sha256={} path={}", sha256(&bytes), path.display());
}

fn write_bundle(root: &Path, name: &str, bytes: &[u8]) -> io::Result<PathBuf> {
    if !name.strip_prefix("princeps-pilot-").is_some_and(|suffix| {
        !suffix.is_empty()
            && suffix.len() <= 64
            && suffix.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    }) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a single synthetic scratch directory name",
        ));
    }
    let directory = root.join(name);
    let mut builder = DirBuilder::new();
    builder.recursive(false);
    #[cfg(unix)]
    builder.mode(0o700);
    builder.create(&directory)?;

    let path = directory.join("bundle.json");
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options.open(&path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(path)
}

#[test]
fn pilot_bundle_export_creates_fresh_private_output_and_refuses_repeats() {
    let root = tempfile::tempdir().unwrap();
    let name = "princeps-pilot-export-test";
    let original = b"fictional pilot bytes";
    let path = write_bundle(root.path(), name, original).unwrap();
    assert_eq!(fs::read(&path).unwrap(), original);

    #[cfg(unix)]
    {
        let directory = fs::metadata(path.parent().unwrap()).unwrap().permissions();
        let file = fs::metadata(&path).unwrap().permissions();
        assert_eq!(directory.mode() & 0o077, 0);
        assert_eq!(file.mode() & 0o077, 0);
    }

    assert_eq!(
        write_bundle(root.path(), name, b"replacement").unwrap_err().kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(
        write_bundle(root.path(), "princeps-pilot-../../outside", original).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
}

#[test]
fn pilot_fixture_emits_independent_synthetic_pin() {
    let bytes = bundle();
    assert!(bytes == bundle(), "synthetic bundle is not deterministic");

    let root = tempfile::tempdir().unwrap();
    let path = write_bundle(root.path(), "princeps-pilot-pin-control", &bytes).unwrap();
    let stored = fs::read(path).unwrap();
    assert!(stored == bytes, "stored bundle differs from generated bytes");

    let record = synthetic_pin_record(&stored);
    writeln!(std::io::stdout().lock(), "PRINCEPS_SYNTHETIC_PIN_V1 {record}").unwrap();
}

fn synthetic_pin_record(bytes: &[u8]) -> Value {
    use cursus_train::{
        admission::{GrantRecord, Plan},
        manifest::Stage,
    };

    let artifact: Value = serde_json::from_slice(bytes).unwrap();
    let original = |field: &str| artifact[field].as_str().unwrap().as_bytes();
    let plan = Plan::parse(original("run_json"), original("input_json"), original("receipt_json"))
        .unwrap();
    let grant: GrantRecord = serde_json::from_slice(original("grant_json")).unwrap();
    let receipt: Value = serde_json::from_slice(original("receipt_json")).unwrap();
    let positions: Value = serde_json::from_slice(original("positions_json")).unwrap();
    let preregistration: Value = serde_json::from_slice(original("preregistration_json")).unwrap();

    assert_eq!(artifact["schema"].as_str(), Some("princeps-pilot-fixture/1"));
    assert_eq!(plan.run().stage, Stage::Synthetic);
    assert_eq!(plan.input().version, 1);
    assert_eq!(grant.stage, Stage::Synthetic);
    assert_eq!(grant.version, 1);
    assert_eq!(positions["version"].as_str(), Some("princeps-pilot-positions/1"));
    assert_eq!(preregistration["version"].as_str(), Some("princeps-pilot-input-preregistration/1"));

    let mut record = json!({"bundle_sha256": sha256(bytes), "bundle_bytes": bytes.len()});
    for (field, pin) in [
        ("run_json", "run_sha256"),
        ("input_json", "input_sha256"),
        ("positions_json", "positions_sha256"),
        ("preregistration_json", "preregistration_sha256"),
        ("receipt_json", "receipt_sha256"),
        ("grant_json", "grant_sha256"),
    ] {
        let computed = sha256(original(field));
        assert_eq!(artifact["pins"][pin].as_str(), Some(computed.as_str()));
        record[pin] = json!(computed);
    }
    let checked_input = super::super::projection::canonical_digest(&json!({
        "evidence_sha256": receipt["receipt"],
        "input": plan.input(),
    }))
    .unwrap();
    assert_eq!(artifact["pins"]["checked_input_sha256"].as_str(), Some(checked_input.as_str()));
    assert_eq!(positions["input_sha256"], record["input_sha256"]);
    assert_eq!(positions["checked_input_sha256"].as_str(), Some(checked_input.as_str()));
    assert_eq!(preregistration["positions_sha256"], record["positions_sha256"]);
    assert_eq!(preregistration["checked_input_sha256"].as_str(), Some(checked_input.as_str()));
    record["checked_input_sha256"] = json!(checked_input);
    record
}
