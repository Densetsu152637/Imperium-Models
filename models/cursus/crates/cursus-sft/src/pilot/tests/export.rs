use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};

use cursus_train::manifest::sha256;
use serde_json::{Value, json};

use super::super::CheckedPilot;
use super::fixture::{Fixture, MODEL, Origins, TRAIN};
use super::wire::Wire;

const SCHEMA: &str = "princeps-pilot-fixture/1";
const SCRATCH: &str = "CURSUS_PILOT_SYNTHETIC_SCRATCH";

fn bundle() -> Vec<u8> {
    let fixture = Fixture::new(Origins::ModelWritten);
    let pilot = fixture.build().unwrap();
    let positions = synthetic_positions(&pilot);
    encode_bundle(pilot, positions)
}

fn encode_bundle(pilot: CheckedPilot, positions: String) -> Vec<u8> {
    let mut wire = Wire::new(&pilot);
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

#[test]
#[ignore = "exports the independently checked single-document synthetic CPU fixture"]
fn export_cpu_fit_single_document_bundle() {
    let mut fixture = Fixture::new(Origins::Human);
    fixture.plan.shards[0].records.retain(|record| record.material == TRAIN);
    assert_eq!(fixture.plan.shards[0].records.len(), 1);
    assert_eq!(fixture.plan.shards[1].records.len(), 1);
    assert!(fixture.plan.materials.remove(MODEL).is_some());
    fixture.approve_sources();
    let pilot = fixture.build().unwrap();
    pilot.verify_positions_bytes(pilot.positions_bytes()).unwrap();
    let positions = String::from_utf8(pilot.positions_bytes().to_vec()).unwrap();
    let bytes = encode_bundle(pilot, positions);
    let name = std::env::var(SCRATCH).expect("set the explicit scratch directory name");
    let root = std::env::temp_dir().canonicalize().unwrap();
    write_bundle(&root, &name, &bytes).expect("create a fresh private CPU pilot scratch file");
    println!("cpu-fit bridge export sha256={}", sha256(&bytes));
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
