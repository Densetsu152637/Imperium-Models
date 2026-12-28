use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::*;

pub(super) fn resume_on_disk(device: &Device, trial: &DraftTrial) -> DraftTrial {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("head.sidecar");
    let original = trial.save_sidecar(&path, BASELINE).unwrap();
    assert!(trial.save_sidecar(&path, BASELINE).is_err());
    let blob = std::fs::read(&path).unwrap();
    assert_eq!(original.sha256, crate::manifest::sha256(&blob));
    let wrong_baseline = "f".repeat(64);
    assert!(DraftTrial::resume(&blob, &original.sha256, &wrong_baseline, CONFIG, device).is_err());
    let other_config = TrainConfig { horizon: 1, ..CONFIG };
    assert!(DraftTrial::resume(&blob, &original.sha256, BASELINE, other_config, device).is_err());
    let restored = DraftTrial::resume(&blob, &original.sha256, BASELINE, CONFIG, device).unwrap();
    same_draft(trial, &restored);
    payload_controls(device, trial, &blob, &original.sha256);
    restored
}

pub(super) fn reload_published(device: &Device, trial: &DraftTrial) -> (DraftTrial, String) {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("published-head");
    let saved = trial.save_sidecar(&file, BASELINE).unwrap();
    let bytes = std::fs::read(file).unwrap();
    let restored = DraftTrial::resume(&bytes, &saved.sha256, BASELINE, CONFIG, device).unwrap();
    (restored, saved.sha256)
}

fn payload_controls(device: &Device, trial: &DraftTrial, blob: &[u8], original: &str) {
    // A harmless header change produces a new file, even though its named state is identical.
    let reordered = with_weights(blob, reverse_metadata);
    assert_ne!(blob, reordered);
    assert!(DraftTrial::resume(&reordered, original, BASELINE, CONFIG, device).is_err());
    let restored = reload(device, &reordered).unwrap();
    same_draft(trial, &restored);
    for metadata in [json!(true), json!({"version": 1}), Value::Null] {
        let malformed = with_weights(blob, |header, data| {
            let mut header: Value = serde_json::from_str(&header).unwrap();
            header["__metadata__"] = metadata;
            (serde_json::to_string(&header).unwrap(), data)
        });
        assert!(matches!(
            reload(device, &malformed),
            Err(Error::Invalid("invalid draft weight directory"))
        ));
    }
    let reordered_objects = with_weights(blob, reverse_weight_fields);
    same_draft(trial, &reload(device, &reordered_objects).unwrap());
    reject_unnamed_or_duplicate_weights(device, blob);
    let too_few_labels = with_sidecar_header(blob, |header| {
        header["labels"] = header["updates"].clone();
    });
    assert!(matches!(
        reload(device, &too_few_labels),
        Err(Error::Invalid("incompatible draft sidecar"))
    ));
    let horizon_one = TrainConfig { horizon: 1, ..CONFIG };
    let impossible_horizon = with_sidecar_header(blob, |header| {
        header["config"] = json!(horizon_one);
    });
    assert!(matches!(
        DraftTrial::resume(
            &impossible_horizon,
            &crate::manifest::sha256(&impossible_horizon),
            BASELINE,
            horizon_one,
            device
        ),
        Err(Error::Invalid("incompatible draft sidecar"))
    ));

    // A validly enveloped change to a finite weight or velocity cannot pass as the original.
    let changed_weight = with_weights(blob, |header, mut data| {
        data[0] ^= 1;
        (header, data)
    });
    let mut changed_velocity = blob[..blob.len() - 32].to_vec();
    *changed_velocity.last_mut().unwrap() ^= 1;
    let changed_velocity = seal(changed_velocity);
    assert!(DraftTrial::resume(&changed_weight, original, BASELINE, CONFIG, device).is_err());
    assert!(DraftTrial::resume(&changed_velocity, original, BASELINE, CONFIG, device).is_err());
    let weight = reload(device, &changed_weight).unwrap();
    let velocity = reload(device, &changed_velocity).unwrap();
    assert!(["input.weight", "output.weight", "recurrent.weight", "token.weight"].iter().any(
        |name| {
            bits(head_parameter(trial.head(), name)) != bits(head_parameter(weight.head(), name))
        }
    ));
    assert!(trial.velocity.iter().any(|(name, before)| {
        bits(values(before.clone())) != bits(values(velocity.velocity[name].clone()))
    }));

    // Integrity and identity both validate for these self-consistent, invalid tensors.
    let nonfinite = with_weights(blob, |header, mut data| {
        data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        (header, data)
    });
    let result = reload(device, &nonfinite);
    assert!(matches!(result, Err(Error::Invalid("nonfinite draft weight"))));
    let alternate_precision = with_weights(blob, half_precision);
    assert!(matches!(
        reload(device, &alternate_precision),
        Err(Error::Invalid("draft weights require f32 precision"))
    ));

    let mut nonfinite_velocity = blob[..blob.len() - 32].to_vec();
    let position = nonfinite_velocity.len() - 4;
    nonfinite_velocity[position..].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(matches!(
        reload(device, &seal(nonfinite_velocity)),
        Err(Error::Invalid("nonfinite draft momentum"))
    ));
}

fn reject_unnamed_or_duplicate_weights(device: &Device, blob: &[u8]) {
    for edit in [
        (|header: &mut Value| {
            *header = json!([
                header["__metadata__"],
                header["input.weight"],
                header["output.weight"],
                header["recurrent.weight"],
                header["token.weight"]
            ]);
        }) as fn(&mut Value),
        |header| {
            let layout = &mut header["output.weight"];
            *layout = json!([layout["dtype"], layout["shape"], layout["data_offsets"]]);
        },
    ] {
        let malformed = with_weights(blob, |header, data| {
            let mut header: Value = serde_json::from_str(&header).unwrap();
            edit(&mut header);
            (serde_json::to_string(&header).unwrap(), data)
        });
        assert_bad_directory(device, &malformed);
    }

    let duplicate_name = with_weights(blob, |header, data| {
        let parsed: Value = serde_json::from_str(&header).unwrap();
        let object_tail = header.trim_start().strip_prefix('{').unwrap();
        (format!("{{\"input.weight\":{},{object_tail}", parsed["input.weight"]), data)
    });
    assert_bad_directory(device, &duplicate_name);

    let duplicate_field = with_weights(blob, |header, data| {
        let parsed: Value = serde_json::from_str(&header).unwrap();
        let old_layout = parsed["output.weight"].to_string();
        let compact = parsed.to_string();
        let repeated = format!("{{\"dtype\":\"F32\",{}", old_layout.strip_prefix('{').unwrap());
        (
            compact.replacen(
                &format!("\"output.weight\":{old_layout}"),
                &format!("\"output.weight\":{repeated}"),
                1,
            ),
            data,
        )
    });
    assert_bad_directory(device, &duplicate_field);
}

fn assert_bad_directory(device: &Device, blob: &[u8]) {
    assert!(matches!(reload(device, blob), Err(Error::Invalid("invalid draft weight directory"))));
}

fn with_sidecar_header(blob: &[u8], edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    let newline = blob.iter().position(|&byte| byte == b'\n').unwrap();
    let mut header: Value = serde_json::from_slice(&blob[..newline]).unwrap();
    edit(&mut header);
    let mut bytes = serde_json::to_vec(&header).unwrap();
    bytes.extend_from_slice(&blob[newline..blob.len() - 32]);
    seal(bytes)
}

fn reload(device: &Device, bytes: &[u8]) -> Result<DraftTrial> {
    let digest = crate::manifest::sha256(bytes);
    DraftTrial::resume(bytes, &digest, BASELINE, CONFIG, device)
}

fn reverse_metadata(header: String, data: Vec<u8>) -> (String, Vec<u8>) {
    let tag = "\"__metadata__\":{";
    let first = header.find(tag).unwrap() + tag.len();
    let end = first + header[first..].find('}').unwrap();
    let whole: Value = serde_json::from_str(&header).unwrap();
    let metadata = whole["__metadata__"].as_object().unwrap();
    let mut items: Vec<_> =
        metadata.iter().map(|(key, val)| (json!(key).to_string(), val)).collect();
    items.sort_by_key(|(key, _)| header[first..end].find(key).unwrap());
    items.reverse();
    let body = items.iter().map(|(key, val)| format!("{key}:{val}")).collect::<Vec<_>>().join(",");
    (format!("{}{body}{}", &header[..first], &header[end..]), data)
}

fn reverse_weight_fields(header: String, data: Vec<u8>) -> (String, Vec<u8>) {
    let parsed: Value = serde_json::from_str(&header).unwrap();
    let fields = ["data_offsets", "shape", "dtype"];
    let entries =
        ["token.weight", "recurrent.weight", "output.weight", "input.weight"].map(|name| {
            let layout = fields.map(|field| format!("\"{field}\":{}", parsed[name][field]));
            format!("\"{name}\":{{{}}}", layout.join(","))
        });
    (format!("{{{},\"__metadata__\":{}}}", entries.join(","), parsed["__metadata__"]), data)
}

fn half_precision(header: String, data: Vec<u8>) -> (String, Vec<u8>) {
    let mut metadata: Value = serde_json::from_str(&header).unwrap();
    for (name, entry) in metadata.as_object_mut().unwrap() {
        if name == "__metadata__" {
            continue;
        }
        let start = entry["data_offsets"][0].as_u64().unwrap() / 2;
        let end = entry["data_offsets"][1].as_u64().unwrap() / 2;
        entry["data_offsets"] = json!([start, end]);
        entry["dtype"] = json!("F16");
    }
    (serde_json::to_string(&metadata).unwrap(), vec![0; data.len() / 2])
}

fn with_weights(blob: &[u8], update: impl FnOnce(String, Vec<u8>) -> (String, Vec<u8>)) -> Vec<u8> {
    let split = blob.iter().position(|&byte| byte == b'\n').unwrap();
    let mut sidecar: Value = serde_json::from_slice(&blob[..split]).unwrap();
    let width = sidecar["weights_bytes"].as_u64().unwrap() as usize;
    let (weights, velocity) = blob[split + 1..blob.len() - 32].split_at(width);
    let header_size = u64::from_le_bytes(weights[..8].try_into().unwrap()) as usize;
    let (header, data) = weights[8..].split_at(header_size);
    let (mut header, data) = update(std::str::from_utf8(header).unwrap().into(), data.to_vec());
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    sidecar["weights_bytes"] = json!(8 + header.len() + data.len());
    let mut mutated = serde_json::to_vec(&sidecar).unwrap();
    mutated.push(b'\n');
    mutated.extend((header.len() as u64).to_le_bytes());
    mutated.extend(header.bytes());
    mutated.extend(data);
    mutated.extend(velocity);
    seal(mutated)
}

fn seal(mut blob: Vec<u8>) -> Vec<u8> {
    let digest = Sha256::digest(&blob);
    blob.extend(digest);
    blob
}
