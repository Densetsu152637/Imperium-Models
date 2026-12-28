use serde_json::{Value, json};

use crate::{contract, manifest::RunManifest};

#[test]
fn routes_cover_register() {
    let valid: Value = serde_json::from_str(contract::PUBLIC_ROUTES).unwrap();
    assert!(contract::validate(&valid.to_string()).is_ok());
    let repeated = valid.to_string().replacen(r#""id":"R01""#, r#""id":"OTHER","id":"R01""#, 1);
    assert!(contract::validate(&repeated).is_err());
    for field in
        ["missing", "extra", "duplicate", "unrouted", "swapped", "payload_exchange", "digest"]
    {
        let mut changed = valid.clone();
        let routes = changed["routes"].as_array_mut().unwrap();
        match field {
            "missing" => {
                routes.pop();
            }
            "extra" => routes.push(json!({"id":"R38","node":"N-crate","test":"manifest_strict"})),
            "duplicate" => routes[1]["id"] = json!("R01"),
            "unrouted" => routes[0]["test"] = json!(""),
            "swapped" => routes.swap(0, 1),
            "payload_exchange" => {
                let mask_test = routes[2]["test"].clone();
                routes[2]["test"] = routes[5]["test"].clone();
                routes[5]["test"] = mask_test;
            }
            "digest" => changed["register_sha256"] = json!("8".repeat(64)),
            _ => unreachable!(),
        }
        assert!(contract::validate(&changed.to_string()).is_err(), "{field}");
    }
}

#[test]
fn routes_cover_measurements_and_decisions() {
    let valid: Value = serde_json::from_str(contract::PUBLIC_ROUTES).unwrap();
    let ids = |field: &str| {
        valid[field]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["id"].as_str().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids("measurements"),
        ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11", "M12"]
    );
    assert_eq!(ids("decisions"), ["D1a", "D12", "D13", "D14", "D15"]);
    assert_eq!(
        ids("arms"),
        [
            "fixed reuse",
            "adaptive halting",
            "delayed feedback",
            "one-correction feedback",
            "depth mixing",
            "completed order",
            "draft head",
            "native checkpoint",
            "selective updates"
        ]
    );
    for field in ["measurements", "decisions", "arms"] {
        let mut changed = valid.clone();
        changed[field].as_array_mut().unwrap().remove(1);
        assert!(contract::validate(&changed.to_string()).is_err());
        let mut changed = valid.clone();
        changed[field].as_array_mut().unwrap().swap(0, 1);
        assert!(contract::validate(&changed.to_string()).is_err());
    }
    let mut changed = valid;
    changed["arms"][0]["negative_controls"] = json!([]);
    assert!(contract::validate(&changed.to_string()).is_err());
}

#[test]
fn excluded_keys_refused() {
    let fixture = super::admission::fixture();
    assert!(RunManifest::parse(&fixture.run_bytes()).is_ok());
    for key in [
        "block_generator",
        "block_objective",
        "inference_updates",
        "external_drafter",
        "second_drafter",
        "teacher_logits",
        "model_generated_labels",
        "distillation",
        "white_matter",
        "sadl",
        "adaptive_halting",
        "depth_mixing",
        "draft_head",
    ] {
        let mut run = fixture.run.clone();
        run[key] = json!(true);
        assert!(RunManifest::parse(run.to_string().as_bytes()).is_err(), "{key}");
    }
}
