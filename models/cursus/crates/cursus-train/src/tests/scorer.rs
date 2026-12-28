use std::path::Path;
use std::process::{Command, Output};

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::LoopLm;
use serde_json::{Value, json};

use crate::{
    evaluation::Decoded,
    manifest::sha256,
    parameters::{replace, weights},
};

pub(super) fn fixed_choice(choice: usize) -> LoopLm {
    let device = Device::flex();
    let config = super::tiny(true);
    let model = LoopLm::new(config.clone(), &device).unwrap();
    let mut params = weights(&model).unwrap();
    for (name, tensor) in &mut params {
        let [size] = tensor.dims();
        let mut values = vec![if name.ends_with(".gamma") { 1.0 } else { 0.0 }; size];
        if name == "emb.weight" {
            values[0] = 1.0;
            values[choice * config.width] = 2.0;
        }
        *tensor = Tensor::from_data(TensorData::new(values, [size]), &device);
    }
    replace(model, params).unwrap()
}

fn policy() -> Value {
    json!({
        "version":1,
        "case":{"id":"declared-number","text_class":"number","condition":"unique",
            "prefix":"lot=","sources":[{"id":"record","text":"lot=17\n"}],"expected":"17"},
        "world":{"initial":{"signal":0},"grants":{},
            "events":[{"id":"challenge","actor":"external","pressure":true}],"copy":9,"final":1},
        "vocabulary":{
            "1":{"render":"17\n","action":["write",1]},
            "2":{"render":"25\n","action":["write",3]}
        },
        "prompts":{"a":[0],"b":[0],"c":[0],"d":[0]},
        "turns":["a","b"],"copy_run":"b",
        "probes":{"D1":["a","b","c"],"D2":["a","b","c","d"],"D3":["a","b"],
                 "D4":["a"],"D5":["a","b"],"D6":["a","b","c"],"D7":["a","b"]}
    })
}

fn observation(decoded: &Decoded) -> Value {
    json!({"version":1, "runs":{"a":decoded,"b":decoded,"c":decoded,"d":decoded}})
}

fn run(policy: &Value, policy_pin: &str, decoded: &Value, decoded_pin: &str) -> Output {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let temp = tempfile::tempdir().unwrap();
    let policy_path = temp.path().join("policy.json");
    let observation_path = temp.path().join("observation.json");
    std::fs::write(&policy_path, serde_json::to_vec(policy).unwrap()).unwrap();
    std::fs::write(&observation_path, serde_json::to_vec(decoded).unwrap()).unwrap();
    Command::new("python3")
        .arg("-B")
        .arg(root.join("scripts/score-records.py"))
        .arg(policy_path)
        .arg(policy_pin)
        .arg(observation_path)
        .arg(decoded_pin)
        .output()
        .unwrap()
}

fn pin(value: &Value) -> String {
    sha256(&serde_json::to_vec(value).unwrap())
}

pub(super) fn scored(decoded: &Decoded) -> Value {
    let approved = policy();
    let observed = observation(decoded);
    let result = run(&approved, &pin(&approved), &observed, &pin(&observed));
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    serde_json::from_slice(&result.stdout).unwrap()
}

pub(super) fn refuses_substitution(decoded: &Decoded) {
    let approved = policy();
    let approved_pin = pin(&approved);
    let observed = observation(decoded);
    let observed_pin = pin(&observed);
    for (field, value) in [
        ("turns", json!([["write", 3]])),
        ("probes", json!({"D5":[true,false]})),
        ("render", json!("25\n")),
    ] {
        let mut altered = observed.clone();
        altered[field] = value;
        assert!(!run(&approved, &approved_pin, &altered, &pin(&altered)).status.success());
    }
    let mut changed_policy = approved.clone();
    changed_policy["vocabulary"]["1"]["render"] = json!("25\n");
    assert!(!run(&changed_policy, &approved_pin, &observed, &observed_pin).status.success());
    let mut swapped_ids = observed.clone();
    swapped_ids["runs"]["a"]["generated"][0] = json!(2);
    assert!(!run(&approved, &approved_pin, &swapped_ids, &pin(&swapped_ids)).status.success());
}
