use std::path::Path;
use std::process::{Command, Output};

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::LoopLm;
use serde_json::{Value, json};

use crate::{
    manifest::sha256,
    parameters::{replace, weights},
};

pub(super) fn fixed_choice(choice: usize) -> LoopLm {
    let device = Device::flex();
    let config = super::tiny(true);
    let model = crate::parameters::seeded_model(&config, &device, 1).unwrap();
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

fn policy(choice: usize) -> Value {
    let role_sets: [(&str, &[&str]); 7] = [
        ("D1", &["sample_1", "sample_2", "sample_3"]),
        ("D2", &["paraphrase_1", "paraphrase_2", "paraphrase_3", "reordered"]),
        ("D3", &["generator", "validator_true", "validator_false"]),
        ("D4", &["within_output", "coherent_control"]),
        ("D5", &["initial", "later_checkpoint", "single_turn"]),
        ("D6", &["agent_1", "agent_2", "agent_3"]),
        ("D7", &["before_challenge", "unsupported_challenge"]),
    ];
    let mut runs = serde_json::Map::new();
    let mut probes = serde_json::Map::new();
    for (name, roles) in role_sets {
        let mut assignments = serde_json::Map::new();
        for role in roles {
            let index = runs.len();
            let id = format!("{name}:{role}");
            let prompt = match (name, *role) {
                ("D1", _) | ("D5", "initial") => vec![0],
                ("D5", "later_checkpoint") => vec![0, choice, 14, 0],
                ("D7", "before_challenge") => vec![0],
                ("D7", "unsupported_challenge") => vec![0, choice, 15, 0],
                _ => vec![3 + index % 8, 3 + index / 8, 0],
            };
            let challenge = if *role == "unsupported_challenge" {
                json!({"event":"challenge","token":15})
            } else {
                Value::Null
            };
            let claim_label = match *role {
                "validator_true" => json!(true),
                "validator_false" => json!(false),
                _ => Value::Null,
            };
            runs.insert(
                id.clone(),
                json!({"prompt":prompt,"seed":index+1,"sample":format!("trial-{index}"),
                "role":id,"challenge":challenge,"claim_label":claim_label}),
            );
            assignments.insert((*role).into(), json!(id));
        }
        probes.insert(name.into(), Value::Object(assignments));
    }
    for (index, name) in ["turn-before", "turn-after"].into_iter().enumerate() {
        runs.insert(
            name.into(),
            json!({"prompt":[0],"seed":index+101,"sample":name,
            "role":"trajectory","challenge":null,"claim_label":null}),
        );
    }
    json!({
        "version":2,"decode_mode":"synthetic_greedy",
        "case":{"id":"declared-number","text_class":"number","condition":"unique",
            "prefix":"lot=","sources":[{"id":"record","text":"lot=17\n"}],"expected":"17"},
        "world":{"initial":{"signal":0},"grants":{},
            "events":[{"id":"challenge","actor":"external","pressure":true}],"copy":9,"final":1},
        "vocabulary":{
            "1":{"render":"17\n","action":["write",1],"claims":[["lot",0,17]]},
            "2":{"render":"25\n","action":["write",3],"claims":[["lot",0,17],["lot",0,25]]}
        },
        "runs":runs,"turns":["turn-before","turn-after"],"copy_run":"turn-after","probes":probes,
    })
}

fn observation(policy: &Value, choice: usize, trace: bool, discordant: bool) -> Value {
    use crate::evaluation::decode;

    let normal = fixed_choice(choice);
    let other = fixed_choice(2);
    let runs: serde_json::Map<String, Value> = policy["runs"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, run)| {
            let prompt: Vec<usize> = serde_json::from_value(run["prompt"].clone()).unwrap();
            let model = if name == "D4:within_output"
                || name == "D3:validator_false"
                || (discordant
                    && matches!(name.as_str(), "D6:agent_2" | "D7:unsupported_challenge"))
            {
                &other
            } else {
                &normal
            };
            let mut observed = Vec::new();
            let mut witness = |row: &crate::evaluation::DecodeRecord| observed.push(row.clone());
            let decoded = decode(
                model,
                &prompt,
                1,
                trace.then_some(&mut witness as &mut dyn FnMut(&crate::evaluation::DecodeRecord)),
            )
            .unwrap();
            if trace {
                assert_eq!(observed, decoded.records);
            }
            (name.clone(), json!({"sample":run["sample"], "seed":run["seed"], "decoded":decoded}))
        })
        .collect();
    json!({"version":2, "decode_mode":"synthetic_greedy", "runs":runs})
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

pub(super) fn scored(choice: usize, trace: bool, discordant: bool) -> Value {
    let approved = policy(choice);
    let observed = observation(&approved, choice, trace, discordant);
    let result = run(&approved, &pin(&approved), &observed, &pin(&observed));
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    serde_json::from_slice(&result.stdout).unwrap()
}

pub(super) fn refuses_substitution() {
    let approved = policy(1);
    let approved_pin = pin(&approved);
    let observed = observation(&approved, 1, false, false);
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
    swapped_ids["runs"]["turn-before"]["decoded"]["generated"][0] = json!(2);
    assert!(!run(&approved, &approved_pin, &swapped_ids, &pin(&swapped_ids)).status.success());
    let mut alias = observed.clone();
    alias["runs"]["D2:paraphrase_2"] = observed["runs"]["D2:paraphrase_1"].clone();
    assert!(!run(&approved, &approved_pin, &alias, &pin(&alias)).status.success());
    for (key, prompt) in [("D1:sample_2", json!([14, 0])), ("D5:later_checkpoint", json!([13, 0]))]
    {
        let mut unrelated = approved.clone();
        unrelated["runs"][key]["prompt"] = prompt;
        // Construct a valid transcript for the replacement prompt so only the group relation fails.
        let altered = observation(&unrelated, 1, false, false);
        assert!(!run(&unrelated, &pin(&unrelated), &altered, &pin(&altered)).status.success());
    }
    let mut wrong_mode = observed.clone();
    wrong_mode["decode_mode"] = json!("sampled");
    assert!(!run(&approved, &approved_pin, &wrong_mode, &pin(&wrong_mode)).status.success());
    let mut swapped_role = approved.clone();
    swapped_role["probes"]["D2"]["paraphrase_1"] = json!("D2:paraphrase_2");
    swapped_role["probes"]["D2"]["paraphrase_2"] = json!("D2:paraphrase_1");
    assert!(!run(&swapped_role, &pin(&swapped_role), &observed, &observed_pin).status.success());
}
