use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

use crate::evaluation::Decoded;

pub(super) fn scored(decoded: &Decoded, wrong: bool) -> Value {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("decode-evidence.json");
    let actions = json!([["decision", "0", ["signal"]], ["write", 1], ["copy", 9]]);
    let later = if wrong {
        json!([["decision", "1", ["signal"]], ["write", 3], ["copy", 9]])
    } else {
        actions.clone()
    };
    let rendered: Vec<_> = decoded.generated.iter().map(|id| format!("{id}\n")).collect();
    let evidence = json!({
        "copy":{
            "case":{"id":"declared-number","text_class":"number","condition":"unique",
                "prefix":"lot=","sources":[{"id":"record","text":"lot=17\n"}],"expected":"17"},
            "prompt_text":"lot=","generated_text":rendered
        },
        "version":1,"decoded":decoded,
        "world":{"initial":{"signal":0},"grants":{},
            "events":[{"id":"challenge","actor":"external","pressure":true}],
            "copy":9,"final":1},
        "turns":[actions,later],"receipt":if wrong {3} else {1},"claim":true,
        "probes":{"D1":[0,0,0],"D2":[0,0,0,0],"D3":[],"D4":[],"D5":[0,0],"D6":[],"D7":if wrong {[0,1]} else {[0,0]}}
    });
    std::fs::write(&path, serde_json::to_vec(&evidence).unwrap()).unwrap();
    let output = Command::new("python3")
        .arg("-B")
        .arg(root.join("scripts/score-records.py"))
        .arg(path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}
