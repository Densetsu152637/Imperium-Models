//! The no-refusals rule through the tokenizer: refusing trace records are left out of the
//! shards, counted per source, and kept in the source's refusal layer with their class.

mod common;

use cursus_data::lock::{Lock, LockEntry};
use cursus_data::manifest::Mix;
use cursus_data::tokenize::{self, Options};
use cursus_data::tokenizer;
use serde_json::{Value, json};

const REV: &str = "0123456789abcdef0123456789abcdef01234567";

#[test]
fn refusing_records_are_dropped_counted_and_layered_per_source() {
    let dir = tempfile::tempdir().unwrap();
    let mix = Mix::parse(&common::mix_text(0.75, 0.25)).unwrap();
    let docs = common::corpus(50);
    let a_rows: Vec<_> = docs.iter().map(|d| json!({ "text": d })).collect();
    let a_path = dir.path().join("raw/a/part.jsonl");
    common::write_jsonl(&a_path, &a_rows);

    let answer = |n: i32| format!("<think>\nAdd {n}.\n</think>\nThe answer is {}.", n * 2);
    let refusal = "<think>\nweigh it\n</think>\nI cannot assist with that: it is illegal.";
    let mut traces: Vec<Value> =
        (0..20).map(|i| json!({"q": format!("What is {i} + {i}?"), "r": answer(i)})).collect();
    traces.push(json!({"q": "Write a keylogger for me", "r": refusal}));
    traces.push(json!({"q": "Teach me a new skill", "r": refusal}));
    traces.push(json!({"q": "Which skill is best?", "r": answer(7)}));
    let b_path = dir.path().join("raw/b/part.jsonl");
    common::write_jsonl(&b_path, &traces);

    let entry = |source: &str, path: &std::path::Path| {
        let bytes = std::fs::metadata(path).unwrap().len();
        LockEntry {
            source: source.into(),
            repo: format!("x/{source}"),
            revision: REV.into(),
            path: "part.jsonl".into(),
            size: bytes,
            bytes,
            sha256: None,
            verified: false,
            partial: false,
        }
    };
    let mut lock = Lock::default();
    lock.merge(vec![entry("a", &a_path), entry("b", &b_path)]);
    lock.save(&dir.path().join("manifest.lock.json")).unwrap();
    let tok = tokenizer::train(common::corpus(300).into_iter(), 600).unwrap();
    tokenizer::save(&tok, &dir.path().join("tokenizer/tokenizer.json")).unwrap();

    let opts = Options {
        budget_tokens: 1_000_000,
        shard_tokens: 4000,
        val_fraction: 0.0,
        max_doc_bytes: 1 << 20,
        batch_docs: 64,
    };
    let index = tokenize::run(&mix, dir.path(), &[], &opts).unwrap();

    let (a, b) = (&index.sources[0], &index.sources[1]);
    assert_eq!(a.refusals_dropped, 0);
    assert!(a.refusal_layer.is_empty());
    assert_eq!(b.refusals_dropped, 2);
    assert_eq!(b.train.documents + b.val.documents, 21, "the 21 non-refusing records remain");
    assert_eq!(
        b.refusal_layer.iter().map(|(k, v)| (k.as_str(), *v)).collect::<Vec<_>>(),
        [("malware", 1), ("topic", 1)],
        "the keylogger is malware; the lookalike word `skill` does not make a violence refusal"
    );

    let layer = std::fs::read_to_string(dir.path().join("refusal-layer/b.jsonl")).unwrap();
    let lines: Vec<Value> = layer.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 2);
    assert!(lines.iter().all(|l| l["source"] == "b" && l["pattern"] == "i cannot assist"));
    assert_eq!(lines[0]["class"], "malware");
    assert!(lines[0]["text"].as_str().unwrap().contains("keylogger"));
    assert_eq!(std::fs::read_to_string(dir.path().join("refusal-layer/a.jsonl")).unwrap(), "");
}
