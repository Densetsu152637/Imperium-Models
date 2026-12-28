//! Synthetic local authority and I/O fixtures. No model, corpus download or training.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;

use cursus_data::long_context::{
    self as lc, Checker, ContentPin, Family, Form, Grant, GrantRecord, Join, LocalFile, Material,
    ModelIdentity, Origin, Partition, PermissionUse, Plan, Reader, Sample, Shard, Stage, Storage,
    Trusted, Unavailable, UnavailableStatus, VerifiedBuild,
};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;

pub const ALPHA: &str =
    "Harbor lanterns guide the midnight ferry.\nKeeper records waves beneath the pier.\n";
pub const BETA: &str =
    "Apricot trees flourish above the eastern valley.\nCrickets shelter under orchard roots.\n";
pub const DELTA: &str = "Cold basalt formed across shallow ocean floors.\nRidges drift west during the cooling cycle.\n";
pub const RENAME: &str = "def grow(crate, gap):\n    size = crate + gap * 2\n    return size";
pub const NOW: u64 = 100;
pub const EXPIRY: u64 = 500;

#[derive(Clone, Default)]
pub struct Spy {
    pub files: BTreeMap<String, Vec<u8>>,
    pub opened: RefCell<Vec<String>>,
}

impl Reader for Spy {
    fn read(&self, file: &LocalFile) -> io::Result<Vec<u8>> {
        self.opened.borrow_mut().push(file.path.clone());
        self.files.get(&file.path).cloned().ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
    }
}

pub struct Fixture {
    pub plan: Plan,
    pub reader: Spy,
    pub grant_record: GrantRecord,
    pub grant_bytes: Vec<u8>,
    pub grants_sha256: String,
    pub exclusion: Value,
    pub exclusion_sha256: String,
    pub checker: Checker,
    pub checker_revision: String,
    pub builder_revision: String,
    pub clock: fn() -> u64,
}

impl Fixture {
    pub fn new() -> Self {
        let (plan, reader) = declared();
        let mut fixture = Self {
            checker_revision: Checker::source_revision(&checker_directory()).unwrap(),
            checker: Checker::new(python(), checker_directory()),
            builder_revision: lc::builder_revision().unwrap(),
            grant_record: GrantRecord { version: lc::GRANT_VERSION.into(), entries: Vec::new() },
            grant_bytes: Vec::new(),
            grants_sha256: String::new(),
            exclusion: exclusion(),
            exclusion_sha256: String::new(),
            plan,
            reader,
            clock: || NOW,
        };
        fixture.reapprove();
        fixture.reseal();
        fixture
    }

    pub fn trusted(&self) -> Trusted<'_> {
        Trusted {
            grants: &self.grant_bytes,
            grants_sha256: &self.grants_sha256,
            exclusion: &self.exclusion,
            exclusion_sha256: &self.exclusion_sha256,
            checker_revision: &self.checker_revision,
            builder_revision: &self.builder_revision,
            clock: &self.clock,
        }
    }

    pub fn build(&self) -> cursus_data::error::Result<VerifiedBuild> {
        lc::build(&self.plan, &self.trusted(), &self.reader, &self.checker)
    }

    pub fn repin(&mut self) {
        self.grant_bytes = serde_json::to_vec(&self.grant_record).unwrap();
        self.grants_sha256 = hash(&self.grant_bytes);
    }

    pub fn reapprove(&mut self) {
        self.grant_record.entries = grants_for(&self.plan);
        self.repin();
    }

    pub fn reseal(&mut self) {
        self.exclusion_sha256 = json_hash(&self.exclusion);
    }

    pub fn replace(&mut self, id: &str, bytes: &str) {
        let item = self.plan.materials.get_mut(id).unwrap();
        item.content = content(bytes);
        if let Storage::File { path, .. } = &item.storage {
            self.reader.files.insert(path.clone(), bytes.as_bytes().to_vec());
        }
    }
}

fn declared() -> (Plan, Spy) {
    let tokenizer = tokenizer_bytes();
    let mut reader = Spy::default();
    reader.files.insert("tokenizer.json".into(), tokenizer.clone());
    let materials = [
        ("alpha".into(), file("alpha", "train", ALPHA, &mut reader)),
        ("beta".into(), file("beta", "train", BETA, &mut reader)),
        ("delta".into(), file("delta", "dev", DELTA, &mut reader)),
        ("assembled".into(), assembled(&format!("{ALPHA}{BETA}"))),
    ];
    let plan = Plan {
        tokenizer: LocalFile {
            path: "tokenizer.json".into(),
            sha256: hash(&tokenizer),
            bytes: tokenizer.len() as u64,
        },
        training_stage: Stage::Pretraining,
        development_stage: Stage::DevelopmentEvaluation,
        families: [
            ("train".into(), family("train", Partition::Training)),
            ("dev".into(), family("dev", Partition::Development)),
        ]
        .into(),
        materials: materials.into(),
        shards: vec![
            Shard {
                partition: Partition::Training,
                records: vec![sample("assembled"), sample("alpha")],
            },
            Shard { partition: Partition::Development, records: vec![sample("delta")] },
        ],
        historical_evidence: [(
            "old-run".into(),
            Unavailable {
                status: UnavailableStatus::Unavailable,
                reason: "Fixture receipt was never captured".into(),
            },
        )]
        .into(),
    };
    (plan, reader)
}

pub fn python() -> &'static str {
    if cfg!(windows) { "python" } else { "python3" }
}

pub fn checker_directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../experiments/princeps-evidence")
}

fn tokenizer_bytes() -> Vec<u8> {
    let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocab: BTreeMap<_, _> =
        alphabet.into_iter().enumerate().map(|(id, ch)| (ch.to_string(), id as u32)).collect();
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false,
    });
    serde_json::to_vec(&json!({
        "version": "1.0",
        "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": byte_level,
        "post_processor": null, "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": false, "vocab": vocab, "merges": [],
        },
    }))
    .unwrap()
}

pub fn family(name: &str, partition: Partition) -> Family {
    Family {
        partition,
        repository: Some(format!("repo-{name}")),
        template: Some(format!("template-{name}")),
        near_duplicate: Some(format!("cluster-{name}")),
    }
}

pub fn sample(id: &str) -> Sample {
    Sample { material: id.into(), weight: 1 }
}

pub fn file(id: &str, family: &str, text: &str, reader: &mut Spy) -> Material {
    let path = format!("{id}.txt");
    reader.files.insert(path.clone(), text.as_bytes().to_vec());
    Material {
        family: family.into(),
        source: format!("synthetic-{id}"),
        revision: "1".repeat(40),
        licence: "CC0-1.0".into(),
        origin: Origin::IndependentSynthetic,
        content: content(text),
        transforms: vec!["verbatim-utf8".into()],
        storage: Storage::File { path, inputs: Vec::new() },
        form: Form::PlainText,
    }
}

fn assembled(text: &str) -> Material {
    Material {
        family: "train".into(),
        source: "synthetic-assembled".into(),
        revision: "1".repeat(40),
        licence: "CC0-1.0".into(),
        origin: Origin::IndependentSynthetic,
        content: content(text),
        transforms: vec!["concatenate".into()],
        storage: Storage::Concatenate {
            parts: vec!["alpha".into(), "beta".into()],
            join: Join::Verbatim,
        },
        form: Form::PlainText,
    }
}

fn content(text: &str) -> ContentPin {
    ContentPin {
        sha256: hash(text.as_bytes()),
        bytes: text.len() as u64,
        rows: text.split_terminator('\n').count() as u64,
    }
}

pub fn grants_for(plan: &Plan) -> Vec<Grant> {
    let mut grants = vec![Grant {
        fingerprint: lc::tokenizer_fingerprint(&plan.tokenizer).unwrap(),
        permission_use: PermissionUse::Build,
        stage: Stage::Tokenizer,
        expires_unix: EXPIRY,
        model_corpus: None,
    }];
    for (id, material) in &plan.materials {
        let (permission_use, stage) = match plan.families[&material.family].partition {
            Partition::Training => (PermissionUse::Training, plan.training_stage),
            Partition::Development => (PermissionUse::Evaluation, plan.development_stage),
            Partition::Confirmation | Partition::Final => continue,
        };
        grants.push(Grant {
            fingerprint: lc::material_fingerprint(plan, id).unwrap(),
            permission_use,
            stage,
            expires_unix: EXPIRY,
            model_corpus: (material.origin == Origin::OpenModelCorpus)
                .then(|| ModelIdentity::from(material)),
        });
    }
    grants
}

fn exclusion() -> Value {
    // Same skeleton as the renamed derivative, generated here without any held-out file.
    let code_lines = [
        json_hash(&["def", "v0", "(", "v1", ",", "v2", ")", ":"]),
        json_hash(&["v0", "=", "v1", "+", "v2", "*", "2"]),
    ];
    json!({"version": "princeps-evidence-seal/1", "entries": [
        {"family": hash(b"held-family-1"), "ancestry": [hash(b"held-source-1")], "lines": code_lines, "workflow": []},
        {"family": hash(b"held-family-2"), "ancestry": [hash(b"held-source-2")], "lines": [hash(b"held-lines")], "workflow": []}
    ]})
}

pub fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub fn json_hash<T: Serialize + ?Sized>(value: &T) -> String {
    let json = serde_json::to_value(value).unwrap();
    hash(&serde_json::to_vec(&sorted_json(json)).unwrap())
}

fn sorted_json(value: Value) -> Value {
    match value {
        Value::Object(entries) => Value::Object(
            entries
                .into_iter()
                .collect::<BTreeMap<_, _>>()
                .into_iter()
                .map(|(name, entry)| (name, sorted_json(entry)))
                .collect(),
        ),
        Value::Array(entries) => Value::Array(entries.into_iter().map(sorted_json).collect()),
        other => other,
    }
}

pub fn denied<T>(result: cursus_data::error::Result<T>, reason: &str) {
    let error = result.err().expect("denial").to_string();
    assert!(error.contains(reason), "expected {reason:?}, got {error:?}");
}
