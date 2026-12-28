use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::{self, Seek, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use cursus_data::long_context::{
    self as lc, Checker, ContentPin, Family, Form, Grant, GrantRecord, LocalFile, Material,
    ModelIdentity, Origin, Partition, PermissionUse, Plan, Reader, Sample, Shard, Stage, Storage,
    Trusted,
};
use cursus_train::manifest::sha256;
use serde_json::{Value, json};

use super::super::approval::Permit;
use super::super::{
    Build, CheckedPilot, Mode, Operation, PilotLimits, PilotRequest, Result, ReviewedExclusion,
    TrustedPermit, produce, resume_checkpoint_sha256,
};

pub(super) const CONTROL: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub(super) const EXPIRY: u64 = 500;
pub(super) const MODEL: &str = "rewrite-é🦀";
pub(super) const TRAIN: &str = "source-a";
pub(super) const SHORT: &str = "source-s";
pub(super) const CONFIRMATION: &str = "Magenta airships circle a rain gauge above paper cliffs.";
pub(super) const TRANSFORMS: [&str; 2] = ["renamed-café🦀", "verbatim"];
pub(super) const TOKENIZER: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../experiments/princeps-text/fixture/tokenizer.json"
));

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Origins {
    Human,
    Mixed,
    ModelWritten,
}

pub(super) struct Fixture {
    pub plan: Plan,
    pub reader: Spy,
    pub grants: Vec<u8>,
    pub grants_sha256: String,
    pub checker: Checker,
    checker_revision: String,
    builder_revision: String,
    pub exclusion: Value,
    pub exclusion_sha256: String,
    pub reviewed_exclusion: Vec<u8>,
    pub reviewed_exclusion_sha256: String,
    pub clock: fn() -> u64,
}

#[derive(Default)]
pub(super) struct Spy {
    pub reads: Cell<usize>,
    objects: BTreeMap<String, Vec<u8>>,
}

impl Reader for Spy {
    fn read(&self, file: &LocalFile) -> io::Result<Vec<u8>> {
        self.reads.set(self.reads.get() + 1);
        self.objects.get(&file.path).cloned().ok_or_else(|| io::ErrorKind::NotFound.into())
    }
}

impl Fixture {
    pub fn new(origins: Origins) -> Self {
        let mut reader = Spy::default();
        reader.objects.insert("tokenizer.json".into(), TOKENIZER.to_vec());
        let plan = declaration(origins, &mut reader);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../experiments/princeps-evidence");
        let seal = held_out();
        let mut fixture = Self {
            plan,
            reader,
            grants: Vec::new(),
            grants_sha256: String::new(),
            checker: Checker::new(python(), dir.as_path()),
            checker_revision: Checker::source_revision(&dir).unwrap(),
            builder_revision: lc::builder_revision().unwrap(),
            exclusion: seal["exclusion"].clone(),
            exclusion_sha256: seal["digest"].as_str().unwrap().into(),
            reviewed_exclusion: seal["inventory_json"].as_str().unwrap().as_bytes().to_vec(),
            reviewed_exclusion_sha256: seal["inventory_sha256"].as_str().unwrap().into(),
            clock: || 10,
        };
        fixture.approve_sources();
        fixture
    }

    pub fn request(&self) -> PilotRequest<'_> {
        PilotRequest {
            plan: &self.plan,
            control_sha256: CONTROL,
            limits: PilotLimits { corpus_bytes: 1_024, tokens_per_shard: 256 },
            reviewed_exclusion: ReviewedExclusion {
                bytes: &self.reviewed_exclusion,
                expected_sha256: &self.reviewed_exclusion_sha256,
            },
        }
    }

    pub fn trusted(&self) -> Trusted<'_> {
        Trusted {
            grants: &self.grants,
            grants_sha256: &self.grants_sha256,
            exclusion: &self.exclusion,
            exclusion_sha256: &self.exclusion_sha256,
            checker_revision: &self.checker_revision,
            builder_revision: &self.builder_revision,
            clock: &self.clock,
        }
    }

    pub fn approve_sources(&mut self) {
        let fingerprints = lc::fingerprint_materials(&self.plan).unwrap();
        let mut entries = vec![Grant {
            fingerprint: lc::tokenizer_fingerprint(&self.plan.tokenizer).unwrap(),
            permission_use: PermissionUse::Build,
            stage: Stage::Tokenizer,
            expires_unix: EXPIRY,
            model_corpus: None,
        }];
        entries.extend(self.plan.materials.iter().map(|(id, material)| {
            let (permission_use, stage) = match self.plan.families[&material.family].partition {
                Partition::Training => (PermissionUse::Training, Stage::PilotPretraining),
                Partition::Development => (PermissionUse::Evaluation, Stage::PilotDevelopment),
                _ => panic!("fixture attempted to grant a sealed split"),
            };
            Grant {
                fingerprint: fingerprints[id].clone(),
                permission_use,
                stage,
                expires_unix: EXPIRY,
                model_corpus: (material.origin == Origin::OpenModelCorpus)
                    .then(|| ModelIdentity::from(material)),
            }
        }));
        self.grants =
            serde_json::to_vec(&GrantRecord { version: lc::GRANT_VERSION.into(), entries })
                .unwrap();
        self.grants_sha256 = sha256(&self.grants);
    }

    pub fn permit(&self, operation: Operation, prior: Option<&lc::Checkpoint>) -> Vec<u8> {
        serde_json::to_vec(&Permit {
            version: 1,
            intent_sha256: self.request().intent_sha256(&self.trusted()).unwrap(),
            operation,
            expires_unix: EXPIRY + 100,
            independently_disjoint: true,
            checkpoint_sha256: prior
                .map(|checkpoint| resume_checkpoint_sha256(checkpoint).unwrap()),
        })
        .unwrap()
    }

    pub fn build(&self) -> Result<CheckedPilot> {
        let permit = self.permit(Operation::Build, None);
        self.build_with(&permit)
    }

    pub fn build_with(&self, permit: &[u8]) -> Result<CheckedPilot> {
        produce(
            &self.request(),
            &self.trusted(),
            Some(TrustedPermit { bytes: permit, expected_sha256: &sha256(permit) }),
            &self.reader,
            &self.checker,
            Build::New(Mode::Synthetic),
        )
    }

    pub fn resume(&self, prior: &lc::Checkpoint, permit: &[u8]) -> Result<CheckedPilot> {
        produce(
            &self.request(),
            &self.trusted(),
            Some(TrustedPermit { bytes: permit, expected_sha256: &sha256(permit) }),
            &self.reader,
            &self.checker,
            Build::Resume(Mode::Synthetic, prior),
        )
    }

    pub fn replace_text(&mut self, id: &str, text: &str) {
        let material = self.plan.materials.get_mut(id).unwrap();
        material.content = content(text);
        let Storage::File { path, .. } = &material.storage else {
            panic!("expected fixture file");
        };
        self.reader.objects.insert(path.clone(), text.as_bytes().to_vec());
    }
}

fn declaration(origins: Origins, reader: &mut Spy) -> Plan {
    let materials = [
        (
            TRAIN.into(),
            file(
                "a.txt",
                "train",
                "Amber gears rotate beneath the brass telescope.",
                Origin::IndependentHuman,
                &[],
                reader,
            ),
        ),
        (
            MODEL.into(),
            file(
                "b.txt",
                "train",
                "Linen kites flutter over an orchard of red mulberries.",
                if origins == Origins::ModelWritten {
                    Origin::OpenModelCorpus
                } else {
                    Origin::IndependentHuman
                },
                &[TRAIN],
                reader,
            ),
        ),
        (
            SHORT.into(),
            file("s.txt", "train", "Lime lamps glow.", Origin::IndependentHuman, &[], reader),
        ),
        (
            "dev-c".into(),
            file(
                "c.txt",
                "dev",
                "Bitter fennel seeds crackle in a porcelain skillet.",
                Origin::IndependentHuman,
                &[],
                reader,
            ),
        ),
        (
            "dev-d".into(),
            file(
                "d.txt",
                "dev",
                "Silver hail dims a quiet lagoon near the cape.",
                if origins == Origins::Human {
                    Origin::IndependentHuman
                } else {
                    Origin::IndependentSynthetic
                },
                &[],
                reader,
            ),
        ),
    ];
    Plan {
        tokenizer: LocalFile {
            path: "tokenizer.json".into(),
            sha256: sha256(TOKENIZER),
            bytes: TOKENIZER.len() as u64,
        },
        training_stage: Stage::PilotPretraining,
        development_stage: Stage::PilotDevelopment,
        families: [
            ("train".into(), family(Partition::Training)),
            ("dev".into(), family(Partition::Development)),
        ]
        .into(),
        materials: materials.into(),
        shards: [
            shard(Partition::Training, &[MODEL, TRAIN]),
            shard(Partition::Training, &[SHORT]),
            shard(Partition::Development, &["dev-c", "dev-d"]),
        ]
        .to_vec(),
        historical_evidence: BTreeMap::new(),
    }
}

fn shard(partition: Partition, ids: &[&str]) -> Shard {
    Shard {
        partition,
        records: ids.iter().map(|id| Sample { material: (*id).into(), weight: 1 }).collect(),
    }
}

fn family(partition: Partition) -> Family {
    Family { partition, repository: None, template: None, near_duplicate: None }
}

fn file(
    path: &str,
    family: &str,
    text: &str,
    origin: Origin,
    storage_parents: &[&str],
    reader: &mut Spy,
) -> Material {
    reader.objects.insert(path.into(), text.as_bytes().to_vec());
    Material {
        family: family.into(),
        source: format!("fictional-{path}"),
        revision: "b".repeat(40),
        licence: "CC0-1.0".into(),
        origin,
        content: content(text),
        transforms: TRANSFORMS.map(str::to_owned).to_vec(),
        form: Form::PlainText,
        storage: Storage::File {
            path: path.into(),
            inputs: storage_parents.iter().map(|id| (*id).into()).collect(),
        },
    }
}

fn content(text: &str) -> ContentPin {
    ContentPin { sha256: sha256(text.as_bytes()), bytes: text.len() as u64, rows: 1 }
}

fn held_out() -> &'static Value {
    static OUTPUT: OnceLock<Value> = OnceLock::new();
    OUTPUT.get_or_init(|| oracle(&json!({"confirmation": CONFIRMATION})))
}

fn python() -> &'static str {
    if cfg!(windows) { "python" } else { "python3" }
}

pub(super) fn oracle(request: &Value) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/pilot/tests/oracle.py");
    let mut input = tempfile::tempfile().unwrap();
    input.write_all(&serde_json::to_vec(request).unwrap()).unwrap();
    input.rewind().unwrap();
    let result = Command::new(python())
        .args(["-I", "-B"])
        .arg(path)
        .stdin(Stdio::from(input))
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    serde_json::from_slice(&result.stdout).unwrap()
}
