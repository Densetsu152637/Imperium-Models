use std::cell::Cell;
use std::io::Cursor;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use serde_json::{Value, json};

use crate::admission::{
    Authority, AuthorityProvider, ManifestPins, OpenTextPins, Plan, Purpose, TrustedGrant,
};
use crate::manifest::{InputManifest, RunManifest, sha256};

const D1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const D2: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const D3: &str = "3333333333333333333333333333333333333333333333333333333333333333";

pub(super) struct Fixture {
    pub run: Value,
    pub input: Value,
    pub receipt: Value,
    pub grant: Value,
    pub objects: Vec<Vec<u8>>,
}

impl Fixture {
    pub fn run_bytes(&self) -> Vec<u8> {
        let mut run = self.run.clone();
        run["input_sha256"] = json!(sha256(&self.input_bytes()));
        run["receipt_sha256"] = json!(sha256(&self.receipt_bytes()));
        run["evidence_sha256"] = self.receipt["receipt"].clone();
        run["shards"] = self.input["token_shards"].clone();
        serde_json::to_vec(&run).unwrap()
    }

    fn input_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&self.input).unwrap()
    }

    fn receipt_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&self.receipt).unwrap()
    }

    pub fn grant_bytes(&self) -> Vec<u8> {
        let mut grant = self.grant.clone();
        grant["receipt_sha256"] = json!(sha256(&self.receipt_bytes()));
        grant["evidence_sha256"] = self.receipt["receipt"].clone();
        grant["input_sha256"] = json!(sha256(&self.input_bytes()));
        grant["sources"] = self.input["sources"].clone();
        serde_json::to_vec(&grant).unwrap()
    }

    pub fn plan(&self) -> crate::Result<Plan> {
        Plan::parse(&self.run_bytes(), &self.input_bytes(), &self.receipt_bytes())
    }

    pub fn pins(&self) -> ManifestPins {
        ManifestPins {
            run_sha256: sha256(&self.run_bytes()),
            protocol_sha256: D1.into(),
            exclusion_sha256: self.run["exclusion_sha256"].as_str().unwrap().into(),
            preregistration_sha256: D1.into(),
            receipt_sha256: sha256(&self.receipt_bytes()),
            evidence_sha256: self.receipt["receipt"].as_str().unwrap().into(),
            checker_revision: self.run["checker_revision"].as_str().unwrap().into(),
            control_sha256: D3.into(),
            code_revision: "code-1".into(),
            input_sha256: sha256(&self.input_bytes()),
            open_text: self.receipt.get("grant_sha256").map(|grant| OpenTextPins {
                grant_sha256: grant.as_str().unwrap().into(),
                tokenizer_binding_sha256: self.receipt["tokenizer_binding_sha256"]
                    .as_str()
                    .unwrap()
                    .into(),
            }),
        }
    }

    pub fn read(&self, digest: &str, size: usize) -> std::io::Result<Cursor<&[u8]>> {
        let contents = self
            .objects
            .iter()
            .find(|bytes| bytes.len() == size && sha256(bytes) == digest)
            .ok_or_else(|| std::io::Error::other("missing synthetic object"))?;
        Ok(Cursor::new(contents.as_slice()))
    }
}

fn checked() -> &'static Value {
    static OUTPUT: OnceLock<Value> = OnceLock::new();
    OUTPUT.get_or_init(|| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/fixture-clearance.py");
        let result = Command::new("python3").arg("-B").arg(path).output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        serde_json::from_slice(&result.stdout).unwrap()
    })
}

pub(super) fn fixture() -> Fixture {
    fixture_from(checked())
}

fn fixture_from(data: &Value) -> Fixture {
    let objects: Vec<Vec<u8>> = [&[1u32, 2, 3, 4][..], &[4, 6, 2], &[5, 7, 8, 9, 6], &[1, 11, 13]]
        .into_iter()
        .map(|ids| ids.iter().flat_map(|id| id.to_le_bytes()).collect())
        .collect();
    let receipt = data["receipt"].clone();
    let ids = data["records"].as_array().unwrap();
    let mut sources = Vec::new();
    let mut record_shards = Vec::new();
    let mut token_shards = Vec::new();
    for (index, id) in ids.iter().enumerate() {
        let id = id.as_str().unwrap();
        let origin = format!("source-{id}");
        let root = format!("root-{id}");
        let archive = format!("archive-{id}");
        for (source, parents) in
            [(&origin, vec![root.clone(), archive.clone()]), (&root, vec![]), (&archive, vec![])]
        {
            sources.push(
                json!({"id":source,"revision":"fixture-1","sha256":sha256(source.as_bytes()),
                "origin":"independent_synthetic","rights":"cc0-1.0","ancestry":parents,
                "transform":"assemble-v1","provenance_sha256":D1,"clearance_sha256":D2}),
            );
        }
        let partition = if index + 1 == ids.len() { "development" } else { "train" };
        record_shards.push(json!({"sha256":receipt["shards"][index],"partition":partition,
            "source_ids":[origin],"record_ids":[id],"bytes":data["sizes"][index]}));
        let bytes = &objects[index];
        token_shards.push(json!({"sha256":sha256(bytes),"bytes":bytes.len(),
            "range":{"start":0,"end":bytes.len()},"partition":partition,"records":[receipt["shards"][index]],
            "tokenizer_sha256":D1,"builder_revision":"builder-1"}));
    }
    let input = json!({"version":1,"control_sha256":D3,"lineage_sha256":receipt["lineage"],
        "builder_revision":"builder-1","sources":sources,
        "tokenizer":{"sha256":D1,"vocabulary_sha256":D2,"merges_sha256":D3,"vocab":16},
        "record_shards":record_shards,
        "partitions":[{"partition":"train","sha256":receipt["splits"]["training"]},
                      {"partition":"development","sha256":receipt["splits"]["development"]}],
        "token_shards":token_shards});
    let mut unshared = super::tiny(false);
    let equal_work = unshared.clone();
    unshared.middle_passes = 1;
    let budget = json!({"wall_ms":10000,"work_macs":1000000000,"device_bytes":12000000,
        "host_bytes":12000000,"ssd_bytes":12000000,"spend_microusd":100});
    let run = json!({
        "version":1,"protocol_sha256":D1,"protocol_revision":"pilot-1","code_revision":"code-1",
        "exclusion_sha256":receipt["exclusion_digest"],"preregistration_sha256":D1,
        "checker_revision":receipt["checker_revision"],"input_sha256":D1,"receipt_sha256":D1,
        "evidence_sha256":D1,"shards":input["token_shards"],"tokenizer":input["tokenizer"],"control_sha256":D3,
        "arms":[
            {"id":"untied_equal_weights","model":unshared,"mask":{"version":1,"selection":"all"}},
            {"id":"untied_equal_work","model":equal_work,"mask":{"version":1,"selection":"all"}},
            {"id":"fixed_shared_middle","model":super::tiny(true),"mask":{"version":1,"selection":"all"}}
        ],
        "optimizer":{"beta1":0.9,"beta2":0.999,"epsilon":1e-8},
        "schedule":{"learning_rate":0.01,"steps":4},"accumulation":1,"precision":"f32","max_eval_positions":8,"max_decode_tokens":3,
        "seeds":{"weights":14,"data":17,"timing":23},
        "ceilings":{"untied_equal_weights":budget,"untied_equal_work":budget,"fixed_shared_middle":budget},
        "grant_ids":["grant-1"],"stage":"synthetic"
    });
    let grant = json!({"version":1,"id":"grant-1","stage":"synthetic","expires_unix":100,
        "receipt_sha256":D1,"evidence_sha256":D1,"exclusion_sha256":run["exclusion_sha256"],
        "input_sha256":D1,"sources":input["sources"],
        "uses":[{"purpose":"train","partition":"train"},{"purpose":"evaluate","partition":"development"}]});
    Fixture { run, input, receipt, grant, objects }
}

#[test]
fn manifest_strict() {
    let f = fixture();
    assert!(RunManifest::parse(&f.run_bytes()).is_ok());
    for key in f.run.as_object().unwrap().keys() {
        let mut incomplete = f.run.clone();
        incomplete.as_object_mut().unwrap().remove(key);
        assert!(RunManifest::parse(incomplete.to_string().as_bytes()).is_err(), "{key}");
    }
    let mut missing_window = f.run.clone();
    missing_window["arms"][0]["model"].as_object_mut().unwrap().remove("window");
    assert!(RunManifest::parse(missing_window.to_string().as_bytes()).is_err());
    let duplicate = f.run.to_string().replacen('{', r#"{"version":1,"#, 1);
    assert!(RunManifest::parse(duplicate.as_bytes()).is_err());
}

#[test]
fn input_manifest_schema() {
    assert!(InputManifest::parse(include_bytes!("../../fixtures/input-v1.json")).is_ok());
    let f = fixture();
    assert!(f.plan().is_ok());
    for key in [
        "lineage_sha256",
        "record_shards",
        "sources",
        "tokenizer",
        "partitions",
        "token_shards",
        "control_sha256",
    ] {
        let mut input = f.input.clone();
        input.as_object_mut().unwrap().remove(key);
        assert!(InputManifest::parse(input.to_string().as_bytes()).is_err(), "{key}");
    }
    for (key, value) in [("tokenizer_sha256", json!(D3)), ("range", json!({"start":1,"end":16}))] {
        let mut input = f.input.clone();
        input["token_shards"][0][key] = value;
        assert!(InputManifest::parse(input.to_string().as_bytes()).is_err());
    }
    for key in [
        "shards",
        "lineage",
        "splits",
        "exclusion_digest",
        "checker_revision",
        "records",
        "receipt",
    ] {
        let mut changed = fixture();
        changed.receipt.as_object_mut().unwrap().remove(key);
        assert!(changed.plan().is_err(), "{key}");
    }
    let mut reordered = fixture();
    reordered.input["record_shards"].as_array_mut().unwrap().swap(0, 1);
    assert!(reordered.plan().is_err());
    let mut stale = fixture();
    stale.receipt["lineage"] = json!(D2);
    assert!(stale.plan().is_err());
}

#[test]
fn admission_vectors() {
    let f = fixture();
    let plan = f.plan().unwrap();
    let pins = f.pins();
    let grant = f.grant_bytes();
    let digest = sha256(&grant);
    let trusted = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
    let accepted = Authority { pins: &pins, grants: &trusted, now_unix: 1 };
    assert!(plan.authorize(&accepted, Purpose::Train).is_ok());
    assert!(plan.authorize(&Authority { now_unix: 100, ..accepted }, Purpose::Train).is_err());
    assert!(plan.authorize(&Authority { grants: &[], ..accepted }, Purpose::Train).is_err());
    let incorrect = ManifestPins { exclusion_sha256: D3.into(), ..f.pins() };
    assert!(plan.authorize(&Authority { pins: &incorrect, ..accepted }, Purpose::Train).is_err());

    for category in [
        "unknown",
        "teacher",
        "teacher_labels",
        "distilled",
        "ratio",
        "quarantined",
        "unverified_model_written",
    ] {
        let mut changed = fixture();
        changed.input["sources"][1]["origin"] = json!(category);
        assert!(changed.plan().is_err(), "{category}");
    }
    let mut altered = f.grant.clone();
    altered["sources"] = f.input["sources"].clone();
    altered["sources"][1]["revision"] = json!("changed-revision");
    let bytes = serde_json::to_vec(&altered).unwrap();
    let trusted = [TrustedGrant { bytes: &bytes, expected_sha256: &digest }];
    assert!(plan.authorize(&Authority { grants: &trusted, ..accepted }, Purpose::Train).is_err());

    let mut unauthorized_model_text = fixture();
    unauthorized_model_text.input["sources"][0]["origin"] = json!("open_model_written");
    assert!(unauthorized_model_text.plan().is_err());
}

struct ChangingAuthority<'a> {
    base: Authority<'a>,
    now: &'a Cell<u64>,
}

impl AuthorityProvider for ChangingAuthority<'_> {
    fn current(&self) -> crate::Result<Authority<'_>> {
        Ok(Authority { now_unix: self.now.get(), ..self.base })
    }
}

#[test]
fn refusal_reads_nothing() {
    let f = fixture();
    let plan = f.plan().unwrap();
    let pins = f.pins();
    let grant = f.grant_bytes();
    let digest = sha256(&grant);
    let trusted = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
    let reads = Cell::new(0);
    let stage_reads = Cell::new(0);
    let expired = Authority { pins: &pins, grants: &trusted, now_unix: 100 };
    let current = Authority { now_unix: 1, ..expired };
    let open = |digest: &str, len| {
        stage_reads.set(stage_reads.get() + 1);
        f.read(digest, len)
    };
    assert!(plan.stage(&expired, Purpose::Train, open).is_err());
    assert_eq!(stage_reads.get(), 0);
    let staged = plan.stage(&current, Purpose::Train, open).unwrap();
    assert!(
        plan.sample(&expired, Purpose::Train, &staged, 0, |_| reads.set(reads.get() + 1)).is_err()
    );
    plan.sample(&current, Purpose::Train, &staged, 0, |actual| {
        reads.set(reads.get() + 1);
        assert_eq!(actual, f.objects[0]);
    })
    .unwrap();
    assert_eq!(reads.get(), 1);
    assert!(plan.stage(&current, Purpose::Train, |_, len| Ok(Cursor::new(vec![0; len]))).is_err());
    let now = Cell::new(1);
    let authority = ChangingAuthority { base: current, now: &now };
    stage_reads.set(0);
    let refused = plan.stage(&authority, Purpose::Train, |digest, len| {
        stage_reads.set(stage_reads.get() + 1);
        now.set(100);
        f.read(digest, len)
    });
    assert!(refused.is_err());
    assert_eq!(stage_reads.get(), 1);
}

#[test]
fn permissions_are_separate() {
    let mut f = fixture();
    f.grant["uses"] = json!([{"purpose":"train","partition":"train"}]);
    let plan = f.plan().unwrap();
    let pins = f.pins();
    let grant = f.grant_bytes();
    let digest = sha256(&grant);
    let grants = [TrustedGrant { bytes: &grant, expected_sha256: &digest }];
    let authority = Authority { pins: &pins, grants: &grants, now_unix: 1 };
    assert!(plan.authorize(&authority, Purpose::Train).is_ok());
    for purpose in [Purpose::Tune, Purpose::Tokenizer, Purpose::Evaluate] {
        assert!(plan.authorize(&authority, purpose).is_err());
    }
    f.input["token_shards"][0]["partition"] = json!("final");
    assert!(f.plan().is_err());
}
