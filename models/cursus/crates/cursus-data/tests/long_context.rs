mod long_context_fixture;

use std::cell::Cell;

use cursus_data::long_context::{
    self as lc, LocalFile, LocalReader, Origin, Partition, PermissionUse, Reader, Stage, Storage,
};
use cursus_data::tokenizer::{IM_END_ID, RawText, SPECIAL_TOKENS};
use long_context_fixture::{
    ALPHA, BETA, DELTA, EXPIRY, Fixture, NOW, RENAME, Spy, denied, synthetic_tokenizer,
};
use serde_json::{Value, json};

#[test]
fn long_context_manifest_reproducible() {
    let fixture = Fixture::new();
    let first = fixture.build().unwrap();
    let second = fixture.build().unwrap();
    assert_eq!(first.manifest(), second.manifest());
    assert_eq!(first.token_shards(), second.token_shards());
    let manifest: Value = serde_json::from_slice(first.manifest()).unwrap();
    assert_eq!(manifest["families"]["train"]["source_bytes"], ALPHA.len() + BETA.len());
    assert_eq!(manifest["families"]["dev"]["source_bytes"], DELTA.len());
    let literal = RawText::new(&synthetic_tokenizer()).unwrap();
    let lengths =
        [format!("{ALPHA}{BETA}"), ALPHA.into()].map(|text| literal.encode(&text).unwrap().len());
    assert_eq!(manifest["families"]["train"]["actual_lengths_tokens"], json!(lengths));
    assert_eq!(manifest["families"]["dev"]["packed_tokens"], literal.encode(DELTA).unwrap().len());
    assert_eq!(manifest["tokenizer"]["sha256"], fixture.plan.tokenizer.sha256);
    assert_eq!(manifest["recipe"]["source"], "experiments/princeps-context/pins.json");
    assert_eq!(manifest["material"]["alpha"]["identity"]["licence"], "CC0-1.0");
    assert_eq!(manifest["shards"][0]["records"][0]["id"], "assembled");
    assert_eq!(manifest["shards"][0]["storage"], "private-u32-le");
    for (index, shard) in first.token_shards().iter().enumerate() {
        assert_eq!(manifest["shards"][index]["sha256"], long_context_fixture::hash(shard));
        assert_eq!(
            manifest["shards"][index]["record_shards_sha256"],
            manifest["receipt"]["shards"]
        );
    }
    let published = String::from_utf8(first.manifest().to_vec()).unwrap();
    assert!(!published.contains("Harbor lanterns"));
    assert!(!published.contains("Cold basalt"));

    let mut band = Fixture::new();
    let longer = DELTA.repeat(32);
    band.replace("delta", &longer);
    band.reapprove();
    let built = band.build().unwrap();
    let manifest: Value = serde_json::from_slice(built.manifest()).unwrap();
    assert_eq!(
        manifest["shards"][1]["records"][0]["tokens"],
        literal.encode(&longer).unwrap().len()
    );
    assert_eq!(manifest["shards"][1]["records"][0]["stratum"], "short_2k");
    check_literal_packing();
}

fn check_literal_packing() {
    let mut fixture = Fixture::new();
    let text = format!("{}\n東京 café 🦀\n", SPECIAL_TOKENS.join(" "));
    let joined = format!("{text}{BETA}");
    fixture.replace("alpha", &text);
    fixture.replace("assembled", &joined);
    fixture.reapprove();
    let built = fixture.build().unwrap();
    let manifest: Value = serde_json::from_slice(built.manifest()).unwrap();
    let (words, leftover) = built.token_shards()[0].as_chunks::<4>();
    assert!(leftover.is_empty());
    let ids: Vec<_> = words.iter().copied().map(u32::from_le_bytes).collect();
    let tokenizer = synthetic_tokenizer();
    assert_eq!(tokenizer.encode("<|im_end|>", false).unwrap().get_ids(), [IM_END_ID]);
    let raw = RawText::new(&tokenizer).unwrap();
    let first = raw.encode(&joined).unwrap();
    let next = raw.encode(&text).unwrap();
    let offset = first.len();
    assert_eq!(manifest["shards"][0]["records"][0]["tokens"], offset);
    assert_eq!(manifest["shards"][0]["records"][1]["first_token"], offset);
    assert_eq!(manifest["shards"][0]["records"][1]["tokens"], next.len());
    assert_eq!(ids[..offset], first);
    assert_eq!(ids[offset..], next);
    assert_eq!(raw.decode(&ids[offset..]).unwrap(), text.as_bytes());
    assert!(ids.iter().all(|id| *id as usize >= SPECIAL_TOKENS.len()));
}

#[test]
fn long_context_provenance() {
    let fixture = Fixture::new();
    let built = fixture.build().unwrap();
    let manifest: Value = serde_json::from_slice(built.manifest()).unwrap();
    assert_eq!(
        manifest["material"]["assembled"]["ancestry"],
        json!(["alpha", "assembled", "beta"])
    );
    assert_eq!(manifest["material"]["alpha"]["identity"]["source"], "synthetic-alpha");
    assert_eq!(manifest["material"]["alpha"]["identity"]["revision"], "1".repeat(40));
    assert_eq!(manifest["material"]["alpha"]["identity"]["transforms"], json!(["verbatim-utf8"]));

    for origin in [
        Origin::TeacherOutput,
        Origin::DistillationTarget,
        Origin::Unknown,
        Origin::Ratio,
        Origin::LegacyEmperor,
        Origin::TokenEra,
        Origin::ModelWritten,
    ] {
        let mut fixture = Fixture::new();
        fixture.plan.materials.get_mut("alpha").unwrap().origin = origin;
        fixture.reapprove();
        denied(fixture.build(), "ineligible");
        assert!(fixture.reader.opened.borrow().is_empty());
    }
    let mut missing = Fixture::new();
    missing.plan.materials.remove("beta");
    denied(missing.build(), "missing lineage");
    assert!(missing.reader.opened.borrow().is_empty());
    check_open_model_corpus();
    long_context_review::descendant_grants();
}

fn check_open_model_corpus() {
    let mut fixture = Fixture::new();
    fixture.plan.training_stage = Stage::PilotPretraining;
    fixture.plan.materials.get_mut("alpha").unwrap().origin = Origin::OpenModelCorpus;
    fixture.reapprove();
    denied(fixture.build(), "open model corpus ancestry");
    assert!(fixture.reader.opened.borrow().is_empty());

    fixture.plan.materials.get_mut("assembled").unwrap().origin = Origin::OpenModelCorpus;
    fixture.reapprove();
    let built = fixture.build().unwrap().into_checkpoint();
    let manifest: Value = serde_json::from_slice(&built.manifest).unwrap();
    assert_eq!(manifest["material"]["assembled"]["identity"]["origin"], "open_model_corpus");
    assert_eq!(built.collision.lineage["alpha"]["model_corpus"]["licence"], "CC0-1.0");
    let receipt = built.receipt.as_ref().unwrap();
    assert_eq!(receipt.grant_sha256, fixture.grants_sha256);
    let mut forged = built.collision.clone();
    forged.lineage["assembled"]["parents"] = json!([]);
    denied(fixture.checker.verify(&forged, receipt, &fixture.trusted()), "binding does not match");

    fixture.reader.opened.borrow_mut().clear();
    let beta = fixture.plan.materials.get_mut("beta").unwrap();
    let original = beta.storage.clone();
    if let Storage::File { inputs, .. } = &mut beta.storage {
        inputs.push("alpha".to_owned());
    }
    fixture.reapprove();
    denied(fixture.build(), "open model corpus ancestry");
    assert!(fixture.reader.opened.borrow().is_empty());
    fixture.plan.materials.get_mut("beta").unwrap().storage = original;
    fixture.reapprove();
    fixture
        .grant_record
        .entries
        .iter_mut()
        .find_map(|grant| grant.model_corpus.as_mut())
        .unwrap()
        .source = "forged-origin".into();
    fixture.repin();
    denied(fixture.build(), "open model corpus identity");
    assert!(fixture.reader.opened.borrow().is_empty());

    fixture.plan.training_stage = Stage::Pretraining;
    fixture.reapprove();
    denied(fixture.build(), "requires a permitted pilot");
    assert!(fixture.reader.opened.borrow().is_empty());
}

#[test]
fn long_context_family_separation() {
    for key in ["source", "repository", "template", "near_duplicate"] {
        let mut fixture = Fixture::new();
        let train = fixture.plan.families["train"].clone();
        let development = fixture.plan.families.get_mut("dev").unwrap();
        match key {
            "source" => {
                let source = fixture.plan.materials["alpha"].source.clone();
                fixture.plan.materials.get_mut("delta").unwrap().source = source;
            }
            "repository" => development.repository = train.repository,
            "template" => development.template = train.template,
            "near_duplicate" => development.near_duplicate = train.near_duplicate,
            _ => unreachable!(),
        }
        fixture.reapprove();
        denied(fixture.build(), "lineage overlaps another partition");
        assert!(fixture.reader.opened.borrow().is_empty(), "{key}");
    }
    let mut fixture = Fixture::new();
    fixture.replace("delta", &ALPHA.lines().rev().collect::<Vec<_>>().join("\n"));
    fixture.reapprove();
    denied(fixture.build(), "straddle the splits by content");
    let mut fixture = Fixture::new();
    if let Storage::Concatenate { parts, .. } =
        &mut fixture.plan.materials.get_mut("assembled").unwrap().storage
    {
        parts.push("delta".into());
    }
    fixture.reapprove();
    denied(fixture.build(), "family crosses partitions");
    assert!(fixture.reader.opened.borrow().is_empty());
}

#[test]
fn long_context_permissions() {
    let fixture = Fixture::new();
    assert_eq!(fixture.build().unwrap().token_shards().len(), 2);
    let mut paths = fixture.reader.opened.take();
    paths.sort_unstable();
    assert_eq!(paths, ["alpha.txt", "beta.txt", "delta.txt", "tokenizer.json"]);

    for mutation in ["absent", "training_only", "wrong_stage", "expired", "self_attested", "stale"]
    {
        let mut fixture = Fixture::new();
        let target = lc::material_fingerprint(&fixture.plan, "delta").unwrap();
        let grants = &mut fixture.grant_record.entries;
        let position = grants.iter().position(|grant| grant.fingerprint == target).unwrap();
        let expected = match mutation {
            "absent" => {
                grants.remove(position);
                "absent or stale"
            }
            "training_only" => {
                grants[position].permission_use = PermissionUse::Training;
                "absent or stale"
            }
            "wrong_stage" => {
                grants[position].stage = Stage::PilotDevelopment;
                "absent or stale"
            }
            "expired" => {
                grants[position].expires_unix = NOW;
                "expired"
            }
            "stale" => {
                fixture.plan.materials.get_mut("delta").unwrap().revision = "2".repeat(40);
                "absent or stale"
            }
            "self_attested" => {
                fixture.grant_bytes.push(b'\n');
                denied(fixture.build(), "independently pinned digest");
                assert!(fixture.reader.opened.borrow().is_empty());
                continue;
            }
            _ => unreachable!(),
        };
        fixture.repin();
        denied(fixture.build(), expected);
        assert!(fixture.reader.opened.borrow().is_empty(), "{mutation}");
    }

    let fixture = Fixture::new();
    let now = Cell::new(NOW);
    let clock = || now.get();
    let trusted = lc::Trusted { clock: &clock, ..fixture.trusted() };
    let reader = ExpiringReader { source: &fixture.reader, now: &now };
    denied(lc::build(&fixture.plan, &trusted, &reader, &fixture.checker), "expired grant");
    assert_eq!(fixture.reader.opened.take(), ["tokenizer.json"]);
}

struct ExpiringReader<'a> {
    source: &'a Spy,
    now: &'a Cell<u64>,
}

impl Reader for ExpiringReader<'_> {
    fn read(&self, file: &LocalFile) -> std::io::Result<Vec<u8>> {
        let bytes = self.source.read(file)?;
        self.now.set(EXPIRY);
        Ok(bytes)
    }
}

#[test]
fn long_context_collision_receipt() {
    let mut fixture = Fixture::new();
    let checkpoint = fixture.build().unwrap().into_checkpoint();
    let receipt = checkpoint.receipt.as_ref().unwrap();
    fixture.checker.verify(&checkpoint.collision, receipt, &fixture.trusted()).unwrap();
    let record: Value =
        serde_json::from_str(checkpoint.collision.record_shards[0].lines().next().unwrap())
            .unwrap();
    assert_eq!(
        record
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<std::collections::BTreeSet<_>>(),
        ["ancestry", "category", "content", "edges", "family", "id", "ops"].into(),
    );
    assert_eq!(checkpoint.collision.lineage["assembled"]["parents"], json!(["alpha", "beta"]));

    let mut evidence = checkpoint.collision.clone();
    evidence.record_shards[0].push('\n');
    denied(fixture.checker.verify(&evidence, receipt, &fixture.trusted()), "shards");

    let mut evidence = checkpoint.collision.clone();
    let mut renamed: Value = serde_json::from_str(evidence.record_shards[1].trim_end()).unwrap();
    renamed["content"] = json!(RENAME);
    evidence.record_shards[1] = format!("{renamed}\n");
    denied(fixture.checker.verify(&evidence, receipt, &fixture.trusted()), "bound content differs");
    let mut evidence = checkpoint.collision.clone();
    evidence.lineage["alpha"]["transforms"][0] = json!("changed");
    denied(fixture.checker.verify(&evidence, receipt, &fixture.trusted()), "lineage");
    let mut evidence = checkpoint.collision.clone();
    evidence.splits.get_mut("training").unwrap().reverse();
    denied(fixture.checker.verify(&evidence, receipt, &fixture.trusted()), "splits");

    fixture.exclusion["entries"].as_array_mut().unwrap().reverse();
    denied(
        fixture.checker.verify(&checkpoint.collision, receipt, &fixture.trusted()),
        "sealed exclusion digest",
    );
    fixture.reseal();
    denied(
        fixture.checker.verify(&checkpoint.collision, receipt, &fixture.trusted()),
        "exclusion_digest",
    );
    fixture.checker_revision = "0".repeat(64);
    denied(
        fixture.checker.verify(&checkpoint.collision, receipt, &fixture.trusted()),
        "checker source revision",
    );

    let mut fixture = Fixture::new();
    fixture.replace("delta", RENAME);
    fixture.reapprove();
    denied(fixture.build(), "overlaps a held-out source by content");
    long_context_review::scoped_checker();
    long_context_review::isolated_checker_sources();
}

#[test]
fn long_context_unavailable_evidence() {
    let mut fixture = Fixture::new();
    let built = fixture.build().unwrap().into_checkpoint();
    let manifest: Value = serde_json::from_slice(&built.manifest).unwrap();
    assert_eq!(manifest["historical_evidence"]["old-run"]["status"], "unavailable");
    assert!(!fixture.reader.opened.borrow().iter().any(|path| path.contains("old-run")));
    let mut incomplete = built;
    incomplete.receipt = None;
    denied(
        lc::resume(
            &fixture.plan,
            &fixture.trusted(),
            &fixture.reader,
            &fixture.checker,
            &incomplete,
        ),
        "missing collision receipt",
    );
    fixture.reader.opened.borrow_mut().clear();

    fixture.reader.files.get_mut("delta.txt").unwrap()[0] = b'Z';
    denied(fixture.build(), "source digest changed");
    fixture.reader.files.get_mut("delta.txt").unwrap().pop();
    denied(fixture.build(), "missing or truncated source bytes");
    fixture.reader.files.remove("delta.txt");
    denied(fixture.build(), "source unavailable");

    let mut stochastic = Fixture::new();
    let mut tokenizer: Value =
        serde_json::from_slice(&stochastic.reader.files["tokenizer.json"]).unwrap();
    tokenizer["model"]["dropout"] = json!(0.5);
    let bytes = serde_json::to_vec(&tokenizer).unwrap();
    stochastic.plan.tokenizer.bytes = bytes.len() as u64;
    stochastic.plan.tokenizer.sha256 = long_context_fixture::hash(&bytes);
    stochastic.reader.files.insert("tokenizer.json".into(), bytes);
    stochastic.reapprove();
    denied(stochastic.build(), "deterministic BPE");
    assert_eq!(stochastic.reader.opened.take(), ["tokenizer.json"]);

    let fixture_without_checker = Fixture::new();
    let empty = tempfile::tempdir().unwrap();
    let missing_checker = lc::Checker::new(long_context_fixture::python(), empty.path());
    denied(
        lc::build(
            &fixture_without_checker.plan,
            &fixture_without_checker.trusted(),
            &fixture_without_checker.reader,
            &missing_checker,
        ),
        "reading pinned checker source",
    );
    assert!(fixture_without_checker.reader.opened.borrow().is_empty());

    let mut wrong_builder = Fixture::new();
    wrong_builder.builder_revision = "0".repeat(64);
    denied(wrong_builder.build(), "builder revision differs");
    assert!(wrong_builder.reader.opened.borrow().is_empty());

    for (name, expected) in [
        ("licence", "open rights"),
        ("chain", "transformation chain"),
        ("length", "byte length"),
        ("tokenizer", "local tokenizer identity"),
        ("rows", "source rows"),
    ] {
        let mut fixture = Fixture::new();
        let item = fixture.plan.materials.get_mut("delta").unwrap();
        match name {
            "licence" => item.licence.clear(),
            "chain" => item.transforms.clear(),
            "length" => item.content.bytes = 0,
            "tokenizer" => fixture.plan.tokenizer.sha256.clear(),
            "rows" => item.content.rows += 1,
            _ => unreachable!(),
        }
        fixture.reapprove();
        denied(fixture.build(), expected);
        if name != "rows" {
            assert!(fixture.reader.opened.borrow().is_empty(), "{name}");
        }
    }
}

#[test]
fn long_context_sealed_partitions() {
    for partition in [Partition::Confirmation, Partition::Final] {
        let mut fixture = Fixture::new();
        fixture.plan.families.get_mut("dev").unwrap().partition = partition;
        fixture.plan.shards[1].partition = partition;
        fixture.reapprove();
        denied(fixture.build(), "sealed");
        assert!(fixture.reader.opened.borrow().is_empty());
    }
    for path in ["https://example.invalid/fixture.txt", "../held.txt", r"\\host\share\file"] {
        let mut fixture = Fixture::new();
        fixture.plan.materials.get_mut("delta").unwrap().storage =
            Storage::File { path: path.into(), inputs: Vec::new() };
        fixture.reapprove();
        denied(fixture.build(), "non-local");
        assert!(fixture.reader.opened.borrow().is_empty());
    }
    let fixture = Fixture::new();
    let root = tempfile::tempdir().unwrap();
    for (path, bytes) in &fixture.reader.files {
        std::fs::write(root.path().join(path), bytes).unwrap();
    }
    let reader = LocalReader::new(root.path()).unwrap();
    let built = lc::build(&fixture.plan, &fixture.trusted(), &reader, &fixture.checker).unwrap();
    assert_eq!(built.token_shards().len(), 2);
    #[cfg(unix)]
    {
        let path = root.path().join("delta.txt");
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(root.path().join("alpha.txt"), &path).unwrap();
        denied(
            lc::build(&fixture.plan, &fixture.trusted(), &reader, &fixture.checker),
            "source link",
        );
    }
}

mod long_context_mutations;
mod long_context_review;
