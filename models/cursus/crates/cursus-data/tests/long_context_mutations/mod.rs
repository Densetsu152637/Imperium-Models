use std::collections::{BTreeMap, BTreeSet};

use super::long_context_fixture::{
    self as fixture, ALPHA, BETA, Fixture, checker_directory, denied, family, file, grants_for,
    python, sample,
};
use cursus_data::long_context::{self as lc, Checker, Partition, Shard, Storage};

const TRIGGERS: &str =
    include_str!("../../../../configs/princeps-long-context/recheck-triggers.json");
type Mutation = fn(&mut Fixture);

#[test]
fn long_context_change_requires_recheck() {
    let mutations: [(&str, Mutation); 9] = [
        ("source_revision", source_revision),
        ("file_list", file_list),
        ("transform", transform),
        ("packing_order", packing_order),
        ("concatenation_order", concatenation_order),
        ("tokenizer", tokenizer),
        ("partition", partition),
        ("sampling_weight", sampling_weight),
        ("corpus_merge", corpus_merge),
    ];
    let required: Vec<&str> = serde_json::from_str(TRIGGERS).unwrap();
    let cases: BTreeSet<_> = mutations
        .iter()
        .map(|(id, _)| *id)
        .chain(["exclusion_digest", "checker_revision", "permission", "resume"])
        .collect();
    assert_eq!(required.len(), cases.len(), "duplicate or missing committed trigger");
    assert_eq!(required.into_iter().collect::<BTreeSet<_>>(), cases);
    for (trigger, change) in mutations {
        plan_change_requires_recheck(trigger, change);
    }
    exclusions_and_permission_require_recheck();
    checker_change_requires_recheck();
    resume_requires_recheck();
    super::long_context_review::final_expiry();
}

fn plan_change_requires_recheck(trigger: &str, change: Mutation) {
    let mut first = Fixture::new();
    let mut changed = Fixture::new();
    change(&mut changed);

    // Grant both exact variants in advance. A failed resume then depends on the mutated plan
    // or material, rather than the grant document automatically receiving a different digest.
    let union: BTreeMap<_, _> = grants_for(&first.plan)
        .into_iter()
        .chain(grants_for(&changed.plan))
        .map(|grant| ((grant.fingerprint.clone(), grant.permission_use, grant.stage), grant))
        .collect();
    first.grant_record.entries = union.into_values().collect();
    first.repin();
    changed.grant_record = first.grant_record.clone();
    changed.repin();

    let earlier = first.build().unwrap().into_checkpoint();
    let fresh = changed.build().unwrap().into_checkpoint();
    assert_ne!(earlier.manifest, fresh.manifest, "{trigger}");
    denied(
        lc::resume(&changed.plan, &changed.trusted(), &changed.reader, &changed.checker, &earlier),
        "stale checkpoint",
    );
}

fn source_revision(fixture: &mut Fixture) {
    fixture.plan.materials.get_mut("alpha").unwrap().revision = "2".repeat(40);
}

fn file_list(fixture: &mut Fixture) {
    let renamed = "alpha-relocated.txt".to_owned();
    let bytes = fixture.reader.files.remove("alpha.txt").unwrap();
    fixture.reader.files.insert(renamed.clone(), bytes);
    fixture.plan.materials.get_mut("alpha").unwrap().storage =
        Storage::File { path: renamed, inputs: Vec::new() };
}

fn transform(fixture: &mut Fixture) {
    fixture
        .plan
        .materials
        .get_mut("alpha")
        .unwrap()
        .transforms
        .push("registered-validator-pass".into());
}

fn packing_order(fixture: &mut Fixture) {
    fixture.plan.shards[0].records.swap(0, 1);
}

fn concatenation_order(fixture: &mut Fixture) {
    match &mut fixture.plan.materials.get_mut("assembled").unwrap().storage {
        Storage::Concatenate { parts, .. } => parts.swap(0, 1),
        Storage::File { .. } => panic!("fixture must concatenate"),
    }
    fixture.replace("assembled", &format!("{BETA}{ALPHA}"));
}

fn tokenizer(fixture: &mut Fixture) {
    let bytes = fixture.reader.files.get_mut("tokenizer.json").unwrap();
    bytes.push(b'\n');
    fixture.plan.tokenizer.bytes = bytes.len() as u64;
    fixture.plan.tokenizer.sha256 = fixture::hash(bytes);
}

fn partition(fixture: &mut Fixture) {
    let assignments = [("train", Partition::Development), ("dev", Partition::Training)];
    for (index, (family, partition)) in assignments.into_iter().enumerate() {
        fixture.plan.families.get_mut(family).unwrap().partition = partition;
        fixture.plan.shards[index].partition = partition;
    }
}

fn sampling_weight(fixture: &mut Fixture) {
    fixture.plan.shards[0].records[0].weight += 1;
}

fn corpus_merge(fixture: &mut Fixture) {
    let mut addon = fixture.plan.clone();
    addon.families = [("new".into(), family("new", Partition::Training))].into();
    let gamma = "Penguins cluster beside a frozen inlet.\nWinds erase tracks from the ice.\n";
    addon.materials = [("gamma".into(), file("gamma", "new", gamma, &mut fixture.reader))].into();
    addon.shards = vec![Shard { partition: Partition::Training, records: vec![sample("gamma")] }];
    fixture.plan = fixture.plan.clone().merge(addon).unwrap();
}

fn exclusions_and_permission_require_recheck() {
    let mut fixture = Fixture::new();
    let earlier = fixture.build().unwrap().into_checkpoint();
    fixture.exclusion["entries"].as_array_mut().unwrap().reverse();
    fixture.reseal();
    assert!(fixture.build().is_ok());
    let resumed =
        lc::resume(&fixture.plan, &fixture.trusted(), &fixture.reader, &fixture.checker, &earlier);
    assert!(resumed.is_err(), "changed exclusion was accepted");

    let mut fixture = Fixture::new();
    let earlier = fixture.build().unwrap().into_checkpoint();
    fixture.grant_record.entries[0].expires_unix += 1;
    fixture.repin();
    assert!(fixture.build().is_ok());
    let resumed =
        lc::resume(&fixture.plan, &fixture.trusted(), &fixture.reader, &fixture.checker, &earlier);
    assert!(resumed.is_err(), "changed grant was accepted");
}

fn checker_change_requires_recheck() {
    let mut fixture = Fixture::new();
    let earlier = fixture.build().unwrap().into_checkpoint();
    let modified = tempfile::tempdir().unwrap();
    for name in ["collision.py", "fingerprint.py", "provenance.py", "seal.py"] {
        let mut source = std::fs::read(checker_directory().join(name)).unwrap();
        source.extend_from_slice(b"\n# synthetic checker revision change\n");
        std::fs::write(modified.path().join(name), source).unwrap();
    }
    fixture.checker_revision = Checker::source_revision(modified.path()).unwrap();
    fixture.checker = Checker::new(python(), modified.path());
    assert!(fixture.build().is_ok());
    let resumed =
        lc::resume(&fixture.plan, &fixture.trusted(), &fixture.reader, &fixture.checker, &earlier);
    assert!(resumed.is_err(), "changed checker was accepted");
}

fn resume_requires_recheck() {
    let fixture = Fixture::new();
    let earlier = fixture.build().unwrap().into_checkpoint();
    fixture.reader.opened.borrow_mut().clear();
    let resumed =
        lc::resume(&fixture.plan, &fixture.trusted(), &fixture.reader, &fixture.checker, &earlier)
            .unwrap();
    assert_eq!(resumed.into_checkpoint(), earlier);
    assert_eq!(fixture.reader.opened.borrow().len(), 4);
    let mut damaged = earlier;
    damaged.token_shards[0].pop();
    denied(
        lc::resume(&fixture.plan, &fixture.trusted(), &fixture.reader, &fixture.checker, &damaged),
        "stale checkpoint",
    );
}
