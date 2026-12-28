//! Paired fixtures for the six source review findings.

use std::cell::Cell;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use cursus_data::long_context::{
    self as lc, Checker, Evidence, Form, Origin, Stage, Storage, Trusted,
};
use serde_json::{Value, json};

use super::long_context_fixture::{
    EXPIRY, Fixture, NOW, checker_directory, denied, file, grants_for, python, sample,
};

pub(super) fn descendant_grants() {
    for two_hops in [false, true] {
        let mut fixture = pilot();
        let target = if two_hops { "wrapped" } else { "assembled" };
        if two_hops {
            let mut item = file(
                "wrapped",
                "train",
                "Ivory cranes nest beside the western lake.\n",
                &mut fixture.reader,
            );
            item.origin = Origin::OpenModelCorpus;
            if let Storage::File { inputs, .. } = &mut item.storage {
                inputs.push("assembled".into());
            }
            fixture.plan.materials.insert("wrapped".into(), item);
            fixture.plan.shards[0].records.push(sample("wrapped"));
        }
        fixture.reapprove();
        let original = lc::fingerprint_materials(&fixture.plan).unwrap();
        fixture.build().unwrap();
        fixture.reader.opened.borrow_mut().clear();

        fixture.plan.materials.get_mut("alpha").unwrap().revision = "9".repeat(40);
        let changed = lc::fingerprint_materials(&fixture.plan).unwrap();
        let grants = grants_for(&fixture.plan);
        for id in if two_hops { &["alpha", "assembled"][..] } else { &["alpha"][..] } {
            let old = fixture
                .grant_record
                .entries
                .iter_mut()
                .find(|grant| grant.fingerprint == original[*id])
                .unwrap();
            *old = grants.iter().find(|grant| grant.fingerprint == changed[*id]).unwrap().clone();
        }
        fixture.repin();
        assert_ne!(original[target], changed[target]);
        denied(fixture.build(), &format!("{target}: absent or stale"));
        assert!(fixture.reader.opened.borrow().is_empty());
        fixture.reapprove();
        assert!(fixture.build().is_ok());
    }
}

fn pilot() -> Fixture {
    let mut fixture = Fixture::new();
    fixture.plan.training_stage = Stage::PilotPretraining;
    for id in ["alpha", "assembled"] {
        fixture.plan.materials.get_mut(id).unwrap().origin = Origin::OpenModelCorpus;
    }
    fixture
}

pub(super) fn final_expiry() {
    let fixture = Fixture::new();
    let checkpoint = fixture.build().unwrap().into_checkpoint();
    let samples = Cell::new(0);
    let clock = || {
        samples.set(samples.get() + 1);
        NOW
    };
    let trusted = Trusted { clock: &clock, ..fixture.trusted() };
    let rebuilt =
        lc::resume(&fixture.plan, &trusted, &fixture.reader, &fixture.checker, &checkpoint)
            .unwrap();
    assert_eq!(rebuilt.into_checkpoint(), checkpoint);
    let release_sample = samples.get();

    for (expire_at, reason) in [
        (release_sample - 1, "expired scoped corpus grant"),
        (release_sample, "resume: expired grant"),
    ] {
        samples.set(0);
        let clock = || {
            samples.set(samples.get() + 1);
            if samples.get() >= expire_at { EXPIRY } else { NOW }
        };
        let trusted = Trusted { clock: &clock, ..fixture.trusted() };
        denied(
            lc::resume(&fixture.plan, &trusted, &fixture.reader, &fixture.checker, &checkpoint),
            reason,
        );
    }
}

pub(super) fn scoped_checker() {
    let mut fixture = Fixture::new();
    fixture.plan.materials.get_mut("delta").unwrap().form = Form::Workflow {
        ops: [("a".into(), "catalogue".into()), ("b".into(), "report".into())].into(),
        edges: vec![["a".into(), "b".into()]],
    };
    fixture.reapprove();
    let valid = fixture.build().unwrap().into_checkpoint();
    let receipt = valid.receipt.as_ref().unwrap();
    assert_eq!(fixture.checker.clear(&valid.collision, &fixture.trusted()).unwrap(), *receipt);
    fixture.checker.verify(&valid.collision, receipt, &fixture.trusted()).unwrap();

    let reject = |input: &Evidence, trusted: &Trusted<'_>, reason: &str| {
        denied(fixture.checker.clear(input, trusted), reason);
        denied(fixture.checker.verify(input, receipt, trusted), reason);
    };
    let mut substituted = Fixture::new();
    substituted.plan = fixture.plan.clone();
    substituted.plan.materials.get_mut("alpha").unwrap().revision = "9".repeat(40);
    substituted.reapprove();
    let substituted = substituted.build().unwrap().into_checkpoint();
    reject(&substituted.collision, &fixture.trusted(), "no matching scoped corpus grant");

    let mut no_approval = Fixture::new();
    no_approval.plan = fixture.plan.clone();
    no_approval.reapprove();
    let alpha = lc::material_fingerprint(&no_approval.plan, "alpha").unwrap();
    no_approval.grant_record.entries.retain(|grant| grant.fingerprint != alpha);
    no_approval.repin();
    reject(&valid.collision, &no_approval.trusted(), "no matching scoped corpus grant");

    let mut stripped = valid.collision.clone();
    let mut workflow: Value = serde_json::from_str(stripped.record_shards[1].trim_end()).unwrap();
    workflow["ops"] = json!([["$content", "plain-text"]]);
    workflow["edges"] = json!([]);
    stripped.record_shards[1] = format!("{workflow}\n");
    reject(&stripped, &fixture.trusted(), "bound workflow or plain-text form differs");

    let mut no_ancestry = valid.collision.clone();
    no_ancestry.lineage["assembled"]["inputs"] = json!([]);
    reject(&no_ancestry, &fixture.trusted(), "bound resolved ancestry differs");

    let mut wrong_scope = valid.collision.clone();
    wrong_scope.lineage["alpha"]["permission_use"] = json!("evaluation");
    reject(&wrong_scope, &fixture.trusted(), "permission use or stage differs");

    for field in ["content", "category"] {
        let mut ambiguous = valid.collision.clone();
        ambiguous.record_shards[1].insert_str(1, &format!("{field:?}: \"duplicate fixture\","));
        reject(&ambiguous, &fixture.trusted(), "duplicate JSON field in shard record");
    }
    mixed_stages();
}

fn mixed_stages() {
    rejects_mixed_stage(pilot(), "beta", Stage::Pretraining, "training");

    let mut fixture = Fixture::new();
    fixture.plan.development_stage = Stage::PilotDevelopment;
    let extra = file(
        "epsilon",
        "dev",
        "Cedar boards rest beside the northern workshop.\n",
        &mut fixture.reader,
    );
    fixture.plan.materials.insert("epsilon".to_owned(), extra);
    let delta = fixture.plan.materials.get_mut("delta").unwrap();
    delta.origin = Origin::OpenModelCorpus;
    if let Storage::File { inputs, .. } = &mut delta.storage {
        inputs.push("epsilon".to_owned());
    }
    rejects_mixed_stage(fixture, "epsilon", Stage::DevelopmentEvaluation, "development");
}

fn rejects_mixed_stage(mut fixture: Fixture, id: &str, alternative: Stage, split: &str) {
    fixture.reapprove();
    let valid = fixture.build().unwrap().into_checkpoint();
    let receipt = valid.receipt.as_ref().unwrap();
    assert_eq!(fixture.checker.clear(&valid.collision, &fixture.trusted()).unwrap(), *receipt);
    fixture.checker.verify(&valid.collision, receipt, &fixture.trusted()).unwrap();

    let target = lc::material_fingerprint(&fixture.plan, id).unwrap();
    let grant =
        fixture.grant_record.entries.iter_mut().find(|entry| entry.fingerprint == target).unwrap();
    grant.stage = alternative;
    fixture.repin();
    let mut mixed = valid.collision.clone();
    mixed.lineage[id]["stage"] = json!(alternative);
    let reason = format!("{split} split mixes permission stages");
    denied(fixture.checker.clear(&mixed, &fixture.trusted()), &reason);
    denied(fixture.checker.verify(&mixed, receipt, &fixture.trusted()), &reason);
}

pub(super) fn isolated_checker_sources() {
    let fixture = Fixture::new();
    let baseline = fixture.build().unwrap().into_checkpoint();
    let shadow = tempfile::tempdir().unwrap();
    for name in ["collision.py", "fingerprint.py", "provenance.py", "seal.py"] {
        std::fs::copy(checker_directory().join(name), shadow.path().join(name)).unwrap();
    }
    let receipt = baseline.receipt.as_ref().unwrap();
    let input = ordinary_protocol(&fixture, &baseline);
    let ordinary = direct_checker(shadow.path(), &input);
    assert!(ordinary.status.success(), "{}", String::from_utf8_lossy(&ordinary.stderr));
    assert_eq!(serde_json::from_slice::<lc::Receipt>(&ordinary.stdout).unwrap(), *receipt);

    let package = shadow.path().join("seal");
    std::fs::create_dir(&package).unwrap();
    std::fs::write(package.join("__init__.py"), "\"\"\"Unrelated synthetic fixture.\"\"\"\n")
        .unwrap();

    let ordinary = direct_checker(shadow.path(), &input);
    assert!(!ordinary.status.success());
    assert!(String::from_utf8_lossy(&ordinary.stderr).contains("seal has unexpected origin"));

    let checker = Checker::new(python(), shadow.path());
    let rebuilt = lc::build(&fixture.plan, &fixture.trusted(), &fixture.reader, &checker).unwrap();
    assert_eq!(rebuilt.into_checkpoint(), baseline);
    let changed = shadow.path().join("seal.py");
    let mut text = std::fs::read(&changed).unwrap();
    text.extend_from_slice(b"\n# explicit source revision drift\n");
    std::fs::write(changed, text).unwrap();
    denied(
        lc::build(&fixture.plan, &fixture.trusted(), &fixture.reader, &checker),
        "checker source revision differs",
    );
}

fn ordinary_protocol(fixture: &Fixture, checkpoint: &lc::Checkpoint) -> Vec<u8> {
    let evidence = &checkpoint.collision;
    serde_json::to_vec(&json!({
        "action": "build",
        "checker_revision": fixture.checker_revision,
        "exclusion": fixture.exclusion,
        "exclusion_digest": fixture.exclusion_sha256,
        "shards": evidence.record_shards,
        "lineage": evidence.lineage,
        "splits": evidence.splits,
        "grants": std::str::from_utf8(&fixture.grant_bytes).unwrap(),
        "grant_sha256": fixture.grants_sha256,
        "tokenizer_binding": evidence.tokenizer_binding,
        "now_unix": NOW,
    }))
    .unwrap()
}

fn direct_checker(directory: &Path, input: &[u8]) -> std::process::Output {
    let mut child = Command::new(python())
        .args(["-B", "-E", "-S"])
        .arg(directory.join("collision.py"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let sent = child.stdin.take().unwrap().write_all(input);
    let output = child.wait_with_output().unwrap();
    if output.status.success() {
        sent.unwrap();
    }
    output
}
