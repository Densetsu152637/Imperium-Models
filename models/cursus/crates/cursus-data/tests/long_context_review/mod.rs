//! Paired fixtures for the six source review findings.

use std::cell::Cell;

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
}

pub(super) fn isolated_checker_sources() {
    let fixture = Fixture::new();
    let baseline = fixture.build().unwrap().into_checkpoint();
    let shadow = tempfile::tempdir().unwrap();
    for name in ["collision.py", "fingerprint.py", "provenance.py", "seal.py"] {
        std::fs::copy(checker_directory().join(name), shadow.path().join(name)).unwrap();
    }
    let package = shadow.path().join("seal");
    std::fs::create_dir(&package).unwrap();
    std::fs::write(package.join("__init__.py"), "\"\"\"Unrelated synthetic fixture.\"\"\"\n")
        .unwrap();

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
