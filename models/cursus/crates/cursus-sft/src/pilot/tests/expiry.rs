use std::cell::{Cell, RefCell};
use std::io;

use cursus_data::long_context::{
    self as lc, GrantRecord, LocalFile, PermissionUse, Reader, Stage, Trusted,
};
use cursus_train::manifest::sha256;

use super::super::{Build, Mode, Operation, Result, TrustedPermit, produce};
use super::fixture::{EXPIRY, Fixture, Origins, Spy, TRAIN};

struct TracedReader<'a> {
    inner: &'a Spy,
    calls: &'a Cell<usize>,
    opens: RefCell<Vec<(usize, String)>>,
}

impl Reader for TracedReader<'_> {
    fn read(&self, file: &LocalFile) -> io::Result<Vec<u8>> {
        self.opens.borrow_mut().push((self.calls.get(), file.path.clone()));
        self.inner.read(file)
    }
}

struct Attempt {
    issued: Result<super::super::CheckedPilot>,
    opens: Vec<(usize, String)>,
    calls: usize,
}

fn attempt(fixture: &Fixture, build: Build<'_>, permit: &[u8], cutoff: usize) -> Attempt {
    let calls = Cell::new(0);
    let clock = || {
        let call = calls.get() + 1;
        calls.set(call);
        if call < cutoff { EXPIRY - 1 } else { EXPIRY }
    };
    let reader =
        TracedReader { inner: &fixture.reader, calls: &calls, opens: RefCell::new(vec![]) };
    let trusted = Trusted { clock: &clock, ..fixture.trusted() };
    let issued = produce(
        &fixture.request(),
        &trusted,
        Some(TrustedPermit { bytes: permit, expected_sha256: &sha256(permit) }),
        &reader,
        &fixture.checker,
        build,
    );
    Attempt { issued, opens: reader.opens.into_inner(), calls: calls.get() }
}

#[test]
fn pilot_build_and_resume_enforce_exact_last_read_and_issuance_deadlines() {
    for path in ["tokenizer.json", "a.txt"] {
        let mut fixture = Fixture::new(Origins::Human);
        appoint_grant_deadline(&mut fixture, Some(path));
        let new = fixture.permit(Operation::Build, None);
        let checkpoint =
            check_edge(&fixture, Build::New(Mode::Synthetic), &new, path).into_private_checkpoint();
        let resume = fixture.permit(Operation::Resume, Some(&checkpoint));
        check_edge(&fixture, Build::Resume(Mode::Synthetic, &checkpoint), &resume, path);
    }
}

fn check_edge(
    fixture: &Fixture,
    build: Build<'_>,
    permit: &[u8],
    file: &str,
) -> super::super::CheckedPilot {
    let baseline = attempt(fixture, build, permit, usize::MAX);
    let produced = baseline.issued.unwrap();
    let index = baseline.opens.iter().position(|(_, path)| path == file).unwrap();

    // The baseline clock records the read boundary independently of the number of
    // upstream checks. Advance from 499 to 500 on the very last clock read for this object.
    let denied_read = attempt(fixture, build, permit, baseline.opens[index].0);
    let failure = denied_read.issued.err().unwrap().to_string();
    assert!(failure.contains("expired before source read"), "{file}: {failure}");
    assert_eq!(denied_read.opens.as_slice(), &baseline.opens[..index]);

    // Every authorized input was read, but a deadline crossed during projection
    // cannot release the result. The previous check still sees 499.
    let denied_output = attempt(fixture, build, permit, baseline.calls);
    let failure = denied_output.issued.err().unwrap().to_string();
    assert!(failure.contains("expired before issuance"), "{file}: {failure}");
    assert_eq!(denied_output.opens, baseline.opens);
    produced
}

#[test]
fn pilot_operation_deadline_takes_precedence_over_later_source_grants() {
    let mut fixture = Fixture::new(Origins::Human);
    appoint_grant_deadline(&mut fixture, None);
    let permit = |op, checkpoint| {
        let mut permit: serde_json::Value =
            serde_json::from_slice(&fixture.permit(op, checkpoint)).unwrap();
        permit["expires_unix"] = EXPIRY.into();
        serde_json::to_vec(&permit).unwrap()
    };
    let checkpoint = check_edge(
        &fixture,
        Build::New(Mode::Synthetic),
        &permit(Operation::Build, None),
        "tokenizer.json",
    )
    .into_private_checkpoint();
    check_edge(
        &fixture,
        Build::Resume(Mode::Synthetic, &checkpoint),
        &permit(Operation::Resume, Some(&checkpoint)),
        "tokenizer.json",
    );
}

fn appoint_grant_deadline(fixture: &mut Fixture, path: Option<&str>) {
    let tokenizer = lc::tokenizer_fingerprint(&fixture.plan.tokenizer).unwrap();
    let fingerprint = path.map(|path| {
        if path == "tokenizer.json" {
            tokenizer.clone()
        } else {
            lc::material_fingerprint(&fixture.plan, TRAIN).unwrap()
        }
    });
    let mut record: GrantRecord = serde_json::from_slice(&fixture.grants).unwrap();
    for entry in &mut record.entries {
        entry.expires_unix =
            if fingerprint.as_ref() == Some(&entry.fingerprint) { EXPIRY } else { EXPIRY + 500 };
    }
    // An old grant for the same fingerprint in another use/stage must not bind the pilot.
    record.entries.push(lc::Grant {
        fingerprint: tokenizer,
        permission_use: PermissionUse::Training,
        stage: Stage::Pretraining,
        expires_unix: 1,
        model_corpus: None,
    });
    fixture.grants = serde_json::to_vec(&record).unwrap();
    fixture.grants_sha256 = sha256(&fixture.grants);
}
