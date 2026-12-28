use std::cell::Cell;

use cursus_model::looped::{LoopConfig, MiddleWeights};
use cursus_train::admission::{Authority, AuthorityProvider, Purpose, TrustedGrant};
use cursus_train::manifest::sha256;
use cursus_train::{Result, admission, manifest};

#[path = "../src/tests/fixtures.rs"]
mod fixtures;

fn tiny(shared: bool) -> LoopConfig {
    LoopConfig {
        vocab: 16,
        width: 8,
        heads: 2,
        kv_heads: 1,
        head_dim: 4,
        ff: 12,
        middle_passes: 2,
        middle_weights: if shared { MiddleWeights::Shared } else { MiddleWeights::Untied },
        window: Some(3),
        rope_base: 10_000_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-5,
    }
}

struct Live<'a>(Authority<'a>);

impl AuthorityProvider for Live<'_> {
    fn current(&self) -> cursus_train::Result<Authority<'_>> {
        Ok(self.0)
    }
}

#[test]
fn production_library_refuses_an_otherwise_matching_synthetic_grant() {
    let f = fixtures::fixture();
    let plan = f.plan().unwrap();
    let pins = f.pins();
    let bytes = f.grant_bytes();
    let digest = sha256(&bytes);
    let grants = [TrustedGrant { bytes: &bytes, expected_sha256: &digest }];
    let authority = Live(Authority { pins: &pins, grants: &grants, now_unix: 1 });
    let calls = Cell::new(0);
    let refused = plan.stage(&authority, Purpose::Train, |id, len| {
        calls.set(calls.get() + 1);
        f.read(id, len)
    });
    assert!(matches!(
        refused,
        Err(cursus_train::Error::Admission("synthetic grants are restricted to test builds"))
    ));
    assert_eq!(calls.get(), 0);
}
