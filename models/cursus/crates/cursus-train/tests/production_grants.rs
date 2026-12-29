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

#[test]
fn production_receiver_does_not_trust_transport_with_no_deployment_anchor() {
    use cursus_train::device::{FitReply, FitTransport, VerifiedFit};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct Echo(AtomicUsize);
    impl FitTransport for Echo {
        fn exchange(&self, request: &[u8]) -> Result<FitReply> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(FitReply { body: request.to_vec(), signature: [0; 64] })
        }
    }
    let transport = Arc::new(Echo(AtomicUsize::new(0)));
    let refused = VerifiedFit::connect(&"a".repeat(64), transport.clone());
    if option_env!("CURSUS_FIT_VERIFIER_ED25519").is_none() {
        assert!(matches!(
            refused,
            Err(cursus_train::Error::Admission("independent fit verification key is unconfigured"))
        ));
        assert_eq!(transport.0.load(Ordering::Relaxed), 0);
    } else {
        assert!(refused.is_err());
    }
}

#[test]
fn cpu_only_production_receiver_requires_anchor_before_transport() {
    use cursus_train::device::{FitReply, FitTransport, VerifiedFit};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct CountingTransport(AtomicUsize);
    impl FitTransport for CountingTransport {
        fn exchange(&self, _: &[u8]) -> Result<FitReply> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Err(cursus_train::Error::Admission("inert test transport"))
        }
    }
    let transport = Arc::new(CountingTransport(AtomicUsize::new(0)));
    let refused = VerifiedFit::connect_cpu_only(&"a".repeat(64), transport.clone());
    if option_env!("CURSUS_FIT_VERIFIER_ED25519").is_none() {
        assert_eq!(transport.0.load(Ordering::Relaxed), 0);
        assert!(matches!(
            refused,
            Err(cursus_train::Error::Admission("independent fit verification key is unconfigured"))
        ));
    } else {
        assert!(refused.is_err());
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
    let reads = Cell::new(0);
    struct Fit<'a>(&'a Cell<u32>);
    impl cursus_train::device::FitCheck for Fit<'_> {
        fn admit(
            &self,
            _: &cursus_train::device::FitInvocation<'_>,
        ) -> Result<cursus_train::device::FitApproval> {
            self.0.set(self.0.get() + 1);
            unreachable!("fit hook called for a synthetic production grant")
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("refused");
    let refused = cursus_train::trainer::Trainer::start_cpu(
        &plan,
        &authority,
        manifest::ArmId::FixedSharedMiddle,
        &Fit(&calls),
        cursus_train::trainer::RunIo { checkpoint: &path, observe: &mut |_| panic!("started") },
        |_| panic!("ledger written for a forbidden grant"),
    )
    .and_then(|mut trainer| {
        trainer.stage(
            &authority,
            Purpose::Train,
            |id, len| {
                reads.set(reads.get() + 1);
                f.read(id, len)
            },
            &mut |_| panic!("began staging a forbidden grant"),
        )
    });
    assert!(matches!(
        refused,
        Err(cursus_train::Error::Admission("synthetic grants are restricted to test builds"))
    ));
    assert_eq!(calls.get(), 0);
    assert_eq!(reads.get(), 0);
}
