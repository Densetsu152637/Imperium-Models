use cursus_train::admission::{
    self, Authority, AuthorityProvider, ManifestPins, OpenTextPins, Purpose, TrustedGrant,
};
use cursus_train::manifest::{InputManifest, sha256};
use serde_json::{Value, json};

use super::super::CheckedPilot;

const DIGEST: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
const CODE: &str = "fictional-pilot-code";

pub(super) struct Wire {
    pub input: Value,
    pub receipt: Value,
    pub checked_pin: String,
    pub preregistration_sha256: String,
}

impl Wire {
    pub fn new(pilot: &CheckedPilot) -> Self {
        Self {
            input: serde_json::from_slice(pilot.manifest_bytes()).unwrap(),
            receipt: serde_json::from_slice(pilot.receipt_bytes()).unwrap(),
            checked_pin: pilot.checked_input_sha256().into(),
            preregistration_sha256: DIGEST.into(),
        }
    }

    pub fn plan(&self) -> cursus_train::Result<admission::Plan> {
        admission::Plan::parse(&self.run_bytes(), &self.input_bytes(), &self.receipt_bytes())
    }

    pub fn refusal(&self) -> cursus_train::Error {
        let plan = self.plan().unwrap();
        let pins = self.pins(&plan);
        let grant = self.grant_bytes(&pins);
        let grants = [TrustedGrant { bytes: &grant, expected_sha256: &sha256(&grant) }];
        let authority = Snapshot(Authority { pins: &pins, grants: &grants, now_unix: 1 });
        plan.authorize(&authority, Purpose::Train).unwrap_err()
    }

    pub fn grant_bytes(&self, pins: &ManifestPins) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "version": 1, "id": "fictional-grant", "stage": "synthetic",
            "expires_unix": 1000, "receipt_sha256": pins.receipt_sha256,
            "evidence_sha256": pins.evidence_sha256, "exclusion_sha256": pins.exclusion_sha256,
            "input_sha256": pins.input_sha256, "sources": self.input["sources"],
            "uses": [{"purpose":"train", "partition":"train"}],
        }))
        .unwrap()
    }

    pub fn input_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&self.input).unwrap()
    }

    pub fn receipt_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&self.receipt).unwrap()
    }

    pub fn pins(&self, plan: &admission::Plan) -> ManifestPins {
        let run = plan.run();
        ManifestPins {
            run_sha256: plan.digest().into(),
            protocol_sha256: run.protocol_sha256.clone(),
            exclusion_sha256: run.exclusion_sha256.clone(),
            preregistration_sha256: run.preregistration_sha256.clone(),
            receipt_sha256: run.receipt_sha256.clone(),
            evidence_sha256: run.evidence_sha256.clone(),
            checker_revision: run.checker_revision.clone(),
            code_revision: run.code_revision.clone(),
            control_sha256: run.control_sha256.clone(),
            input_sha256: run.input_sha256.clone(),
            checked_input_sha256: self.checked_pin.clone(),
            open_text: self.receipt.get("grant_sha256").map(|grant| OpenTextPins {
                grant_sha256: grant.as_str().unwrap().into(),
                tokenizer_binding_sha256: self.receipt["tokenizer_binding_sha256"]
                    .as_str()
                    .unwrap()
                    .into(),
            }),
        }
    }

    pub fn run_bytes(&self) -> Vec<u8> {
        let budget = json!({
            "wall_ms": 10000, "work_macs": 1000000000, "device_bytes": 12000000, "host_bytes": 12000000,
            "ssd_bytes": 12000000, "ssd_write_bytes": 96000000, "spend_microusd": 100,
        });
        let arm = |id: &str, middle_weights: &str, middle_passes: u32| {
            json!({
                "id": id,
                "model": {
                    "vocab": self.input["tokenizer"]["vocab"], "width": 8, "heads": 2, "kv_heads": 1,
                    "head_dim": 4, "ff": 12, "middle_passes": middle_passes, "middle_weights": middle_weights,
                    "window": 3, "rope_base": 10000000.0, "rope_scale": 1.0, "norm_eps": 0.00001,
                },
                "mask": {"version": 1, "selection": "all"},
            })
        };
        serde_json::to_vec(&json!({
            "version": 1, "protocol_sha256": DIGEST, "protocol_revision": "fictional-1", "code_revision": CODE,
            "exclusion_sha256": self.receipt["exclusion_digest"], "preregistration_sha256": self.preregistration_sha256,
            "checker_revision": self.receipt["checker_revision"], "input_sha256": sha256(&self.input_bytes()),
            "receipt_sha256": sha256(&self.receipt_bytes()), "evidence_sha256": self.receipt["receipt"],
            "shards": self.input["token_shards"], "tokenizer": self.input["tokenizer"],
            "control_sha256": self.input["control_sha256"],
            "arms": [
                arm("untied_equal_weights", "untied", 1), arm("untied_equal_work", "untied", 2),
                arm("fixed_shared_middle", "shared", 2),
            ],
            "optimizer": {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8},
            "schedule": {"learning_rate": 0.01, "steps": 4}, "accumulation": 1, "precision": "f32",
            "max_eval_positions": 8, "max_decode_tokens": 3,
            "seeds": {"weights": 1, "data": 2, "timing": 3},
            "trial": {"task": "literal-copy", "source": "invented", "length": 256, "repeat": 0},
            "ceilings": {"untied_equal_weights": budget, "untied_equal_work": budget, "fixed_shared_middle": budget},
            "grant_ids": ["fictional-grant"], "stage": "synthetic",
        })).unwrap()
    }
}

struct Snapshot<'a>(Authority<'a>);

impl AuthorityProvider for Snapshot<'_> {
    fn current(&self) -> cursus_train::Result<Authority<'_>> {
        Ok(self.0)
    }
}

pub(super) fn assert_round_trip(wire: &Wire, pilot: &CheckedPilot) {
    let plan = wire.plan().unwrap();
    let expected = InputManifest::parse(pilot.manifest_bytes()).unwrap();
    assert_eq!(plan.input(), &expected);
    assert_eq!(plan.run().shards, expected.token_shards);
    assert!(matches!(
        wire.refusal(),
        cursus_train::Error::Admission("synthetic grants are restricted to test builds")
    ));
}
