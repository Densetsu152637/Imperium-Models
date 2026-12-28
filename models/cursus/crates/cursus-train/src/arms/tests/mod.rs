use burn::tensor::{Device, Tensor};
use cursus_model::{
    halting::{
        AdaptivePolicy, AffineScore, DecisionRule, DepthBounds, FrozenScorer, GainEstimator,
    },
    looped::{ArmTrainingBatch, LoopConfig, LoopLm, TrainingLane},
};
use serde_json::{Value, json};

use super::*;
use crate::{
    manifest::{ArmId, sha256},
    tests::fixtures::fixture,
};

mod parity;
mod protocol;
mod state;

const CAPACITY: [usize; 2] = [2, 6];
const IDS: [usize; 6] = [1, 4, 7, 3, 6, 2];
const SHORT: [usize; 3] = [2, 5, 9];
const MASK: [bool; 5] = [true, false, true, true, true];

fn lanes() -> [TrainingLane<'static>; 2] {
    [
        TrainingLane { tokens: &IDS, observed: &MASK, segment_starts: &[2] },
        TrainingLane::single(&SHORT, &[true, true]),
    ]
}

fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_into_vec().unwrap()
}

fn bits<const D: usize>(tensor: &Tensor<D>) -> Vec<u32> {
    values(tensor).into_iter().map(f32::to_bits).collect()
}

fn assert_exported_parameters(live: &SyntheticArm, loaded: &LoadedArm) {
    let expected = crate::parameters::weights(&live.model).unwrap();
    let (dense, side) = loaded.weights_for_test().unwrap();
    for (trained, exported) in [(&expected, &dense), (&live.side.values, &side)] {
        assert_eq!(trained.keys().collect::<Vec<_>>(), exported.keys().collect::<Vec<_>>());
        for (name, tensor) in trained {
            assert_eq!(bits(tensor), bits(&exported[name]), "{name} differs in the export");
        }
    }
}

fn close(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(&a, &b)| (a - b).abs() <= 1e-4)
}

fn sidecar(baseline: &[u8]) -> Value {
    json!({
        "version":1,"baseline_sha256":sha256(baseline),
        "switches":{"adaptive_halting":true,"delayed_feedback":true,"one_correction":true,"depth_mixing":true},
        "controls":{
            "adaptive_halting":["fixed_shared_middle","work_matched_fixed_depth"],
            "delayed_feedback":["zero_injection","norm_matched_shallow","compute_and_discard"],
            "one_correction":["zero_injection","norm_matched_shallow","compute_and_discard"],
            "depth_mixing":["identity","earlier_input_weights","compute_and_discard"]
        }
    })
}

fn unpinned_manifest() -> ArmManifest {
    let bytes = fixture().run_bytes();
    ArmManifest::parse(&bytes, Some(&serde_json::to_vec(&sidecar(&bytes)).unwrap())).unwrap()
}

fn manifest_with_policy(frozen: &FrozenPolicy) -> ArmManifest {
    let unpinned = unpinned_manifest();
    let pinned = unpinned.pin_halting_policy(frozen).unwrap();
    ArmManifest::parse(&fixture().run_bytes(), Some(&pinned)).unwrap()
}

fn manifest() -> ArmManifest {
    manifest_with_policy(&policy(&unpinned_manifest(), true))
}

pub(crate) fn policy(m: &ArmManifest, stop: bool) -> FrozenPolicy {
    let width = m.baseline().arm(ArmId::FixedSharedMiddle).model.width;
    let head = |bias| AffineScore { weights: vec![0.0; width], bias };
    let mut result = FrozenPolicy {
        policy: AdaptivePolicy {
            bounds: DepthBounds { probe: 1, fallback: 2, continuation: 2 },
            rule: DecisionRule {
                estimator: GainEstimator::Signed,
                state_weight: 0.0,
                price_per_pass: 0.125,
            },
            scorer: FrozenScorer {
                signed: head(if stop { -2.0 } else { 2.0 }),
                repair: head(0.0),
                damage: head(0.0),
                // This score responds to the causal feature while leaving the
                // signed-only route and its gate work invariant.
                later: AffineScore {
                    weights: (0..width).map(|index| 0.5 / (index + 1) as f64).collect(),
                    bias: 0.0,
                },
            },
        },
        horizon: 1,
        input_sha256: m.baseline().input_sha256.clone(),
        fit_scope_sha256: m.fit_scope_sha256().unwrap(),
        training_sha256: sha256(b"synthetic training fixture"),
        development_sha256: sha256(b"synthetic development fixture"),
        sha256: String::new(),
    };
    result.sha256 = result.digest().unwrap();
    result
}

fn spec(m: &ArmManifest, arm: Mechanism, control: Option<Control>) -> ArmSpec {
    let options = match arm {
        Mechanism::AdaptiveHalting => ArmOptions::AdaptiveHalting {
            policy: Box::new(policy(m, true)),
            matched_depth: (control == Some(Control::WorkMatchedFixedDepth)).then_some(1),
        },
        Mechanism::DelayedFeedback => ArmOptions::DelayedFeedback { bottleneck: 2 },
        Mechanism::OneCorrection => ArmOptions::OneCorrection { bottleneck: 2 },
        Mechanism::DepthMixing => ArmOptions::DepthMixing,
    };
    ArmSpec { options, control }
}

fn start(arm: Mechanism, control: Option<Control>) -> SyntheticArm {
    let m = manifest();
    let opt = spec(&m, arm, control);
    SyntheticArm::start(m, opt, CAPACITY).unwrap()
}

fn batch<'a>(cfg: &LoopConfig, lanes: &'a [TrainingLane<'a>]) -> ArmTrainingBatch<'a> {
    ArmTrainingBatch::new(cfg, lanes).unwrap()
}

fn baseline(m: &ArmManifest) -> LoopLm {
    let cfg = &m.baseline().arm(ArmId::FixedSharedMiddle).model;
    crate::parameters::seeded_model(cfg, &Device::flex().autodiff(), m.baseline().seeds.weights)
        .unwrap()
}
