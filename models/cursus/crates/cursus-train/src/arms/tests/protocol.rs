use cursus_model::{
    halting::{Decision, HaltingArm, HaltingMode, Route},
    looped::TrainingLane,
};

use super::*;
use crate::manifest::Partition;

#[test]
fn halting_fit_and_accounting() {
    let m = manifest();
    let model = baseline(&m);
    let train = [TrainingLane::single(&IDS, &[true; 5])];
    let dev = [TrainingLane::single(&[5, 7, 1, 6], &[true; 3])];
    let train = batch(model.config(), &train);
    let dev = batch(model.config(), &dev);
    let preselected = policy(&m, true);
    let settings = || FitSettings {
        bounds: preselected.policy.bounds,
        rule: preselected.policy.rule,
        horizon: 1,
        updates: 4,
    };
    let result = fit_synthetic_policy(
        &model,
        &m,
        FitPartition { partition: Partition::Train, batch: &train },
        FitPartition { partition: Partition::Development, batch: &dev },
        settings(),
    )
    .unwrap();
    assert_eq!(result.sha256, result.digest().unwrap());
    assert!(result.policy.scorer.repair.bias != 0.0 || result.policy.scorer.damage.bias != 0.0);
    assert!(
        fit_synthetic_policy(
            &model,
            &m,
            FitPartition { partition: Partition::Development, batch: &train },
            FitPartition { partition: Partition::Development, batch: &dev },
            settings()
        )
        .is_err()
    );

    let mut invalid = preselected.policy;
    invalid.scorer.repair.weights.fill(f64::MAX);
    let forced = crate::parameters::weights(&model)
        .unwrap()
        .into_iter()
        .map(|(name, old)| {
            let scale = if name == "emb.weight" { 4.0 } else { 0.0 };
            (name, burn::tensor::Tensor::full(old.dims(), scale, &old.device()))
        })
        .collect();
    let poisoned = crate::parameters::replace(model.clone(), forced).unwrap();
    let reference = HaltingArm::new(&poisoned, HaltingMode::Adaptive(invalid)).unwrap();
    let fallback = reference
        .prefill(&mut reference.new_segment_state(4, 0, IDS.len()).unwrap(), &IDS)
        .unwrap();
    assert!(fallback.iter().any(|out| out.route == Route::Adaptive(Decision::Fallback)));
    let arm = start(Mechanism::AdaptiveHalting, None);
    let examples = lanes();
    let input = batch(arm.model.config(), &examples);
    let work = arm.forward(&input).unwrap().work;
    assert_eq!(work.exits.len(), IDS.len() + SHORT.len());
    assert!(work.exits.iter().all(|exit| exit.depth == 1 && exit.stratum == "literal-copy"));
    assert_eq!(work.skipped_middle as usize, work.exits.len());
    assert!(work.gate_macs > 0 && work.full_depth_macs > work.dense.forward_macs);
}

#[test]
fn negative_controls_matched() {
    for mechanism in [Mechanism::DelayedFeedback, Mechanism::OneCorrection, Mechanism::DepthMixing]
    {
        let arm = start(mechanism, None);
        let examples = lanes();
        let selected = arm.forward(&batch(arm.model.config(), &examples)).unwrap();
        for &control in arm.manifest.controls(mechanism) {
            // Compare against identical initial backbone and projection bytes.
            let m = manifest();
            let variant = spec(&m, mechanism, Some(control));
            let mut runner = SyntheticArm::start(m, variant, CAPACITY).unwrap();
            runner.model = arm.model.clone();
            runner.side = arm.side.clone();
            let fixed = runner.forward(&batch(runner.model.config(), &examples)).unwrap();
            assert_eq!(
                fixed.work.dense.forward_macs, selected.work.dense.forward_macs,
                "{mechanism:?} {control:?}"
            );
            assert_eq!(fixed.work.dense.applied_blocks, selected.work.dense.applied_blocks);
            assert_ne!(values(&fixed.output.logits), values(&selected.output.logits));
        }
    }
    let baseline = start(Mechanism::AdaptiveHalting, Some(Control::FixedSharedMiddle));
    let matched = start(Mechanism::AdaptiveHalting, Some(Control::WorkMatchedFixedDepth));
    let examples = lanes();
    let ordinary = baseline.forward(&batch(baseline.model.config(), &examples)).unwrap();
    let fixed = matched.forward(&batch(matched.model.config(), &examples)).unwrap();
    assert_eq!(ordinary.work.dense.forward_macs, fixed.work.dense.forward_macs);
    assert_eq!(baseline.manifest.dense_controls(), ArmId::ALL);
}

#[test]
fn confounded_comparison_refused() {
    let m = manifest();
    let arm = Mechanism::DepthMixing;
    let model = &m.baseline().arm(m.baseline_arm(arm, None).unwrap()).model;
    let records = sha256(b"same sequence, segments and observed targets");
    let pair = Comparison {
        manifest_sha256: m.baseline_sha256(),
        input_sha256: &m.baseline().input_sha256,
        examples_sha256: &records,
        model,
    };
    assert!(pair.validate(pair, &m, arm).is_ok());
    let mut depth = model.clone();
    depth.middle_passes += 1;
    assert!(pair.validate(Comparison { model: &depth, ..pair }, &m, arm).is_err());
    let edited = sha256(b"same input, boundary moved");
    assert!(pair.validate(Comparison { examples_sha256: &edited, ..pair }, &m, arm).is_err());
}

#[test]
fn arm_cost_ledger() {
    for mechanism in Mechanism::ALL {
        let arm = start(mechanism, None);
        let examples = lanes();
        let main = arm.forward(&batch(arm.model.config(), &examples)).unwrap().work;
        assert_eq!(main.dense.target_tokens, 6);
        assert!(main.dense.forward_macs > 0);
        let peaks = arm.peaks();
        assert!(peaks.workspace_bytes > peaks.accumulation_bytes);
        assert!(peaks.optimizer_bytes > 0 && peaks.evaluation_bytes > 0);
        assert_eq!(main.gate_macs > 0, mechanism == Mechanism::AdaptiveHalting);
        assert_eq!(
            main.feedback_macs > 0,
            matches!(mechanism, Mechanism::DelayedFeedback | Mechanism::OneCorrection)
        );
        assert_eq!(main.feedback_provisional_blocks > 0, mechanism == Mechanism::OneCorrection);
        assert_eq!(main.mix_macs > 0, mechanism == Mechanism::DepthMixing);
        assert!(ArmPeaks::calculate(&arm.manifest, &arm.spec, [0, 6]).is_err());
    }
}

#[test]
fn failed_arm_keeps_baseline() {
    let bytes = fixture().run_bytes();
    let enabled = manifest();
    let invalid = ArmSpec { options: ArmOptions::DelayedFeedback { bottleneck: 0 }, control: None };
    assert!(invalid.validate(&enabled).is_err());
    let failed_bytes = enabled
        .disable_bytes(Mechanism::DelayedFeedback, "held after projection failure".into())
        .unwrap();
    let m = ArmManifest::parse(&bytes, Some(&failed_bytes)).unwrap();
    let mut failed: Value = serde_json::from_slice(&failed_bytes).unwrap();
    assert_eq!(
        m.disabled_reason(Mechanism::DelayedFeedback),
        Some("held after projection failure")
    );
    assert!(m.baseline_arm(Mechanism::DelayedFeedback, None).is_err());
    assert_eq!(m.dense_controls(), ArmId::ALL);
    let model = baseline(&m);
    let examples = lanes();
    assert!(model.forward_training(batch(model.config(), &examples).dense()).is_ok());
    failed["switches"]["delayed_feedback"] = json!(true);
    assert!(ArmManifest::parse(&bytes, Some(&serde_json::to_vec(&failed).unwrap())).is_err());
}

#[test]
fn arm_limits_refuse_raw_mask_and_one_byte_under_complete_host_peak() {
    let mut arm = start(Mechanism::OneCorrection, None);
    let capacities = arm.capacity;
    let id = vec![1; 32_768];
    let mask = vec![true; id.len() - 1];
    let example = [TrainingLane::single(&id, &mask)];
    assert!(matches!(
        arm.step(&[&example]),
        Err(crate::Error::Model(cursus_model::looped::LoopError::Bounds))
    ));
    assert_eq!(arm.checkpoint_step(), 0);
    assert_eq!(arm.rng.draws, 0);
    let exact = arm.peaks().host_peak_bytes;
    let with_limit = |bound| {
        let mut source = fixture();
        source.run["ceilings"]["untied_equal_work"]["host_bytes"] = json!(bound);
        let baseline = source.run_bytes();
        let extension = serde_json::to_vec(&sidecar(&baseline)).unwrap();
        let m = ArmManifest::parse(&baseline, Some(&extension)).unwrap();
        let selector = spec(&m, Mechanism::OneCorrection, None);
        SyntheticArm::start(m, selector, capacities)
    };
    assert!(with_limit(exact).is_ok());
    assert!(matches!(
        with_limit(exact - 1),
        Err(crate::Error::Admission("synthetic arm payload exceeds the host ceiling"))
    ));
}
