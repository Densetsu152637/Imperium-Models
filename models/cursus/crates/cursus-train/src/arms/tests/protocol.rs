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
    assert_eq!(m.halting_policy_sha256(), Some(preselected.sha256.as_str()));
    let selected = ArmSpec {
        options: ArmOptions::AdaptiveHalting {
            policy: Box::new(result.clone()),
            matched_depth: None,
        },
        control: None,
    };
    assert!(selected.validate(&m).is_err());
    let admitted = manifest_with_policy(&result);
    let mut fitted = SyntheticArm::start(admitted, selected.clone(), CAPACITY).unwrap();
    let fixture_lanes = lanes();
    fitted.step(&[&fixture_lanes]).unwrap();
    let bytes = fitted.export_bytes().unwrap();
    let admitted = manifest_with_policy(&result);
    let cold = LoadedArm::load_cpu(&admitted, selected, &bytes).unwrap();
    let decode = |view: ModelArm<'_>| {
        let ModelArm::Halting(arm) = view else { unreachable!() };
        let mut state = arm.new_state(3, 1).unwrap();
        let out = arm.step(&mut state, 4).unwrap();
        (values(&out.token.logits).into_iter().map(f32::to_bits).collect::<Vec<_>>(), out.route)
    };
    assert_eq!(decode(fitted.evaluator().unwrap()), decode(cold.evaluator().unwrap()));

    // The same source segments in a different lane order or with a different mask
    // are still training examples and cannot freeze a development result.
    let train_dupes =
        [TrainingLane::single(&IDS, &[true; 5]), TrainingLane::single(&SHORT, &[true; 2])];
    let dev_dupes =
        [TrainingLane::single(&SHORT, &[true, false]), TrainingLane::single(&IDS, &[true; 5])];
    assert!(
        fit_synthetic_policy(
            &model,
            &m,
            FitPartition {
                partition: Partition::Train,
                batch: &batch(model.config(), &train_dupes)
            },
            FitPartition {
                partition: Partition::Development,
                batch: &batch(model.config(), &dev_dupes)
            },
            settings(),
        )
        .is_err()
    );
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
    let examples = lanes();
    for mechanism in [Mechanism::DelayedFeedback, Mechanism::OneCorrection, Mechanism::DepthMixing]
    {
        let active = start(mechanism, None);
        let first = active.compare_initial(&batch(active.model.config(), &examples)).unwrap();
        for &control in active.manifest.controls(mechanism) {
            let runner = start(mechanism, Some(control));
            let control_run =
                runner.compare_initial(&batch(runner.model.config(), &examples)).unwrap();
            first.validate_work(&control_run, control).unwrap();
            let fixed = control_run.forward();
            let selected = first.forward();
            assert_eq!(fixed.work.dense.applied_blocks, selected.work.dense.applied_blocks);
            assert_ne!(values(&fixed.output.logits), values(&selected.output.logits));
            if matches!(control, Control::ComputeAndDiscard | Control::ZeroInjection) {
                assert!(fixed.work.dense.backward_macs < selected.work.dense.backward_macs);
            }
        }
    }

    let active = start(Mechanism::AdaptiveHalting, None);
    let prepared = batch(active.model.config(), &examples);
    let chosen = active.compare_initial(&prepared).unwrap();
    let fixed = start(Mechanism::AdaptiveHalting, Some(Control::WorkMatchedFixedDepth));
    let prepared = batch(fixed.model.config(), &examples);
    let mut matched = fixed.compare_initial(&prepared).unwrap();
    chosen.validate_work(&matched, Control::WorkMatchedFixedDepth).unwrap();
    assert_eq!(chosen.forward().work.dense.forward_macs, 16_608);
    assert_eq!(matched.forward().work.dense.forward_macs, 16_608);
    assert_eq!(matched.forward().work.gate_macs, 288);
    assert_eq!(matched.forward().work.dense.backward_macs, 31_344);
    let bare = HaltingArm::new(&fixed.model, HaltingMode::Fixed(1))
        .unwrap()
        .forward_training(&prepared)
        .unwrap();
    assert_eq!(values(&bare.training.logits), values(&matched.forward().output.logits));
    let grad = crate::parameters::grads(&fixed.model, &bare.training.loss_sum.backward()).unwrap();
    let checked = crate::parameters::grads(
        &fixed.model,
        &matched.forward().output.loss_sum.clone().backward(),
    )
    .unwrap();
    assert!(grad.iter().all(|(name, value)| close(&values(value), &values(&checked[name]))));

    let ArmOptions::AdaptiveHalting { policy, .. } = &fixed.spec.options else { unreachable!() };
    for (segment, receipts) in prepared.segments().zip(
        matched.forward().work.exits.chunks_by(|a, b| (a.lane, a.segment) == (b.lane, b.segment)),
    ) {
        let mut prefix = fixed
            .model
            .new_segment_state(segment.lane as u64, segment.segment, segment.tokens.len())
            .unwrap();
        for (&id, exit) in segment.tokens.iter().zip(receipts) {
            let stage = fixed.model.stage(&prefix, id, 1).unwrap();
            let row = values(&stage.traces().last().unwrap().activation);
            let p = &policy.policy.scorer;
            let [signed, repair, damage, later] =
                [&p.signed, &p.repair, &p.damage, &p.later].map(|head| {
                    row.iter().zip(&head.weights).map(|(&x, &w)| f64::from(x) * w).sum::<f64>()
                        + head.bias
                });
            let [repair, damage] = [repair.exp(), damage.exp()];
            let denominator = 1.0 + repair + damage;
            let reported = exit.predictions.unwrap();
            assert_eq!(exit.gate_evaluations, 1);
            for (actual, expected) in [
                (reported.signed, signed.tanh()),
                (reported.later, later.tanh()),
                (reported.repair, repair / denominator),
                (reported.damage, damage / denominator),
            ] {
                assert!((actual - expected).abs() < 1e-12);
            }
            (prefix, _) = fixed.model.finish(stage, 1).unwrap();
        }
    }
    matched.omit_probe_for_test();
    assert_eq!(matched.forward().work.dense.forward_macs, 16_608);
    assert!(chosen.validate_work(&matched, Control::WorkMatchedFixedDepth).is_err());

    let continued = policy(&unpinned_manifest(), false);
    let control = |kind| {
        let m = manifest_with_policy(&continued);
        let selector = ArmSpec {
            control: kind,
            options: ArmOptions::AdaptiveHalting {
                policy: Box::new(continued.clone()),
                matched_depth: (kind == Some(Control::WorkMatchedFixedDepth)).then_some(1),
            },
        };
        let runner = SyntheticArm::start(m, selector, CAPACITY).unwrap();
        runner.compare_initial(&batch(runner.model.config(), &examples)).unwrap()
    };
    let deep = control(None);
    let shallow = control(Some(Control::WorkMatchedFixedDepth));
    assert_eq!(deep.forward().work.dense.forward_macs, 21_664);
    assert!(deep.validate_work(&shallow, Control::WorkMatchedFixedDepth).is_err());
    let ordinary = control(Some(Control::FixedSharedMiddle));
    assert_eq!(ordinary.forward().work.dense.forward_macs, 21_376);
    assert_eq!(ordinary.forward().work.gate_macs, 0);

    // Run the retained dense constructions on the same shifted targets.
    let m = manifest();
    for dense in [ArmId::FixedSharedMiddle, ArmId::UntiedEqualWeights, ArmId::UntiedEqualWork] {
        let cfg = &m.baseline().arm(dense).model;
        let model = crate::parameters::seeded_model(
            cfg,
            &Device::flex().autodiff(),
            m.baseline().seeds.weights,
        )
        .unwrap();
        let examples = batch(cfg, &examples);
        let mut update = crate::step::Accumulated::default();
        update.add(&model, examples.dense()).unwrap();
        assert_eq!(update.work.target_tokens, 6);
        assert_eq!(update.work.applied_blocks, 12 * (cfg.middle_passes + 2) as u128);
        assert!(
            crate::step::apply(
                &model,
                &crate::step::Optimizer::new(),
                update,
                m.baseline().optimizer,
                m.baseline().schedule.learning_rate,
                &m.baseline().arm(dense).mask.selection
            )
            .is_ok()
        );
    }
}

#[test]
fn confounded_comparison_refused() {
    let examples = lanes();
    let selected = start(Mechanism::DepthMixing, None);
    let active = selected.compare_initial(&batch(selected.model.config(), &examples)).unwrap();
    let control = start(Mechanism::DepthMixing, Some(Control::Identity));
    let correct = control.compare_initial(&batch(control.model.config(), &examples)).unwrap();
    assert!(active.validate_work(&correct, Control::Identity).is_ok());
    assert!(active.validate_work(&active, Control::Identity).is_err());
    let labels = [
        TrainingLane {
            tokens: &IDS,
            observed: &[true, false, false, true, true],
            segment_starts: &[2],
        },
        TrainingLane::single(&SHORT, &[true, true]),
    ];
    let edited = control.compare_initial(&batch(control.model.config(), &labels)).unwrap();
    assert!(active.validate_work(&edited, Control::Identity).is_err());

    let mut source = fixture();
    source.run["arms"][1]["model"]["middle_passes"] = json!(3);
    let base = source.run_bytes();
    let bound =
        ArmManifest::parse(&base, Some(&serde_json::to_vec(&sidecar(&base)).unwrap())).unwrap();
    let spec = spec(&bound, Mechanism::DepthMixing, Some(Control::Identity));
    let control = SyntheticArm::start(bound, spec, CAPACITY).unwrap();
    let changed = control.compare_initial(&batch(control.model.config(), &examples)).unwrap();
    assert!(active.validate_work(&changed, Control::Identity).is_err());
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
