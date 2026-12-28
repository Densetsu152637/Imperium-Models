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
    let encoded = serde_json::to_vec(&result).unwrap();
    let decoded: FrozenPolicy = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded.digest().unwrap(), result.sha256);
    assert_eq!(serde_json::to_vec(&decoded).unwrap(), encoded);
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
    let checkpoint = fitted.checkpoint_bytes().unwrap();
    let resumed = SyntheticArm::resume(
        manifest_with_policy(&result),
        selected.clone(),
        CAPACITY,
        &checkpoint,
    )
    .unwrap();
    assert_eq!(resumed.checkpoint_bytes().unwrap(), checkpoint);
    let admitted = manifest_with_policy(&result);
    let cold = LoadedArm::load_cpu(&admitted, selected, &bytes).unwrap();
    assert_exported_parameters(&fitted, &cold);
    let decode = |view: ModelArm<'_>| {
        let ModelArm::Halting(arm) = view else { unreachable!() };
        let mut state = arm.new_state(3, 1).unwrap();
        let out = arm.step(&mut state, 4).unwrap();
        (values(&out.token.logits).into_iter().map(f32::to_bits).collect::<Vec<_>>(), out.route)
    };
    assert_eq!(fitted.with_inference(decode).unwrap(), decode(cold.evaluator().unwrap()));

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

    let prefix = [TrainingLane::single(&[1, 4, 7], &[true, true])];
    let trailing_masked = [TrainingLane::single(&[1, 4, 7, 3], &[true, true, false])];
    let train = batch(model.config(), &prefix);
    let dev = batch(model.config(), &trailing_masked);
    assert!(matches!(
        fit_synthetic_policy(
            &model,
            &m,
            FitPartition { partition: Partition::Train, batch: &train },
            FitPartition { partition: Partition::Development, batch: &dev },
            settings()
        ),
        Err(crate::Error::Admission("development and training example inventory coincide"))
    ));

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
    assert!(
        work.exits.iter().all(|exit| exit.depth == 1 && exit.stratum.as_ref() == "literal-copy")
    );
    assert_eq!(work.skipped_middle as usize, work.exits.len());
    assert!(work.gate_macs > 0 && work.full_depth_macs > work.dense.forward_macs);
}

#[test]
fn negative_controls_matched() {
    retained_projection_controls();
    probe_matched_fixed_depth();
    refuses_unmatched_adaptive_work();
    retained_dense_controls();
}

fn retained_projection_controls() {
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
}

fn probe_matched_fixed_depth() {
    let examples = lanes();
    let active = start(Mechanism::AdaptiveHalting, None);
    let prepared = batch(active.model.config(), &examples);
    let mut chosen = active.compare_initial(&prepared).unwrap();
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

    let exits = &matched.forward().work.exits;
    assert!(independent_fixed_probe_matches(&fixed, &prepared, exits));
    let last_length = prepared.segments().last().unwrap().tokens.len();
    assert!(!independent_fixed_probe_matches(
        &fixed,
        &prepared,
        &exits[..exits.len() - last_length],
    ));
    let first = exits[0].predictions.unwrap().later;
    let stale = exits
        .iter()
        .map(|exit| exit.predictions.unwrap().later)
        .find(|&later| (later - first).abs() > 1e-8)
        .expect("different probe features produce distinct later scores");
    let route = exits[0].route;
    let gates = exits[0].gate_evaluations;
    matched.replace_later_for_test(0, stale);
    assert_eq!(matched.forward().work.exits[0].route, route);
    assert_eq!(matched.forward().work.exits[0].gate_evaluations, gates);
    assert_eq!(matched.forward().work.gate_macs, 288);
    assert_eq!(matched.forward().work.dense.forward_macs, 16_608);
    assert!(chosen.validate_work(&matched, Control::WorkMatchedFixedDepth).is_err());

    // A common feature substitution can leave the two executions in agreement.
    // The independent feature replay must reject it even if the pair still matches.
    chosen.replace_later_for_test(0, stale);
    chosen.validate_work(&matched, Control::WorkMatchedFixedDepth).unwrap();
    assert!(!independent_fixed_probe_matches(&fixed, &prepared, &matched.forward().work.exits));

    chosen.replace_later_for_test(0, first);
    matched.replace_later_for_test(0, first);
    chosen.validate_work(&matched, Control::WorkMatchedFixedDepth).unwrap();
    matched.omit_probe_for_test();
    assert_eq!(matched.forward().work.dense.forward_macs, 16_608);
    assert!(chosen.validate_work(&matched, Control::WorkMatchedFixedDepth).is_err());
}

fn independent_fixed_probe_matches(
    fixed: &SyntheticArm,
    prepared: &ArmTrainingBatch<'_>,
    exits: &[Exit],
) -> bool {
    let ArmOptions::AdaptiveHalting { policy: frozen, .. } = &fixed.spec.options else {
        unreachable!()
    };
    let mut groups = exits.chunk_by(|a, b| (a.lane, a.segment) == (b.lane, b.segment));
    for segment in prepared.segments() {
        let Some(receipts) = groups.next() else {
            return false;
        };
        if segment.tokens.len() != receipts.len()
            || (receipts[0].lane, receipts[0].segment) != (segment.lane, segment.segment)
        {
            return false;
        }
        let mut prefix = fixed
            .model
            .new_segment_state(segment.lane as u64, segment.segment, segment.tokens.len())
            .unwrap();
        for (offset, (&id, exit)) in segment.tokens.iter().zip(receipts).enumerate() {
            if exit.position != segment.start + offset {
                return false;
            }
            let stage = fixed.model.stage(&prefix, id, 1).unwrap();
            let row = values(&stage.traces().last().unwrap().activation);
            let p = &frozen.policy.scorer;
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
                let error = (actual - expected).abs();
                if !error.is_finite() || error >= 1e-12 {
                    return false;
                }
            }
            (prefix, _) = fixed.model.finish(stage, 1).unwrap();
        }
    }
    groups.next().is_none()
}

fn refuses_unmatched_adaptive_work() {
    let examples = lanes();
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
}

fn retained_dense_controls() {
    let examples = lanes();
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
        // Two lanes, six positions, four blocks and four materialized KV channels.
        // Delayed: 18 prefix rows per lane. Mixing: seven projections per position.
        let expected_kv = match mechanism {
            Mechanism::DelayedFeedback => Some((2_304, 128)),
            Mechanism::DepthMixing => Some((1_344, 384)),
            Mechanism::AdaptiveHalting | Mechanism::OneCorrection => None,
        };
        if let Some((per_operand, packed_pair)) = expected_kv {
            assert_eq!(peaks.retained_key_bytes, per_operand);
            assert_eq!(peaks.retained_value_bytes, per_operand);
            assert_eq!(peaks.kv_backward_bytes, 2 * per_operand + packed_pair);
        }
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
    let retained = [Mechanism::DelayedFeedback, Mechanism::OneCorrection, Mechanism::DepthMixing];
    let old_spec = spec(&enabled, Mechanism::AdaptiveHalting, None);
    let ordinary = baseline(&enabled);
    let train_examples = [TrainingLane::single(&[1, 4, 7, 3], &[true; 3])];
    let dev_examples = [TrainingLane::single(&[5, 9, 2, 8], &[true; 3])];
    let train = batch(ordinary.config(), &train_examples);
    let dev = batch(ordinary.config(), &dev_examples);
    for mechanism in retained {
        let switched = enabled.disable_bytes(mechanism, "held after failure".into()).unwrap();
        let changed = ArmManifest::parse(&bytes, Some(&switched)).unwrap();
        assert!(changed.halting_policy_sha256().is_none());
        assert!(old_spec.validate(&changed).is_err());
        let settings = policy(&changed, true).policy;
        let fitted = fit_synthetic_policy(
            &ordinary,
            &changed,
            FitPartition { partition: Partition::Train, batch: &train },
            FitPartition { partition: Partition::Development, batch: &dev },
            FitSettings { bounds: settings.bounds, rule: settings.rule, horizon: 1, updates: 1 },
        )
        .unwrap();
        let pinned = changed.pin_halting_policy(&fitted).unwrap();
        let updated = ArmManifest::parse(&bytes, Some(&pinned)).unwrap();
        let fresh = ArmSpec {
            options: ArmOptions::AdaptiveHalting { policy: Box::new(fitted), matched_depth: None },
            control: None,
        };
        assert!(SyntheticArm::start(updated, fresh, CAPACITY).is_ok());
    }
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
    // Independent from the reported peak: 3,400,560 dense CPU bytes,
    // 49,920 correction workspace, 3,072 side Adam and tensor scratch,
    // 49,152 retained cache receipts, and 40,960 current-token trace bytes.
    // 18 source rows per lane, two lanes, seven block applications and four
    // actual KV channels give 4,032 bytes each for K and V. Their adjoints
    // and one 128-byte packed pair add 8,192 bytes.
    let exact = 3_559_920;
    assert_eq!(arm.peaks().retained_key_bytes, 4_032);
    assert_eq!(arm.peaks().retained_value_bytes, 4_032);
    assert_eq!(arm.peaks().kv_backward_bytes, 8_192);
    assert_eq!(arm.peaks().host_peak_bytes, exact);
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

fn halting_bound_fixture(
    window: Option<usize>,
    task: &str,
    host_bytes: u64,
    width: u32,
    passes: u32,
) -> (ArmManifest, ArmSpec) {
    let mut source = fixture();
    let config = &mut source.run["arms"][2]["model"];
    for (key, value) in [
        ("width", width),
        ("head_dim", width),
        ("ff", 2),
        ("heads", 1),
        ("kv_heads", 1),
        ("middle_passes", passes),
    ] {
        config[key] = json!(value);
    }
    config["window"] = json!(window);
    source.run["trial"]["task"] = json!(task);
    source.run["ceilings"]["fixed_shared_middle"]["host_bytes"] = json!(host_bytes);
    let baseline = source.run_bytes();
    let extension = serde_json::to_vec(&sidecar(&baseline)).unwrap();
    let unpinned = ArmManifest::parse(&baseline, Some(&extension)).unwrap();
    let policy = policy(&unpinned, true);
    let pinned = unpinned.pin_halting_policy(&policy).unwrap();
    let manifest = ArmManifest::parse(&baseline, Some(&pinned)).unwrap();
    let spec = ArmSpec {
        control: Some(Control::FixedSharedMiddle),
        options: ArmOptions::AdaptiveHalting { policy: Box::new(policy), matched_depth: None },
    };
    (manifest, spec)
}

#[test]
fn arm_limits_bound_full_and_windowed_histories_and_reject_long_labels() {
    // 66 blocks, 256 positions and one resident token trace. The full
    // prefix contributes 256 sources per block; window three contributes
    // four, including the oldest masked slot. A copied trace per token
    // would take 69,476,352 bytes for inline RowTag values alone.
    // Full retains 32,896 rows per block; windowed retains 1,018. Each K
    // or V row holds two f32 channels. These operands outlive the trace.
    for (window, trace_bytes, operand_bytes, backward_bytes, host_bytes) in [
        (None, 34_738_176, 17_369_088, 34_742_272, 179_360_384),
        (Some(3), 675_840, 537_504, 1_075_072, 77_967_680),
    ] {
        let (manifest, spec) = halting_bound_fixture(window, "synthetic", host_bytes - 1, 2, 64);
        assert!(matches!(
            SyntheticArm::start(manifest, spec, [1, 256]),
            Err(crate::Error::Admission("synthetic arm payload exceeds the host ceiling"))
        ));
        let (manifest, spec) = halting_bound_fixture(window, "synthetic", host_bytes, 2, 64);
        let run = SyntheticArm::start(manifest, spec, [1, 256]).unwrap();
        assert_eq!(run.peaks().trace_bytes, trace_bytes);
        assert_eq!(run.peaks().retained_key_bytes, operand_bytes);
        assert_eq!(run.peaks().retained_value_bytes, operand_bytes);
        assert_eq!(run.peaks().kv_backward_bytes, backward_bytes);
        assert_eq!(run.peaks().host_peak_bytes, host_bytes);
    }
    let label = "é".repeat(65);
    let (manifest, spec) = halting_bound_fixture(None, &label, 179_360_384, 2, 64);
    assert!(matches!(
        SyntheticArm::start(manifest, spec, [1, 256]),
        Err(crate::Error::Admission("arm stratum exceeds the label bound"))
    ));
}

#[test]
fn arm_limits_refuse_retained_kv_at_twelve_million_before_training() {
    // No window, four attention applications per token, and 24 actual
    // KV channels. Even V alone requires 12,632,064 bytes across positions.
    let (manifest, spec) = halting_bound_fixture(None, "synthetic", 12_000_000, 24, 2);
    assert!(matches!(
        SyntheticArm::start(manifest, spec, [1, 256]),
        Err(crate::Error::Admission("synthetic arm payload exceeds the host ceiling"))
    ));

    // The old bound was 11,780,160 bytes. Both complete operands, both
    // sets of adjoints, and one 256-row packed pair add 50,577,408 bytes.
    let (manifest, spec) = halting_bound_fixture(None, "synthetic", 62_357_568, 24, 2);
    let run = SyntheticArm::start(manifest, spec, [1, 256]).unwrap();
    assert_eq!(run.checkpoint_step(), 0);
    assert_eq!(run.peaks().retained_key_bytes, 12_632_064);
    assert_eq!(run.peaks().retained_value_bytes, 12_632_064);
    assert_eq!(run.peaks().kv_backward_bytes, 25_313_280);
    assert_eq!(run.peaks().host_peak_bytes, 62_357_568);
    assert!(ArmPeaks::calculate(&run.manifest, &run.spec, [usize::MAX, usize::MAX]).is_err());
}
