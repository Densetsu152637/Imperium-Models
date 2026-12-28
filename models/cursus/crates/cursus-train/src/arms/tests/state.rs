use cursus_model::{
    halting::{Decision, Route},
    looped::RowPass,
};

use super::*;

fn decode(arm: ModelArm<'_>, ids: &[usize], cut: usize) -> Vec<Vec<f32>> {
    macro_rules! replay {
        ($arm:ident, $trace:expr) => {{
            let mut state = $arm.new_segment_state(9, 3, ids.len() + 2).unwrap();
            let logits = $arm.prefill(&mut state, &ids[..cut]).unwrap();
            let snapshot = state.snapshot();
            // Fork by executing and rejecting a suffix before replaying the true continuation.
            assert!($arm.prefill(&mut state, &[usize::MAX]).is_err());
            assert_eq!(state.position(), cut);
            $arm.step(&mut state, 0).unwrap();
            state.restore(&snapshot).unwrap();
            assert_eq!(state.position(), cut);
            let tail = $arm.prefill(&mut state, &ids[cut..]).unwrap();
            let result: Vec<Vec<f32>> = logits.into_iter().chain(tail).map($trace).collect();
            state.reset(9);
            assert!(state.restore(&snapshot).is_err());
            let next = $arm.step(&mut state, ids[0]).unwrap();
            assert!(close(&($trace)(next), &result[0]));
            result
        }};
    }
    match arm {
        ModelArm::Halting(arm) => replay!(arm, |trace: cursus_model::halting::HaltTrace| {
            assert_eq!(trace.route, Route::Adaptive(Decision::Stop));
            values(&trace.token.logits)
        }),
        ModelArm::Delayed(arm) | ModelArm::Correction(arm) => replay!(
            arm,
            |trace: cursus_model::looped::feedback::FeedbackOutput| values(&trace.trace.logits)
        ),
        ModelArm::Mixing(arm) => replay!(
            arm,
            |trace: cursus_model::looped::depth_mix::MixToken| values(&trace.output.logits)
        ),
    }
}

#[test]
fn read_provenance() {
    let arm = start(Mechanism::DelayedFeedback, None);
    let ModelArm::Delayed(reference) = arm.evaluator().unwrap() else { unreachable!() };
    let mut a = reference.new_segment_state(4, 1, 5).unwrap();
    reference.step(&mut a, 2).unwrap();
    let expected = a.tokens()[0].tail.origin();
    assert!(expected.matches(&a.tokens()[0].tail.origin()));
    for fault in 0..5 {
        let mut other = expected.clone();
        match fault {
            0 => other.tag.request += 1,
            1 => other.segment = Some(5),
            2 => other.tag.position += 1,
            3 => other.tag.depth = cursus_model::looped::Depth::Middle(1),
            4 => other.pass = RowPass::Provisional,
            _ => unreachable!(),
        }
        assert!(!expected.matches(&other));
    }
    let snap = a.snapshot();
    let staged = reference.stage(&a, 3).unwrap();
    a.restore(&snap).unwrap();
    assert!(reference.commit(&mut a, staged).is_err());
    a.reset(4);
    reference.step(&mut a, 2).unwrap();
    let stale = a.tokens()[0].tail.origin();
    assert_eq!(stale.tag, expected.tag);
    assert!(!expected.matches(&stale));
    assert!(a.restore(&snap).is_err());
    assert_eq!(a.position(), 1);
}

#[test]
fn serial_composition_all_cuts() {
    for mechanism in Mechanism::ALL {
        let arm = start(mechanism, None);
        let reference = decode(arm.evaluator().unwrap(), &IDS, IDS.len());
        for cut in 0..=IDS.len() {
            let observed = decode(arm.evaluator().unwrap(), &IDS, cut);
            assert_eq!(observed.len(), reference.len());
            assert!(
                observed.iter().zip(&reference).all(|(a, b)| close(a, b)),
                "{mechanism:?} {cut}"
            );
        }
    }
}

#[test]
fn arm_resume_and_restore() {
    let examples = lanes();
    for mechanism in Mechanism::ALL {
        let mut initial = start(mechanism, None);
        initial.step(&[&examples]).unwrap();
        let bytes = initial.checkpoint_bytes().unwrap();
        let live_forward = initial.forward(&batch(initial.model.config(), &examples)).unwrap();
        let m = manifest();
        let options = spec(&m, mechanism, None);
        let mut resumed = SyntheticArm::resume(m, options, CAPACITY, &bytes).unwrap();
        assert_eq!(bytes, resumed.checkpoint_bytes().unwrap());
        let resumed_forward = resumed.forward(&batch(resumed.model.config(), &examples)).unwrap();
        assert_eq!(
            bits(&live_forward.output.logits),
            bits(&resumed_forward.output.logits),
            "{mechanism:?} autodiff logits differ after optimizer resume",
        );
        let variants = [TrainingLane::single(&SHORT, &[true, true])];
        let batches = [examples.as_slice(), variants.as_slice()];
        initial.step(&batches).unwrap();
        resumed.step(&batches).unwrap();
        assert_eq!(initial.checkpoint_bytes().unwrap(), resumed.checkpoint_bytes().unwrap());

        let m = manifest();
        let wrong = spec(&m, Mechanism::ALL[(mechanism as usize + 1) % Mechanism::ALL.len()], None);
        assert!(SyntheticArm::resume(m, wrong, CAPACITY, &bytes).is_err());
        let input = fixture().run_bytes();
        let mut switched = sidecar(&input);
        let disabled =
            if mechanism == Mechanism::DepthMixing { "delayed_feedback" } else { "depth_mixing" };
        switched["switches"][disabled] = json!(false);
        switched["controls"].as_object_mut().unwrap().remove(disabled);
        let m = ArmManifest::parse(&input, Some(&serde_json::to_vec(&switched).unwrap())).unwrap();
        let options = spec(&m, mechanism, None);
        assert!(SyntheticArm::resume(m, options, CAPACITY, &bytes).is_err());
    }
}

#[test]
fn arm_export_round_trip() {
    let examples = lanes();
    for mechanism in Mechanism::ALL {
        let mut arm = start(mechanism, None);
        assert!(arm.export_bytes().is_err());
        arm.step(&[&examples]).unwrap();
        let expected = arm.with_inference(|view| decode(view, &IDS, 2)).unwrap();
        let bytes = arm.export_bytes().unwrap();
        let m = manifest();
        let loaded = LoadedArm::load_cpu(&m, spec(&m, mechanism, None), &bytes).unwrap();
        assert_exported_parameters(&arm, &loaded);
        let actual = decode(loaded.evaluator().unwrap(), &IDS, 2);
        let trace_bits = |rows: Vec<Vec<f32>>| {
            rows.into_iter()
                .map(|row| row.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            trace_bits(expected),
            trace_bits(actual),
            "{mechanism:?} exported logits differ"
        );
        let mut corrupt = bytes.clone();
        corrupt[0] = b'X';
        assert!(LoadedArm::load_cpu(&m, spec(&m, mechanism, None), &corrupt).is_err());
        let wrong = if mechanism == Mechanism::DepthMixing {
            Mechanism::OneCorrection
        } else {
            Mechanism::DepthMixing
        };
        assert!(LoadedArm::load_cpu(&m, spec(&m, wrong, None), &bytes).is_err());
    }
}

#[test]
fn conditional_arm_adam_time_binds_every_name() {
    let mut arm = start(Mechanism::DelayedFeedback, None);
    let inactive = [TrainingLane::single(&[1, 2, 3], &[true, false])];
    let active = [TrainingLane::single(&[1, 2, 3], &[true, true])];
    arm.step(&[&inactive]).unwrap();
    assert_eq!(arm.side_active_steps, 0);
    assert!(arm.side_adam.is_empty());
    arm.step(&[&active]).unwrap();
    assert_eq!(arm.side_active_steps, 1);
    let moments = arm.side_adam.clone();
    arm.step(&[&inactive]).unwrap();
    assert_eq!(arm.step, 3);
    assert_eq!(arm.side_active_steps, 1);
    for (name, entry) in &arm.side_adam {
        assert_eq!(entry.time, 1);
        assert_eq!(values(&entry.first), values(&moments[name].first));
        assert_eq!(values(&entry.second), values(&moments[name].second));
    }
    let bytes = arm.checkpoint_bytes().unwrap();
    let m = manifest();
    let spec = spec(&m, Mechanism::DelayedFeedback, None);
    let restored = SyntheticArm::resume(m, spec.clone(), CAPACITY, &bytes).unwrap();
    assert_eq!(restored.checkpoint_bytes().unwrap(), bytes);

    let (magic, body) = bytes.split_at(bytes.iter().position(|&byte| byte == b'\n').unwrap() + 1);
    let mut altered: Value = serde_json::from_slice(body).unwrap();
    altered["side"][0]["time"] = json!(0);
    altered["side"][0]["first"] = json!([]);
    altered["side"][0]["second"] = json!([]);
    let mut corrupt = magic.to_vec();
    corrupt.extend(serde_json::to_vec(&altered).unwrap());
    assert!(SyntheticArm::resume(manifest(), spec, CAPACITY, &corrupt).is_err());
}

#[test]
fn interleaved_model_starts_preserve_seeded_weights() {
    let a = start(Mechanism::DelayedFeedback, None);
    let b = start(Mechanism::DepthMixing, None);
    let c = start(Mechanism::DelayedFeedback, None);
    assert_eq!(a.checkpoint_bytes().unwrap(), c.checkpoint_bytes().unwrap());
    let m = manifest();
    let spec = spec(&m, Mechanism::DepthMixing, None);
    let bytes = b.checkpoint_bytes().unwrap();
    let cold = SyntheticArm::resume(m, spec, CAPACITY, &bytes).unwrap();
    assert_eq!(bytes, cold.checkpoint_bytes().unwrap());
    let dense = |arm: &SyntheticArm, model: &LoopLm| {
        let options = lanes();
        let batch = batch(model.config(), &options);
        assert_eq!(model.config(), arm.model.config());
        values(&model.forward_training(batch.dense()).unwrap().logits)
    };
    assert_eq!(dense(&b, &b.model), dense(&b, &cold.model));
}

#[test]
fn enabled_arm_reconfiguration_invalidates_old_state_snapshot_and_stage() {
    use cursus_model::looped::{
        depth_mix::{DepthMix, MixControl, MixMode},
        feedback::{Feedback, FeedbackControl, FeedbackError, FeedbackMode},
    };

    for mechanism in [Mechanism::DelayedFeedback, Mechanism::OneCorrection] {
        let run = start(mechanism, None);
        let weights = run.side.feedback(run.model.config().width, 2);
        let mode = if mechanism == Mechanism::DelayedFeedback {
            FeedbackMode::Delayed(weights)
        } else {
            FeedbackMode::SingleCorrection(weights)
        };
        let arm = Feedback::new(&run.model, mode).unwrap();
        let mut old = arm.new_state(4, 5).unwrap();
        arm.step(&mut old, 1).unwrap();
        let candidate = arm.stage(&old, 3).unwrap();
        let snapshot = old.snapshot();
        let arm = arm.with_control(FeedbackControl::ZeroInjection).unwrap();
        assert!(matches!(arm.commit(&mut old, candidate), Err(FeedbackError::ForeignState)));
        assert!(matches!(arm.stage(&old, 3), Err(FeedbackError::ForeignState)));
        let mut fresh = arm.new_state(4, 5).unwrap();
        assert!(matches!(fresh.restore(&snapshot), Err(FeedbackError::ForeignState)));
        assert!(arm.step(&mut fresh, 1).is_ok());
    }

    let run = start(Mechanism::DepthMixing, None);
    let mixer = DepthMix::new(&run.model, MixMode::Gated);
    let mut first = mixer.new_state(4, 5).unwrap();
    mixer.step(&mut first, 2).unwrap();
    let snapshot = first.snapshot();
    let mixer = mixer.with_gain(run.side.gain()).unwrap();
    assert!(mixer.step(&mut first, 3).is_err());
    let mut second = mixer.new_state(4, 5).unwrap();
    assert!(second.restore(&snapshot).is_err());
    mixer.step(&mut second, 2).unwrap();
    let snapshot = second.snapshot();
    let control = mixer.with_control(MixControl::ComputeAndDiscard).unwrap();
    assert!(control.step(&mut second, 3).is_err());
    let mut third = control.new_state(4, 5).unwrap();
    assert!(third.restore(&snapshot).is_err());
    assert!(control.step(&mut third, 2).is_ok());
}
