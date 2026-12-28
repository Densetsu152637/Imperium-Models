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
        let m = manifest();
        let options = spec(&m, mechanism, None);
        let mut resumed = SyntheticArm::resume(m, options, CAPACITY, &bytes).unwrap();
        assert_eq!(bytes, resumed.checkpoint_bytes().unwrap());
        let variants = [TrainingLane::single(&SHORT, &[true, true])];
        initial.step(&[&examples, &variants]).unwrap();
        resumed.step(&[&examples, &variants]).unwrap();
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
        let expected = decode(arm.evaluator().unwrap(), &IDS, 2);
        let bytes = arm.export_bytes().unwrap();
        let m = manifest();
        let loaded = LoadedArm::load_cpu(&m, spec(&m, mechanism, None), &bytes).unwrap();
        let actual = decode(loaded.evaluator().unwrap(), &IDS, 2);
        assert!(expected.iter().zip(actual).all(|(a, b)| close(a, &b)));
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
