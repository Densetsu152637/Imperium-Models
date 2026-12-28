use std::sync::atomic::AtomicBool;

use crate::looped::offload::{
    OffloadError, OffloadLm, OffloadStats, SplitExecution, VocabularyPlacement,
};
use crate::looped::{LoopError, LoopState, MiddleWeights};

use super::Hooks;
use super::fixture::{Fixture, IDS, SUFFIX, TIED, close, values};

fn split(execution: SplitExecution) -> VocabularyPlacement {
    VocabularyPlacement::Split { cpu_suffix: SUFFIX, execution }
}

#[test]
fn split_logits_and_state() {
    for middle in [MiddleWeights::Shared, MiddleWeights::Untied] {
        let fixture = Fixture::new(middle);
        let ordinary = fixture.ordinary();
        let mut control = ordinary.new_state(1, 8).unwrap();
        let mut mixed = fixture.mixed(split(SplitExecution::Concurrent), Hooks::default());
        let mut state = mixed.new_state(1, 8).unwrap();
        let cancel = AtomicBool::new(false);
        for id in IDS {
            let expected = ordinary.step(&mut control, id, fixture.schedule).unwrap();
            let actual = mixed.step(&mut state, id, true, &cancel).unwrap().unwrap();
            let hidden = values(&expected.hidden);
            let analytic: Vec<_> = TIED
                .iter()
                .map(|row| row.iter().zip(&hidden).map(|(&weight, &input)| weight * input).sum())
                .collect();
            close(&actual, &analytic);
            close(&actual, &values(&expected.logits));
            let mut ranked: Vec<_> = actual.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            assert!(ranked[0].1 - ranked[1].1 > 0.25);
            assert_eq!(ranked[0].0, id);
            assert_state(&state.inner, &control);
        }
        verify_snapshots(&fixture, &mut mixed, &mut state);
    }
}

fn verify_snapshots(
    fixture: &Fixture,
    model: &mut OffloadLm,
    state: &mut crate::looped::offload::OffloadState,
) {
    let snapshot = model.snapshot(state).unwrap();
    let cancel = AtomicBool::new(false);
    let first = model.step(state, 1, true, &cancel).unwrap().unwrap();
    model.restore(state, &snapshot).unwrap();
    let second = model.step(state, 1, true, &cancel).unwrap().unwrap();
    assert_eq!(first, second);
    let mut other_request = model.new_state(state.request(), 8).unwrap();
    assert!(matches!(
        model.restore(&mut other_request, &snapshot),
        Err(OffloadError::Model(LoopError::ForeignState))
    ));
    let foreign_model = fixture.mixed(split(SplitExecution::Concurrent), Hooks::default());
    assert!(matches!(
        foreign_model.snapshot(state),
        Err(OffloadError::Model(LoopError::ForeignState))
    ));
    let foreign_state = foreign_model.new_state(state.request(), 8).unwrap();
    let foreign_snapshot = foreign_model.snapshot(&foreign_state).unwrap();
    assert!(matches!(
        model.restore(state, &foreign_snapshot),
        Err(OffloadError::Model(LoopError::ForeignState))
    ));
    assert_eq!(state.position(), 5);
    model.reset(state, 2).unwrap();
    assert!(matches!(
        model.restore(state, &snapshot),
        Err(OffloadError::Model(LoopError::ForeignState))
    ));
    assert_eq!(state.position(), 0);
}

fn assert_state(actual: &LoopState, expected: &LoopState) {
    assert_eq!(actual.position(), expected.position());
    assert_eq!(actual.tokens().len(), expected.tokens().len());
    for (actual, expected) in actual.tokens().iter().zip(expected.tokens()) {
        assert_eq!(actual.schedule, expected.schedule);
        assert_eq!(actual.middle.len(), expected.middle.len());
        let actual = [&actual.lead, &actual.tail].into_iter().chain(actual.middle.iter());
        let expected = [&expected.lead, &expected.tail].into_iter().chain(expected.middle.iter());
        for (actual, expected) in actual.zip(expected) {
            assert_eq!(actual.tag, expected.tag);
            assert_eq!(actual.key.dtype(), expected.key.dtype());
            assert_eq!(actual.key.device(), expected.key.device());
            close(&values(&actual.key), &values(&expected.key));
            close(&values(&actual.value), &values(&expected.value));
        }
    }
}

#[test]
fn split_prefill_controls() {
    let fixture = Fixture::new(MiddleWeights::Shared);
    let ordinary = fixture.ordinary();
    let mut control = ordinary.new_state(1, 8).unwrap();
    let prompt = ordinary.prefill(&mut control, &IDS, fixture.schedule).unwrap();
    let answer = values(&prompt.last().unwrap().logits);
    let cancel = AtomicBool::new(false);
    for placement in [
        VocabularyPlacement::Primary,
        split(SplitExecution::Serial),
        split(SplitExecution::Concurrent),
    ] {
        let split = placement != VocabularyPlacement::Primary;
        let (mut baseline, mut state) = {
            let model = OffloadLm::load_checkpoint(
                &fixture.path,
                &fixture.config,
                fixture.options(placement),
                &fixture.device,
                &fixture.device,
            )
            .unwrap();
            let state = model.new_state(1, 8).unwrap();
            (model, state)
        };
        let scores = baseline.prefill(&mut state, &IDS, &cancel).unwrap().unwrap();
        close(&scores, &answer);
        assert_state(&state.inner, &control);
        assert_eq!(
            baseline.stats(),
            OffloadStats {
                embedding_uploads: 2 * u64::from(split),
                hidden_downloads: u64::from(split),
                primary_projections: 1,
                cpu_projections: u64::from(split),
                logit_downloads: 1,
                joins: u64::from(split),
                committed_tokens: IDS.len() as u64,
            }
        );
        assert!(baseline.prefill(&mut state, &[], &cancel).unwrap().is_none());
        let mut continued = control.fork();
        let expected = ordinary.step(&mut continued, 2, fixture.schedule).unwrap();
        let decode = baseline.step(&mut state, 2, true, &cancel).unwrap().unwrap();
        close(&decode, &values(&expected.logits));
        assert_state(&state.inner, &continued);
        assert_eq!(baseline.stats().primary_projections, 2);
        assert_eq!(baseline.stats().joins, 2 * u64::from(split));
    }
}

#[test]
fn split_borrowed_prefix() {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use crate::looped::stream::observations;
    use burn::backend::ExecutionError;

    let fixture = Fixture::new(MiddleWeights::Shared);
    let ordinary = fixture.ordinary();
    for placement in [
        VocabularyPlacement::Primary,
        split(SplitExecution::Serial),
        split(SplitExecution::Concurrent),
    ] {
        let fault = Arc::new(AtomicBool::new(false));
        let hooks = Hooks {
            primary_read: Some(Arc::new({
                let fault = fault.clone();
                move || {
                    if fault.swap(false, Ordering::AcqRel) {
                        return Err(ExecutionError::generic(
                            "borrowed-prefix readback interrupted",
                        ));
                    }
                    Ok(())
                }
            })),
            ..Hooks::default()
        };
        let mut candidate = fixture.mixed(placement, hooks);
        let mut state = candidate.new_state(1, 8).unwrap();
        let mut expected = ordinary.new_state(1, 8).unwrap();
        let cancel = AtomicBool::new(false);
        let before = observations::counts();
        let reference = ordinary.prefill(&mut expected, &IDS, fixture.schedule).unwrap();
        let traced = observations::counts();
        assert_eq!(traced.0 - before.0, IDS.len());
        assert_eq!(traced.1 - before.1, IDS.len() * (fixture.schedule.executed + 2));
        let row = candidate.prefill(&mut state, &IDS, &cancel).unwrap().unwrap();
        close(&row, &values(&reference.last().unwrap().logits));
        assert_eq!(observations::counts(), traced);
        assert_state(&state.inner, &expected);
        let retained =
            state.inner.tokens().iter().map(|token| token.lead.origin()).collect::<Vec<_>>();
        assert_eq!(
            retained.iter().map(|origin| origin.tag.position).collect::<Vec<_>>(),
            [1, 2, 3]
        );

        fault.store(true, Ordering::Release);
        assert!(matches!(
            candidate.step(&mut state, 2, true, &cancel),
            Err(OffloadError::Transfer(_))
        ));
        assert_eq!(observations::counts(), traced);
        assert_state(&state.inner, &expected);
        assert!(
            state
                .inner
                .tokens()
                .iter()
                .zip(&retained)
                .all(|(token, origin)| token.lead.origin().matches(origin))
        );

        let reference = ordinary.step(&mut expected, 2, fixture.schedule).unwrap();
        let before_retry = observations::counts();
        let retry = candidate.step(&mut state, 2, true, &cancel).unwrap().unwrap();
        close(&retry, &values(&reference.logits));
        assert_eq!(observations::counts(), before_retry);
        assert_state(&state.inner, &expected);
        assert_eq!(state.inner.tokens().front().unwrap().lead.tag.position, 2);
        assert!(
            state
                .inner
                .tokens()
                .iter()
                .take(2)
                .zip(&retained[1..])
                .all(|(token, origin)| token.lead.origin().matches(origin))
        );
    }
}
