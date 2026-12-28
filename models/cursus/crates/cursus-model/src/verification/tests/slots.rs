use burn::tensor::Device;

use crate::looped::{Depth, LoopError, MiddleWeights, Schedule};

use super::super::{Batch, DecoderState, End, Error, RandomStream, Sampling, Slot, Target};
use super::{
    PROMPT, greedy_control, loop_config, model, only, options, oracle_id, request, same_token,
    values,
};
use crate::verification::Control;

#[test]
fn legal_boundaries_eos_partial_tails_and_stale_suffix_preempt_target_work() {
    let device = Device::flex();
    let model = model(loop_config(), &device);
    let vocab = model.config().vocab;
    let make_slot = |limit, boundary, eos| {
        let mut control = Control::new(only(vocab, 3), eos, boundary);
        if limit > 4 && boundary.is_none_or(|stop| stop > 4) {
            control.set_mask(4, only(vocab, 7)).unwrap();
        }
        Slot::new(
            Target::Loop { model: &model, schedule: model.config().full_schedule() },
            request(limit),
            Some(control),
            &PROMPT,
        )
        .unwrap()
    };
    let mut eos = make_slot(12, None, Some(7));
    let branch = eos.begin(&eos.revision()).unwrap();
    let output = eos.verify(&branch, &[3, 7, usize::MAX], options(4, true)).unwrap();
    assert_eq!(
        output,
        Batch { tokens: vec![3, 7], accepted: 2, corrected: false, bonus: false, end: End::Eos }
    );
    assert_eq!(eos.pending(&branch).unwrap().terminal, Some(End::Eos));
    assert_eq!(eos.state().position(), 3);
    assert_eq!(eos.commit(&branch).unwrap(), [output]);
    assert_eq!(eos.state().position(), 5);
    let handle = eos.begin(&eos.revision()).unwrap();
    assert_eq!(eos.serial(&handle, 1).unwrap().end, End::Eos);

    for (proposal, bonus, expected_correction, expected_bonus) in
        [(&[3, 4, usize::MAX][..], false, true, false), (&[3][..], true, false, true)]
    {
        let mut slot = make_slot(12, None, Some(7));
        let branch = slot.begin(&slot.revision()).unwrap();
        let result = slot.verify(&branch, proposal, options(4, bonus)).unwrap();
        assert_eq!(result.tokens, [3, 7]);
        assert_eq!(result.end, End::Eos);
        assert_eq!(result.corrected, expected_correction);
        assert_eq!(result.bonus, expected_bonus);
        slot.commit(&branch).unwrap();
        assert_eq!(slot.state().position(), 5);
    }

    for (limit, boundary) in [(4, None), (12, Some(4))] {
        let mut slot = make_slot(limit, boundary, None);
        let branch = slot.begin(&slot.revision()).unwrap();
        let result = slot.verify(&branch, &[3], options(2, true)).unwrap();
        assert_eq!(result.tokens, [3]);
        assert_eq!(result.end, End::Boundary);
        assert!(!result.bonus);
    }

    let mut slot = make_slot(12, None, None);
    for (draft, budget, expected, end) in [
        (&[3, usize::MAX][..], 1, &[3][..], End::Budget),
        (&[2, usize::MAX][..], 3, &[3][..], End::Rejection),
        (&[3, usize::MAX][..], 0, &[][..], End::Budget),
        (&[][..], 3, &[][..], End::Exhausted),
    ] {
        let branch = slot.begin(&slot.revision()).unwrap();
        let result = slot.verify(&branch, draft, options(budget, true)).unwrap();
        assert_eq!(result.tokens, expected);
        assert_eq!(result.end, end);
        slot.cancel(&branch).unwrap();
    }
    let branch = slot.begin(&slot.revision()).unwrap();
    let result = slot.verify(&branch, &[3], options(2, true)).unwrap();
    assert_eq!((result.tokens, result.accepted, result.bonus), (vec![3, 7], 1, true));
}

#[test]
fn malformed_draft_control_and_staging_errors_fail_closed() {
    let device = Device::flex();
    let model = model(loop_config(), &device);
    let vocab = model.config().vocab;
    let target = || Target::Loop { model: &model, schedule: model.config().full_schedule() };
    assert!(matches!(Slot::new(target(), request(12), None, &PROMPT), Err(Error::MissingControl)));
    let empty = Control::new(vec![false; vocab].into_boxed_slice(), None, None);
    assert!(matches!(
        Slot::new(target(), request(12), Some(empty), &PROMPT),
        Err(Error::NoLegalToken)
    ));
    let mut malformed = greedy_control(vocab);
    assert!(matches!(
        malformed.set_mask(3, vec![false; vocab].into_boxed_slice()),
        Err(Error::NoLegalToken)
    ));
    assert!(matches!(malformed.set_mask(3, only(vocab - 1, 0)), Err(Error::Bounds)));
    malformed.set_mask(2, only(vocab, 3)).unwrap();
    assert!(matches!(
        Slot::new(target(), request(12), Some(malformed), &PROMPT),
        Err(Error::Bounds)
    ));

    let mut slot = Slot::new(target(), request(12), Some(greedy_control(vocab)), &PROMPT).unwrap();
    for draft in [vec![usize::MAX], vec![0; 5]] {
        let branch = slot.begin(&slot.revision()).unwrap();
        assert!(matches!(slot.commit(&branch), Err(Error::Phase)));
        assert!(matches!(slot.begin_child(&branch), Err(Error::Phase)));
        assert!(matches!(
            slot.verify(&branch, &draft, options(8, true)),
            Err(Error::Bounds | Error::Token(_))
        ));
        assert!(matches!(slot.commit(&branch), Err(Error::Stale)));
        assert_eq!(slot.state().position(), PROMPT.len());
    }
    // An error after an accepted token also abandons all branch changes.
    let valid = oracle_id(slot.next_logits(), slot.prefix().legal);
    let branch = slot.begin(&slot.revision()).unwrap();
    assert!(matches!(
        slot.verify(&branch, &[valid, vocab], options(2, false)),
        Err(Error::Token(_))
    ));
    assert_eq!(slot.state().position(), PROMPT.len());
    assert!(matches!(slot.pending(&branch), Err(Error::Stale)));
}

#[test]
fn publish_cancel_nested_reuse_and_foreign_handles_preserve_slot_isolation() {
    let device = Device::flex();
    let model = model(loop_config(), &device);
    let vocab = model.config().vocab;
    let make_slot = || {
        Slot::new(
            Target::Loop { model: &model, schedule: model.config().full_schedule() },
            request(12),
            Some(greedy_control(vocab)),
            &PROMPT,
        )
        .unwrap()
    };
    let mut slot = make_slot();
    let mut neighbor = make_slot();
    let revision = slot.revision();
    let parent = slot.begin(&revision).unwrap();
    assert!(matches!(slot.begin(&revision), Err(Error::Occupied)));
    assert!(matches!(neighbor.begin(&revision), Err(Error::Stale)));
    assert!(matches!(neighbor.commit(&parent), Err(Error::Stale)));
    let first = slot.serial(&parent, 1).unwrap();
    let child = slot.begin_child(&parent).unwrap();
    assert!(matches!(slot.begin_child(&parent), Err(Error::Occupied)));
    let second = slot.serial(&child, 1).unwrap();
    let merged = slot.commit_child(&child).unwrap();
    assert!(matches!(slot.cancel(&parent), Err(Error::Stale)));
    assert!(matches!(slot.commit_child(&child), Err(Error::Stale)));
    assert_eq!(slot.state().position(), 3);
    assert_eq!(slot.commit(&merged).unwrap(), [first, second]);
    assert!(matches!(slot.begin(&revision), Err(Error::Stale)));
    assert_eq!(slot.state().position(), 5);
    assert_eq!(neighbor.state().position(), 3);

    let revision = slot.revision();
    let parent = slot.begin(&revision).unwrap();
    slot.serial(&parent, 1).unwrap();
    let child = slot.begin_child(&parent).unwrap();
    slot.serial(&child, 1).unwrap();
    slot.commit(&parent).unwrap();
    assert!(matches!(slot.commit_child(&child), Err(Error::Stale)));
    assert_eq!(slot.state().position(), 6);

    let revision = slot.revision();
    let parent = slot.begin(&revision).unwrap();
    slot.serial(&parent, 1).unwrap();
    let child = slot.begin_child(&parent).unwrap();
    slot.cancel(&parent).unwrap();
    assert!(matches!(slot.serial(&child, 1), Err(Error::Stale)));
    let stale = slot.begin(&revision).unwrap();
    slot.reset(&revision, request(12), Some(greedy_control(vocab)), &PROMPT).unwrap();
    assert!(matches!(slot.begin(&revision), Err(Error::Stale)));
    assert!(matches!(slot.commit(&stale), Err(Error::Stale)));
    assert_eq!(slot.request(), neighbor.request());
    assert_eq!(slot.next_logits(), neighbor.next_logits());
}

#[test]
fn invalid_rollback_and_foreign_configuration_are_refused_even_with_equal_tokens() {
    let device = Device::flex();
    let cfg = loop_config();
    let model_a = model(cfg.clone(), &device);
    let like_shape = model(crate::looped::LoopConfig { rope_scale: 2.0, ..cfg.clone() }, &device);
    let mut shared = model_a.new_state(71, 12).unwrap();
    let schedule = Schedule { readout: 2, executed: 3 };
    model_a.prefill(&mut shared, &PROMPT, schedule).unwrap();
    let saved = shared.snapshot();
    let mut rolled = shared.fork();
    for id in [8, 2, 3] {
        model_a.step(&mut rolled, id, schedule).unwrap();
    }
    assert_eq!(rolled.tokens().front().unwrap().lead.tag.position, 3);
    let before = rolled.snapshot();
    let mut corrupt = saved.clone();
    *corrupt.middle_depth_tag_mut(2, 1).unwrap() = Depth::Middle(2);
    assert!(matches!(rolled.restore(&corrupt), Err(LoopError::CacheRows(2))));
    assert!(matches!(rolled.restore(&saved.clone().position_only()), Err(LoopError::PositionOnly)));
    for (got, want) in rolled.tokens().iter().zip(before.tokens().unwrap()) {
        same_token(got, want);
    }
    rolled.restore(&saved).unwrap();
    for (got, want) in rolled.tokens().iter().zip(shared.tokens()) {
        same_token(got, want);
    }
    assert!(matches!(like_shape.step(&mut rolled, 2, schedule), Err(LoopError::ForeignState)));

    // Identical forced token IDs can hide a genuinely different retained projection.
    let mut wrong = model_a.new_state(71, 12).unwrap();
    model_a.prefill(&mut wrong, &PROMPT, Schedule { readout: 1, executed: 1 }).unwrap();
    assert_eq!(wrong.position(), rolled.position());
    assert_ne!(wrong.tokens()[0].tail.tag.depth, rolled.tokens()[0].tail.tag.depth);
    assert!(matches!(rolled.restore(&wrong.snapshot()), Err(LoopError::ForeignState)));

    // Two real branches consume the same subsequent token after different prefixes.
    // The prior projection has the same tag and schedule, but a different payload.
    let mut alternate = rolled.fork();
    model_a.step(&mut rolled, 4, schedule).unwrap();
    model_a.step(&mut alternate, 5, schedule).unwrap();
    for state in [&mut rolled, &mut alternate] {
        model_a.step(state, 3, schedule).unwrap();
    }
    let expected = &rolled.tokens()[1].lead;
    let drift = &alternate.tokens()[1].lead;
    assert_eq!(expected.tag, drift.tag);
    assert_ne!(values(&expected.value), values(&drift.value));

    let untied =
        model(crate::looped::LoopConfig { middle_weights: MiddleWeights::Untied, ..cfg }, &device);
    let invalid = Target::Loop { model: &untied, schedule: Schedule { readout: 1, executed: 2 } };
    assert!(matches!(
        Slot::new(invalid, request(12), Some(greedy_control(17)), &PROMPT),
        Err(Error::Loop(LoopError::Schedule(_)))
    ));
}

#[test]
fn sampled_proposals_fall_back_and_only_committed_draws_advance_the_request_stream() {
    let device = Device::flex();
    let model = model(loop_config(), &device);
    let vocab = model.config().vocab;
    let mut sampled = request(12);
    sampled.sampling = Sampling::Serial(RandomStream { seed: 92, counter: u32::MAX });
    let make = || {
        Slot::new(
            Target::Loop { model: &model, schedule: model.config().full_schedule() },
            sampled,
            Some(Control::new(only(vocab, 3), None, None)),
            &PROMPT,
        )
        .unwrap()
    };
    let mut slot = make();
    let mut serial = make();
    let branch = slot.begin(&slot.revision()).unwrap();
    let proposal = slot.verify(&branch, &[4, 5, 6], options(4, true)).unwrap();
    assert_eq!(
        proposal,
        Batch { tokens: vec![3], accepted: 0, corrected: false, bonus: false, end: End::Serial }
    );
    assert_eq!(slot.sampling(), sampled.sampling);
    slot.cancel(&branch).unwrap();

    let branch = slot.begin(&slot.revision()).unwrap();
    let baseline = serial.begin(&serial.revision()).unwrap();
    assert_eq!(slot.verify(&branch, &[4, 5, 6], options(4, true)).unwrap(), proposal);
    assert_eq!(serial.serial(&baseline, 1).unwrap(), proposal);
    slot.commit(&branch).unwrap();
    assert_eq!(serial.sampling(), sampled.sampling);
    serial.commit(&baseline).unwrap();
    assert_eq!(slot.sampling(), Sampling::Serial(RandomStream { seed: 92, counter: 0 }));
    assert_eq!(slot.sampling(), serial.sampling());
    assert_eq!(slot.next_logits(), serial.next_logits());
    let (DecoderState::Loop(got), DecoderState::Loop(want)) = (slot.state(), serial.state()) else {
        panic!("expected real loop state");
    };
    for (got, want) in got.tokens().iter().zip(want.tokens()) {
        same_token(got, want);
    }
    let revision = slot.revision();
    slot.reset(&revision, sampled, Some(Control::new(only(vocab, 3), None, None)), &PROMPT)
        .unwrap();
    assert_eq!(slot.sampling(), sampled.sampling);
}
