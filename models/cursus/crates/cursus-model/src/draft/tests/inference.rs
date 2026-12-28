use std::num::NonZeroUsize;

use burn::tensor::{Device, Tensor, TensorData};

use crate::draft::decode::propose;
use crate::draft::{DecodePath, DecodeWork, Drafting, Inference, decode};
use crate::looped::MiddleWeights;
use crate::verification::{Control, End, Sampling, Slot};

use super::fixture::{
    A, B, C, EOS, FULL, NEGATIVE, PARTIAL, PROMPT, ZERO, all, changing_masks, head, mask, model,
    options, request, same_slots, serial, target, values,
};

#[test]
fn real_head_full_partial_and_zero_proposals_match_each_serial_prefix() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let request = request(Sampling::Greedy);
    for (rank, accepted, expected) in
        [(FULL, 3, &[A, B, EOS][..]), (PARTIAL, 1, &[A, B][..]), (ZERO, 0, &[A][..])]
    {
        let head = head(&device, rank);
        let mut inference = Inference::Greedy(Drafting::new(&head, 4, NonZeroUsize::MIN).unwrap());
        let mut candidate = Slot::new(target, request, Some(changing_masks()), &PROMPT).unwrap();
        let mut reference = Slot::new(target, request, Some(changing_masks()), &PROMPT).unwrap();
        assert_eq!(reference.next_logits()[A], reference.next_logits()[C]);
        let mut work = DecodeWork::default();
        let published =
            decode(&mut candidate, &mut inference, options(4, false), &mut work).unwrap();
        assert_eq!(published.path, DecodePath::GreedyDraft);
        assert_eq!(published.batch.tokens, expected);
        assert_eq!(published.batch.accepted, accepted);
        assert_eq!(published.batch.corrected, accepted != 3);
        assert_eq!(published.batch.end, if accepted == 3 { End::Eos } else { End::Rejection });
        for &id in expected {
            assert_eq!(serial(&mut reference, 1).tokens, [id]);
        }
        same_slots(&candidate, &reference);
        assert_eq!(work.head_starts, 1);
        assert_eq!(work.head_scores, 3);
        assert_eq!(work.head_transitions, 2);
        assert_eq!(work.proposed, 3);
        assert_eq!(work.verification.examined, expected.len());
        assert_eq!(work.verification.target.attempted, expected.len());
        assert_eq!(work.verification.target.completed, expected.len());
        assert_eq!(work.verification.target.block_tokens, 4 * expected.len());
        assert_eq!(work.accepted, accepted);
        assert_eq!(work.committed, expected.len());
        while reference.prefix().terminal.is_none() {
            let continuation =
                decode(&mut candidate, &mut inference, options(1, false), &mut work).unwrap();
            assert_eq!(continuation.batch.tokens, serial(&mut reference, 1).tokens);
            same_slots(&candidate, &reference);
        }
        assert_eq!(work.committed, 3);
    }
}

#[test]
fn request_bounds_eos_and_bonus_stop_draft_work_early() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let mut request = request(Sampling::Greedy);
    request.draft_limit = 2;
    let head = head(&device, FULL);
    let mut inference = Inference::Greedy(Drafting::new(&head, 4, NonZeroUsize::MIN).unwrap());
    let mut slot = Slot::new(target, request, Some(changing_masks()), &PROMPT).unwrap();
    let mut work = DecodeWork::default();
    let empty = decode(&mut slot, &mut inference, options(0, true), &mut work).unwrap();
    assert!(empty.batch.tokens.is_empty());
    assert_eq!(empty.batch.end, End::Budget);
    assert_eq!(work.head_scores, 0);
    let bonus = decode(&mut slot, &mut inference, options(3, true), &mut work).unwrap();
    assert_eq!(bonus.batch.tokens, [A, B, EOS]);
    assert!(bonus.batch.bonus);
    assert_eq!(bonus.batch.end, End::Eos);
    assert_eq!(work.head_scores, 2);
    assert_eq!(work.head_transitions, 1);
    assert_eq!(work.verification.target.attempted, 3);
    assert_eq!(work.bonuses, 1);
    let eos = decode(&mut slot, &mut inference, options(12, true), &mut work).unwrap();
    assert_eq!(eos.batch.end, End::Eos);
    assert!(eos.batch.tokens.is_empty());
    assert_eq!(work.head_scores, 2);
    assert_eq!(work.verification.target.attempted, 3);
}

#[test]
fn recurring_rejections_and_invalid_head_fall_back_to_the_same_target() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let request = request(Sampling::Greedy);
    let repeated = || Control::new(mask(&[A, C]), None, Some(5));
    let head = head(&device, ZERO);
    let mut inference =
        Inference::Greedy(Drafting::new(&head, 3, NonZeroUsize::new(2).unwrap()).unwrap());
    let mut candidate = Slot::new(target, request, Some(repeated()), &PROMPT).unwrap();
    let mut reference = Slot::new(target, request, Some(repeated()), &PROMPT).unwrap();
    let mut work = DecodeWork::default();
    for index in 0..4 {
        let result = decode(&mut candidate, &mut inference, options(4, true), &mut work).unwrap();
        assert_eq!(result.batch.tokens, serial(&mut reference, 1).tokens);
        assert_eq!(result.batch.tokens, [A]);
        assert_eq!(result.batch.corrected, index < 2);
        assert_eq!(
            result.path,
            if index < 2 { DecodePath::GreedyDraft } else { DecodePath::RejectionSerial }
        );
        same_slots(&candidate, &reference);
    }
    assert_eq!((work.head_starts, work.head_scores, work.verification.examined), (2, 6, 2));
    assert_eq!(work.verification.target.attempted, 4);

    let broken = super::fixture::head(&device, [f32::NAN; super::fixture::VOCAB]);
    let mut candidate = Slot::new(target, request, Some(repeated()), &PROMPT).unwrap();
    let mut reference = Slot::new(target, request, Some(repeated()), &PROMPT).unwrap();
    let mut inference = Inference::Greedy(Drafting::new(&broken, 3, NonZeroUsize::MIN).unwrap());
    let mut work = DecodeWork::default();
    let result = decode(&mut candidate, &mut inference, options(4, true), &mut work).unwrap();
    assert_eq!(result.path, DecodePath::InvalidHeadSerial);
    assert_eq!(result.batch.tokens, serial(&mut reference, 1).tokens);
    assert_eq!((work.head_scores, work.invalid_head, work.proposed, work.committed), (1, 1, 0, 1));
    same_slots(&candidate, &reference);
}

#[test]
fn head_reads_current_mask_only_and_later_scores_depend_on_prior_proposal() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let slot = Slot::new(
        target,
        request(Sampling::Greedy),
        Some(Control::new(all(), None, None)),
        &PROMPT,
    )
    .unwrap();
    let hidden = slot.prefix().hidden;
    let head = head(&device, FULL);
    let first = mask(&[A, C]);
    let only_b = mask(&[B]);
    let only_negative = mask(&[NEGATIVE]);
    let run = |second: &[bool]| {
        propose(
            &head,
            hidden,
            [first.as_ref(), second].into_iter(),
            None,
            &mut DecodeWork::default(),
        )
        .unwrap()
    };
    assert_eq!(run(&only_b), [A, B]);
    assert_eq!(run(&only_negative), [A, NEGATIVE]);
    let leaked = |future: usize| [future, future];
    assert_ne!(
        leaked(B)[0],
        leaked(NEGATIVE)[0],
        "a gold-dependent first score violates this gate"
    );

    let start = head.start(hidden.clone());
    let id = |id: usize| Tensor::from_data(TensorData::new(vec![id as i32], [1, 1]), &device);
    let after_a = head.advance(start.clone(), id(A));
    let after_c = head.advance(start, id(C));
    assert_ne!(values(&head.logits(after_a)), values(&head.logits(after_c)));
}
