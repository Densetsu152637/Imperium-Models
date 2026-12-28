use std::num::NonZeroUsize;

use burn::tensor::Device;

use crate::draft::decode::propose;
use crate::draft::{DecodePath, DecodeWork, Drafting, Inference, decode};
use crate::looped::MiddleWeights;
use crate::verification::{Control, End, Sampling, Slot};

use super::fixture::{
    A, B, C, EOS, FULL, NEGATIVE, PARTIAL, PROMPT, ZERO, all, changing_masks, head, mask, model,
    options, request, same_slots, serial, target,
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
    let only_a = mask(&[A]);
    let only_c = mask(&[C]);
    let only_b = mask(&[B]);
    let only_negative = mask(&[NEGATIVE]);
    let run = |first: &[bool], second: &[bool]| {
        let mut seen = Vec::new();
        let ids = propose(
            &head,
            hidden,
            [first, second].into_iter(),
            None,
            &mut DecodeWork::default(),
            |row, id| seen.push((id, row.iter().map(|value| value.to_bits()).collect::<Vec<_>>())),
        )
        .unwrap();
        (ids, seen)
    };
    let (left, left_rows) = run(&first, &only_b);
    let (right, right_rows) = run(&first, &only_negative);
    assert_eq!(left, [A, B]);
    assert_eq!(right, [A, NEGATIVE]);
    assert!(same_early_rows(&left_rows, &right_rows, 1));

    // Both A and C are legal at the first position. The planted shortcut changes
    // the first choice only when it sees the second mask.
    let mut leaked = right_rows;
    leaked[0].0 = C;
    assert!(first[leaked[0].0]);
    assert!(!same_early_rows(&left_rows, &leaked, 1));

    let (via_a, a_rows) = run(&only_a, &first);
    let (via_c, c_rows) = run(&only_c, &first);
    assert_eq!((via_a[0], via_c[0]), (A, C));
    assert_eq!(a_rows[0].1, c_rows[0].1);
    assert_ne!(a_rows[1].1, c_rows[1].1, "the real loop must feed the selected prior ID");
}

fn same_early_rows(a: &[(usize, Vec<u32>)], b: &[(usize, Vec<u32>)], count: usize) -> bool {
    matches!((a.get(..count), b.get(..count)), (Some(left), Some(right)) if left == right)
}

#[test]
fn corrected_prefix_discards_a_legal_stale_suffix_and_restarts_from_the_target() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let head = head(&device, PARTIAL);
    let control = || {
        let mut control = Control::new(all(), None, Some(4));
        for (position, legal) in [(1, [A, C]), (2, [B, C]), (3, [A, B])] {
            control.set_mask(position, mask(&legal)).unwrap();
        }
        control
    };
    let request = request(Sampling::Greedy);
    let mut slot = Slot::new(target, request, Some(control()), &PROMPT).unwrap();
    let mut reference = Slot::new(target, request, Some(control()), &PROMPT).unwrap();
    let mut mode = Inference::Greedy(Drafting::new(&head, 3, NonZeroUsize::MIN).unwrap());
    let mut work = DecodeWork::default();
    let checked = decode(&mut slot, &mut mode, options(3, false), &mut work).unwrap();
    assert_eq!(checked.proposals, [A, C, A]);
    assert_eq!(checked.batch.tokens, [A, B]);
    assert_eq!(checked.batch.accepted, 1);
    assert_eq!(work.verification.examined, 2);
    for id in [A, B] {
        assert_eq!(serial(&mut reference, 1).tokens, [id]);
    }
    same_slots(&slot, &reference);
    assert!(slot.prefix().legal[A]);
    let next = decode(&mut slot, &mut mode, options(1, false), &mut work).unwrap();
    assert_eq!(next.batch.tokens, [B]);
    assert_ne!(next.batch.tokens[0], checked.proposals[2]);
    assert_eq!(serial(&mut reference, 1).tokens, [B]);
    same_slots(&slot, &reference);
}
