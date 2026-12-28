use std::num::NonZeroUsize;

use burn::tensor::Device;

use crate::draft::{DecodePath, DecodeWork, Drafting, Inference, decode};
use crate::looped::MiddleWeights;
use crate::verification::{Control, RandomStream, Sampling, Slot};

use super::fixture::{
    A, B, FULL, NEGATIVE, PROMPT, head, mask, model, options, request, same_slots, serial, target,
};

const DRAWS: u64 = 192;

fn distribution(ids: &[usize], p_a: f64) -> bool {
    !ids.is_empty()
        && ids.iter().all(|&id| id == A || id == B)
        && ((ids.iter().filter(|&&id| id == A).count() as f64 / ids.len() as f64) - p_a).abs() < 0.1
}

#[test]
fn sampled_fallback_preserves_rng_draws_target_mass_and_zero_support() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let target = target(&model);
    let head = head(&device, FULL);
    let mut observed = Vec::new();
    let mut p_a = 0.;
    let mut work = DecodeWork::default();
    for seed in 0..DRAWS {
        let initial = RandomStream { seed, counter: 0 };
        let request = request(Sampling::Serial(initial));
        let control = || Control::new(mask(&[A, B]), None, Some(2));
        let mut reference = Slot::new(target, request, Some(control()), &PROMPT).unwrap();
        let mut candidate = Slot::new(target, request, Some(control()), &PROMPT).unwrap();
        let row = reference.next_logits();
        p_a = 1. / (1. + f64::from(row[B] - row[A]).exp());

        // A cancelled staged draw ignores even an out-of-range proposal.
        if seed == 7 {
            let branch = candidate.begin(&candidate.revision()).unwrap();
            let staged = candidate
                .verify_metered(&branch, &[usize::MAX], options(4, true), &mut work.verification)
                .unwrap();
            assert_eq!(staged.tokens.len(), 1);
            candidate.cancel(&branch).unwrap();
            assert_eq!(candidate.sampling(), Sampling::Serial(initial));
            same_slots(&candidate, &reference);
        }
        let mut enabled = Inference::Greedy(Drafting::new(&head, 4, NonZeroUsize::MIN).unwrap());
        let published = decode(&mut candidate, &mut enabled, options(4, true), &mut work).unwrap();
        assert_eq!(published.path, DecodePath::SampledSerial);
        assert_eq!(published.batch.tokens, serial(&mut reference, 1).tokens);
        assert_eq!(published.batch.accepted, 0);
        assert_eq!(candidate.sampling(), Sampling::Serial(RandomStream { seed, counter: 1 }));
        observed.push(published.batch.tokens[0]);
    }
    assert!((0.3..0.6).contains(&p_a));
    assert!(distribution(&observed, p_a));
    assert!(!distribution(&vec![B; DRAWS as usize], p_a), "a greedy shortcut must fail");
    observed[0] = NEGATIVE;
    assert!(!distribution(&observed, p_a), "one out-of-support ID must fail");
    assert_eq!(work.head_scores, 0);
    assert_eq!(work.head_transitions, 0);
    assert_eq!(work.verification.examined, 0);
    assert_eq!(work.verification.target.attempted, DRAWS as usize + 1);
    assert_eq!(work.committed, DRAWS as usize);
}

#[test]
fn interleaved_sampled_requests_keep_distinct_stream_positions() {
    let device = Device::flex();
    let model = model(&device, MiddleWeights::Shared);
    let head = head(&device, FULL);
    let target = target(&model);
    let slot = |seed| {
        let rng = RandomStream { seed, counter: 11 };
        let mut request = request(Sampling::Serial(rng));
        request.id = seed;
        let mut control = Control::new(mask(&[A, B]), None, Some(4));
        control.set_mask(2, mask(&[NEGATIVE])).unwrap();
        Slot::new(target, request, Some(control), &PROMPT).unwrap()
    };
    let (mut a, mut b) = (slot(2), slot(3));
    let (mut expected_a, mut expected_b) = (slot(2), slot(3));
    let reference_a = (0..3).map(|_| serial(&mut expected_a, 1).tokens).collect::<Vec<_>>();
    let reference_b = (0..3).map(|_| serial(&mut expected_b, 1).tokens).collect::<Vec<_>>();
    let mut a_mode = Inference::Greedy(Drafting::new(&head, 4, NonZeroUsize::MIN).unwrap());
    let mut b_mode = Inference::Greedy(Drafting::new(&head, 4, NonZeroUsize::MIN).unwrap());
    let mut work = DecodeWork::default();
    for (want_a, want_b) in reference_a.into_iter().zip(reference_b) {
        assert_eq!(
            decode(&mut b, &mut b_mode, options(4, true), &mut work).unwrap().batch.tokens,
            want_b
        );
        assert_eq!(
            decode(&mut a, &mut a_mode, options(4, true), &mut work).unwrap().batch.tokens,
            want_a
        );
    }
    same_slots(&a, &expected_a);
    same_slots(&b, &expected_b);
    assert_eq!(work.head_scores, 0);
    assert_eq!(work.verification.examined, 0);
    assert_eq!(work.committed, 6);
    assert_eq!(work.verification.target.completed, 6);
}
