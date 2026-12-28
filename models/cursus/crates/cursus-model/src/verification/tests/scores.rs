use super::super::{Error, RandomStream, Sampling, ScoreKind, Scores};
use super::oracle_id;

#[test]
fn logit_ranking_masks_and_normalization_match_independent_expected_values() {
    let logits = [1_000.0, 1_000.0, 999.0, 1_005.0];
    let legal = [true, true, true, false];
    let row = Scores::new(&logits, ScoreKind::Logits, &legal).unwrap();
    let log_mass = (2.0 + (-1.0_f64).exp()).ln();
    let expected = [-log_mass, -log_mass, -1.0 - log_mass];
    assert_eq!(row.greedy(), oracle_id(&logits, &legal));
    assert_eq!(row.greedy(), 0);
    let actual = row.log_probabilities();
    for (&got, want) in actual.iter().zip(expected) {
        assert!((got - want).abs() < 1e-13);
    }
    assert_eq!(actual[3], f64::NEG_INFINITY);
    assert!((actual.iter().map(|log_p| log_p.exp()).sum::<f64>() - 1.0).abs() < 1e-13);
    assert_eq!(Scores::new(&[-0.0, 0.0], ScoreKind::Logits, &[true, true]).unwrap().greedy(), 0);
    let wide = Scores::new(&[f32::MAX, f32::MAX, f32::MIN], ScoreKind::Logits, &[true; 3]).unwrap();
    assert_eq!(wide.log_probabilities()[0], -2.0_f64.ln());
    assert_eq!(wide.sample(0.999_999_999).unwrap(), 1);
}

#[test]
fn finite_bf16_row_can_keep_a_greedy_winner_and_fail_the_log_mass_gate() {
    let rounded = -5.53125_f32;
    assert_eq!(rounded.to_bits() & 0x0000_ffff, 0);
    let row = [rounded; 256];
    let legal = [true; 256];
    let unnormalized = Scores::new(&row, ScoreKind::Logits, &legal).unwrap();
    let expected = f64::from(rounded) + 256.0_f64.ln();
    assert_eq!(unnormalized.greedy(), 0);
    assert!((unnormalized.log_mass() - expected).abs() < 1e-13);
    let refused = Scores::new(&row, ScoreKind::LogProbabilities, &legal);
    assert!(matches!(refused, Err(Error::LogMass(mass)) if (mass - expected).abs() < 1e-13));
    let centered = [-256.0_f32.ln(); 256];
    let normalized = Scores::new(&centered, ScoreKind::LogProbabilities, &legal).unwrap();
    assert_eq!(normalized.greedy(), 0);
    assert!(normalized.log_mass().abs() < 1e-6);
}

#[test]
fn bad_shapes_nonfinite_scores_empty_sets_and_bad_draws_are_explicit() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            Scores::new(&[1.0, value], ScoreKind::Logits, &[true, false]),
            Err(Error::ScoreRow)
        ));
    }
    assert!(matches!(Scores::new(&[], ScoreKind::Logits, &[]), Err(Error::ScoreRow)));
    assert!(matches!(Scores::new(&[1.0], ScoreKind::Logits, &[true, false]), Err(Error::ScoreRow)));
    assert!(matches!(Scores::new(&[1.0], ScoreKind::Logits, &[false]), Err(Error::NoLegalToken)));
    let one = Scores::new(&[0.0], ScoreKind::Logits, &[true]).unwrap();
    for draw in [f64::NAN, f64::NEG_INFINITY, -0.25, 1.0] {
        assert!(matches!(one.sample(draw), Err(Error::Draw)));
    }
}

#[test]
fn equal_serial_cdf_intervals_respect_exact_boundaries_and_mask_order() {
    let row = Scores::new(
        &[7.0, 7.0, 200.0, 7.0, 7.0],
        ScoreKind::Logits,
        &[true, true, false, true, true],
    )
    .unwrap();
    let below = f64::from_bits(0.25_f64.to_bits() - 1);
    for (draw, expected) in [(0.0, 0), (below, 0), (0.25, 1), (0.5, 3), (0.75, 4)] {
        assert_eq!(row.sample(draw).unwrap(), expected);
    }
}

#[test]
fn unequal_serial_cdf_and_prespecified_frequencies_include_nonmaximal_support() {
    const DRAWS: usize = 16_384;
    const MAX_ERROR: f64 = 0.02;
    let row = Scores::new(&[0.0, 1.0, 100.0], ScoreKind::Logits, &[true, true, false]).unwrap();
    let cutoff = 1.0 / (1.0 + std::f64::consts::E);
    let gap = 1e-12; // Larger than the rounding difference between equivalent f64 formulas.
    let probabilities = row.log_probabilities();
    assert_eq!(row.greedy(), 1);
    assert!((probabilities[0].exp() - cutoff).abs() < gap);
    assert!((probabilities[1].exp() - (1.0 - cutoff)).abs() < gap);
    assert_eq!(probabilities[2], f64::NEG_INFINITY);
    for (draw, id) in [(0.0, 0), (cutoff - gap, 0), (cutoff + gap, 1), (1.0 - gap, 1)] {
        assert_eq!(row.sample(draw).unwrap(), id);
    }

    let mut stream = Sampling::Serial(RandomStream { seed: 481, counter: 0 });
    let mut counts = [0; 3];
    for _ in 0..DRAWS {
        counts[stream.choose(&row).unwrap()] += 1;
    }
    assert_eq!(counts[2], 0);
    for (count, expected) in counts.into_iter().zip([cutoff, 1.0 - cutoff]) {
        assert!((f64::from(count) / DRAWS as f64 - expected).abs() <= MAX_ERROR, "{counts:?}");
    }
}
