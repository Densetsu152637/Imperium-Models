//! Deterministic fixture for the two distinct comparator matches.

use burn::tensor::{Bool, Device, Tensor, TensorData};
use ncm_model::halting::{Decision, DecisionRule, HaltingArm, HaltingMode, PredictedGains, Route};
use ncm_model::looped::{LoopError, Schedule, SequenceLayout};

use super::fixture::{BOUNDS, D, H, RULE, head, model, policy, prediction, values};

#[derive(Clone, Copy, Debug)]
struct Record {
    depth: Option<usize>,
    lane_macs: [u128; 2],
    matrix_macs: u128,
    gate_macs: u128,
    correct: usize,
}

#[test]
fn equal_matrix_work_and_equal_quality_select_different_fixed_controls() {
    let model = model(None, &Device::flex());
    let run = |mode, depth| {
        let arm = HaltingArm::new(&model, mode).unwrap();
        let mut lanes = [1, 2].map(|request| arm.new_state(request, 1).unwrap());
        let got = arm.prefill_batch(&mut lanes, &[&[0], &[1]]).unwrap();
        let mut lane_macs = [0; 2];
        let mut matrix_macs = 0;
        let mut gate_macs = 0;
        let mut correct = 0;
        // Use the same fixture multiplicities for matrix MACs and correct answers.
        let cases = got.iter().map(|lane| &lane[0]).zip([2, 0]).zip([11, 15]);
        for (index, ((trace, target), copies)) in cases.enumerate() {
            let backbone = model
                .config()
                .work(&[trace.token.schedule], SequenceLayout::Streaming, 4)
                .unwrap();
            assert_eq!(trace.work.block_tokens as u128, backbone.block_tokens);
            let gate = trace.work.gate_affine_macs;
            lane_macs[index] = backbone.forward_macs() + gate;
            matrix_macs += copies as u128 * lane_macs[index];
            gate_macs += copies as u128 * gate;
            correct += copies * usize::from(prediction(&trace.token) == target);
        }
        Record { depth, lane_macs, matrix_macs, gate_macs, correct }
    };

    let adaptive = run(HaltingMode::Adaptive(policy(head([1.0, 0.0], 0.0))), None);
    let fixed = [1, 2, 3].map(|depth| run(HaltingMode::Fixed(depth), Some(depth)));
    let matched_work = fixed
        .iter()
        .filter(|record| record.matrix_macs == adaptive.matrix_macs)
        .max_by_key(|record| record.correct)
        .unwrap();
    let matched_quality = fixed
        .iter()
        .filter(|record| record.correct == adaptive.correct)
        .min_by_key(|record| record.matrix_macs)
        .unwrap();
    assert_eq!(adaptive.lane_macs, [276, 172]);
    assert_eq!(adaptive.matrix_macs, 11 * 276 + 15 * 172);
    assert_eq!(adaptive.correct, 11);
    assert_eq!(adaptive.gate_macs, 26 * 8);
    assert_eq!((matched_work.depth, matched_work.correct), (Some(2), 0));
    assert_eq!(matched_work.lane_macs, [216, 216]);
    assert_eq!(matched_work.matrix_macs, 26 * 216);
    assert_eq!(adaptive.matrix_macs, matched_work.matrix_macs);
    let missing_gate_charge = adaptive.matrix_macs - adaptive.gate_macs;
    assert!(fixed.iter().all(|record| record.matrix_macs != missing_gate_charge));

    assert_eq!((matched_quality.depth, matched_quality.correct), (Some(3), 11));
    assert_eq!(matched_quality.gate_macs, 0);
    assert!(matched_quality.matrix_macs > matched_work.matrix_macs);
}

#[test]
fn masking_an_already_computed_lane_preserves_its_full_work_charge() {
    let device = Device::flex();
    let model = model(None, &device);
    let dense = model.forward(&[1, 0]).unwrap();
    let mask = TensorData::new(vec![true, true, false, false], [1, 2, 2]);
    let late_lane_mask = Tensor::<3, Bool>::from_data(mask, &device);
    let masked_output = dense.activations[H].clone().mask_fill(late_lane_mask, 0.0);
    assert_eq!(&values(&masked_output)[..2], &[0.0, 0.0]);
    assert_eq!(dense.rows.len(), H + 2);
    let config = model.config();
    let actual =
        config.work(&[config.full_schedule(); 2], SequenceLayout::Uncached, 4).unwrap();
    assert_eq!(actual.block_tokens, (dense.rows.len() * 2) as u128);
    assert_eq!(actual.inactive_middle, 0);

    let apparent = [Schedule { readout: D, executed: D }, model.config().full_schedule()];
    assert!(matches!(
        model.config().work(&apparent, SequenceLayout::Uncached, 4),
        Err(LoopError::Schedule(_))
    ));
    let mode = HaltingMode::Adaptive(policy(head([1.0, 0.0], 0.0)));
    let arm = HaltingArm::new(&model, mode).unwrap();
    let mut states = [1, 2].map(|request| arm.new_state(request, 1).unwrap());
    let outputs = arm.prefill_batch(&mut states, &[&[1], &[0]]).unwrap();
    assert_eq!(outputs[0][0].route, Route::Adaptive(Decision::Stop));
    assert_eq!(outputs[1][0].route, Route::Adaptive(Decision::Continue));
    let executed: u128 = outputs.iter().map(|lane| lane[0].work.block_tokens as u128).sum();
    assert_eq!(actual.block_tokens - executed, (H - D) as u128);
}

#[test]
fn gate_comparison_is_strict_and_bad_scores_use_the_admitted_fallback() {
    let tie = PredictedGains { signed: 0.25, repair: 0.5, damage: 0.25, later: 0.0 };
    assert_eq!(RULE.incremental_price(BOUNDS).unwrap(), 0.25);
    assert_eq!(RULE.decide(BOUNDS, Some(tie)).unwrap(), Decision::Stop);
    let positive = PredictedGains { signed: 0.251, ..tie };
    assert_eq!(RULE.decide(BOUNDS, Some(positive)).unwrap(), Decision::Continue);
    let invalid = [
        PredictedGains { signed: f64::NAN, ..tie },
        PredictedGains { repair: -0.5, ..tie },
        PredictedGains { repair: 0.9, ..tie },
        PredictedGains { later: f64::INFINITY, ..tie },
    ];
    for score in invalid {
        assert_eq!(RULE.decide(BOUNDS, Some(score)).unwrap(), Decision::Fallback);
    }
    let bad_price = DecisionRule { price_per_pass: f64::MAX, ..RULE };
    assert!(bad_price.decide(BOUNDS, Some(positive)).is_err());
}
