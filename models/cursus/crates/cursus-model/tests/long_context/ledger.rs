//! Byte accounting of a layout, a card and simultaneous requests.

use burn::tensor::Device;
use cursus_model::long_context::{
    Admission, Card, ContextError, DepthState, Item, NATIVE_ROPE_BASE, NOMINAL_DEVICE_BYTES,
    NativeSession, Offload, OffloadKind, RequestShape, StateLayout, Summary,
};
use cursus_model::looped::{Depth, LoopConfig, LoopLm, MiddleWeights};

use super::accounting::{ANSWER, contract, manifest};
use super::reference::config;

fn request(input: u64) -> RequestShape {
    let coverage = contract(input)
        .cover(&manifest(&[(cursus_model::long_context::Origin::Native, input)]))
        .unwrap();
    RequestShape { coverage, branches: Vec::new() }
}

/// An illustrative dense-pilot shape for sizing. It is not a frozen pilot shape.
fn pilot(middle_weights: MiddleWeights) -> LoopConfig {
    LoopConfig {
        vocab: 32_000,
        width: 1024,
        heads: 16,
        kv_heads: 2,
        head_dim: 64,
        ff: 2816,
        middle_passes: 10,
        middle_weights,
        window: None,
        rope_base: NATIVE_ROPE_BASE,
        rope_scale: 1.0,
        norm_eps: 1e-6,
    }
}

fn card() -> Card {
    Card {
        measured_bytes: Some(15_500_000_000),
        driver_bytes: 600_000_000,
        reserve_bytes: 800_000_000,
        weight_bytes: 500_000_000,
        workspace_bytes: 300_000_000,
        staging_bytes: 100_000_000,
        ..Card::default()
    }
}

#[test]
fn counts_the_rows_the_decoder_actually_stores() {
    for (weights, window) in [(MiddleWeights::Shared, None), (MiddleWeights::Untied, Some(3))] {
        let config = config(window, weights);
        let model = LoopLm::new(config.clone(), &Device::flex()).unwrap();
        let mut session = NativeSession::new(&model, 1, 64).unwrap();
        session.feed(0, &[2, 11, 5, 13, 3, 6, 1]).unwrap();
        let stored: usize = session
            .state()
            .tokens()
            .iter()
            .flat_map(|token| {
                std::iter::once(&token.lead).chain(&token.middle).chain([&token.tail])
            })
            .flat_map(|row| [&row.key, &row.value])
            .map(|tensor| tensor.dims().iter().product::<usize>() * tensor.dtype().size())
            .sum();
        let priced: u64 = StateLayout::dense(&config, 4)
            .lines(0, 7, &[])
            .iter()
            .filter(|line| matches!(line.item, Item::Keys | Item::Values))
            .map(|line| line.bytes)
            .sum();
        assert_eq!(priced, stored as u64, "{weights:?}");
    }
}

#[test]
fn tied_weights_share_no_cache() {
    let shared = StateLayout::dense(&pilot(MiddleWeights::Shared), 2);
    let untied = StateLayout::dense(&pilot(MiddleWeights::Untied), 2);
    assert_eq!(shared, untied);
    assert_eq!(shared.depths.len(), 12);
}

#[test]
fn dense_pilot_target_budget() {
    let layout = StateLayout::dense(&pilot(MiddleWeights::Shared), 2);
    let one = Admission::new(&layout, card(), &[request(1_000_000)], &[]).unwrap();
    // 12 depths x (1,000,000 + 32,768) positions x 2 KV heads x 64 x 2 bytes x (K and V).
    let cache = 12 * (1_000_000 + ANSWER) * 512;
    assert_eq!(one.required_bytes, 2_300_000_000 + cache + 64_000);
    assert_eq!(one.capacity_bytes, 15_500_000_000);
    assert!(one.measured && one.fully_resident);

    // Each simultaneous request is charged its own cache and head.
    let two = Admission::new(&layout, card(), &vec![request(1_000_000); 2], &[]).unwrap();
    assert_eq!(two.required_bytes, one.required_bytes + cache + 64_000);
    let three = Admission::new(&layout, card(), &vec![request(1_000_000); 3], &[]);
    assert!(matches!(three, Err(ContextError::NoFit { .. })), "{three:?}");
}

#[test]
fn answer_growth_is_charged_without_shrinking_the_prompt() {
    let layout = StateLayout::dense(&pilot(MiddleWeights::Shared), 2);
    let admission = Admission::new(&layout, card(), &[request(1_000_000)], &[]).unwrap();
    assert_eq!(admission.bytes_at(1) - admission.bytes_at(0), 12 * 512);
    assert_eq!(admission.bytes_at(ANSWER), admission.required_bytes);
    assert_eq!(admission.bytes_at(u64::MAX), admission.required_bytes);

    // The input fits alone; input plus the full answer does not, and is refused whole.
    let tight = Card { measured_bytes: Some(admission.bytes_at(0)), ..card() };
    let refused = Admission::new(&layout, tight, &[request(1_000_000)], &[]);
    assert!(matches!(refused, Err(ContextError::NoFit { .. })), "{refused:?}");
}

#[test]
fn measured_bytes_only_lower_the_nominal_card() {
    let layout = StateLayout::dense(&pilot(MiddleWeights::Shared), 2);
    let generous = Card { measured_bytes: Some(u64::MAX), ..card() };
    let admission = Admission::new(&layout, generous, &[request(1_000_000)], &[]).unwrap();
    assert_eq!(admission.capacity_bytes, NOMINAL_DEVICE_BYTES);
    let projected = Card { measured_bytes: None, ..card() };
    assert!(!Admission::new(&layout, projected, &[request(1_000_000)], &[]).unwrap().measured);
}

#[test]
fn every_kind_of_state_and_card_use_is_a_line() {
    let layout = StateLayout {
        depths: vec![DepthState {
            depth: Depth::Lead,
            key_bytes: 10,
            value_bytes: 20,
            scale_bytes: 2,
            window: Some(100),
            index_bytes: 3,
            summary: Some(Summary { span: 64, bytes: 1000 }),
            latent_bytes: 5,
            recurrent_bytes: 70,
        }],
        feedback_bytes: 40,
        head_bytes: 50,
        alignment: 256,
    };
    let full = Card { active_expert_bytes: 11, staged_expert_bytes: 13, ..card() };
    // Two branches that have written nothing and two that have.
    let shape = RequestShape { branches: vec![0, 0, 4, 100], ..request(1_000_000) };
    let admission = Admission::new(&layout, full, &[shape.clone(), shape], &[]).unwrap();
    let positions = 1_000_000 + ANSWER;
    let aligned = |bytes: u64| bytes.div_ceil(256) * 256;
    let of = |item, index| {
        admission
            .lines
            .iter()
            .find(|line| line.item == item && line.request == index)
            .map(|line| line.bytes)
    };
    for index in [Some(0), Some(1)] {
        assert_eq!(of(Item::Keys, index), Some(aligned(1000)));
        assert_eq!(of(Item::Values, index), Some(aligned(2000)));
        assert_eq!(of(Item::Scales, index), Some(aligned(200)));
        assert_eq!(of(Item::Index, index), Some(aligned(3 * positions)));
        assert_eq!(of(Item::Summaries, index), Some(aligned(positions.div_ceil(64) * 1000)));
        assert_eq!(of(Item::Latents, index), Some(aligned(5 * (positions - 100))));
        assert_eq!(of(Item::Recurrent, index), Some(256));
        let branches: Vec<_> = admission
            .lines
            .iter()
            .filter(|line| line.item == Item::Branches && line.request == index)
            .map(|line| (line.depth.is_some(), line.bytes))
            .collect();
        // Rows of 10 + 20 + 2 + 3 + 5 bytes, one summary per 64 private rows, 70 recurrent.
        let state = [70, 70, 4 * 40 + 1000 + 70, 100 * 40 + 2000 + 70];
        let mut want: Vec<_> = state.map(|bytes| (true, aligned(bytes))).to_vec();
        want.extend([(false, aligned(40)); 4]);
        assert_eq!(branches, want);
        assert_eq!(of(Item::Feedback, index), Some(256));
        assert_eq!(of(Item::Head, index), Some(256));
    }
    assert_eq!(of(Item::ActiveExperts, None), Some(11));
    assert_eq!(of(Item::StagedExperts, None), Some(13));
    assert_eq!(of(Item::Driver, None), Some(600_000_000));
}

#[test]
fn only_cold_experts_leave_the_card() {
    let layout = StateLayout::dense(&pilot(MiddleWeights::Shared), 2);
    let requests = [request(1_000_000)];
    let cold = Offload { kind: OffloadKind::ColdExpert, bytes: 40_000_000_000 };
    let admission = Admission::new(&layout, card(), &requests, &[cold]).unwrap();
    assert_eq!(admission.offloaded_bytes, 40_000_000_000);
    assert!(!admission.fully_resident);
    let state = Offload { kind: OffloadKind::NativeState, bytes: 1 };
    let refused = Admission::new(&layout, card(), &requests, &[cold, state]);
    assert!(matches!(refused, Err(ContextError::OffDeviceState)), "{refused:?}");
}

#[test]
fn a_window_over_the_whole_request_forgets_nothing() {
    let mut config = pilot(MiddleWeights::Shared);
    config.window = Some(1_000_000 + ANSWER as usize);
    let layout = StateLayout::dense(&config, 2);
    assert!(Admission::new(&layout, card(), &[request(1_000_000)], &[]).is_ok());
}

#[test]
fn a_window_that_forgets_is_skipped_input() {
    let mut config = pilot(MiddleWeights::Shared);
    config.window = Some(4096);
    let refused =
        Admission::new(&StateLayout::dense(&config, 2), card(), &[request(1_000_000)], &[]);
    assert!(matches!(refused, Err(ContextError::Uncovered)), "{refused:?}");
}
