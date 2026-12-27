//! Window accounting on synthetic counters. No tokens exist, only their counts.

use cursus_model::long_context::{
    ContextError, InputManifest, NATIVE_TOKENIZER_SHA256, NativeContract, Origin, PositionRule,
    Span, TokenizerPin,
};

pub const DIGEST: &str = NATIVE_TOKENIZER_SHA256;
const FOREIGN: &str = "0000000000000000000000000000000000000000000000000000000000000001";
pub const ANSWER: u64 = 32_768;
pub const RULE: PositionRule = PositionRule::native(64);

pub fn contract(max_input: u64) -> NativeContract {
    NativeContract::new(TokenizerPin { sha256: DIGEST.into() }, RULE, max_input, ANSWER).unwrap()
}

/// Back-to-back spans of the given origins and lengths.
pub fn manifest(parts: &[(Origin, u64)]) -> InputManifest {
    let mut start = 0;
    let spans: Vec<Span> = parts
        .iter()
        .map(|&(origin, len)| {
            let span = Span { origin, tokenizer: DIGEST.into(), start, len };
            start += len;
            span
        })
        .collect();
    let source_tokens =
        parts.iter().filter(|part| part.0 == Origin::Native).map(|part| part.1).sum();
    InputManifest { source_tokens, spans }
}

#[test]
fn just_below_and_at_one_million() {
    let contract = contract(1_000_000);
    let below = contract.cover(&manifest(&[(Origin::Native, 999_999)]));
    assert!(matches!(below, Err(ContextError::BelowMinimum { native: 999_999 })), "{below:?}");
    let at = contract.cover(&manifest(&[(Origin::Native, 1_000_000)])).unwrap();
    assert_eq!(
        (at.native_tokens(), at.input_tokens(), at.answer_tokens()),
        (1_000_000, 1_000_000, ANSWER)
    );
    assert_eq!(contract.supported_positions(), 1_000_000 + ANSWER);
}

#[test]
fn over_limit_request() {
    let over = contract(1_000_000).cover(&manifest(&[(Origin::Native, 1_000_001)]));
    assert!(
        matches!(over, Err(ContextError::OverLimit { limit: 1_000_000, got: 1_000_001 })),
        "{over:?}"
    );
}

#[test]
fn only_native_positions_count() {
    let contract = contract(1_100_000);
    for origin in [Origin::Retrieval, Origin::HarnessSummary, Origin::ExtraCall, Origin::Padding] {
        let short = contract.cover(&manifest(&[(Origin::Native, 999_999), (origin, 1)]));
        assert!(
            matches!(short, Err(ContextError::BelowMinimum { native: 999_999 })),
            "{origin:?}: {short:?}"
        );
        let full = contract.cover(&manifest(&[(Origin::Native, 1_000_000), (origin, 5)])).unwrap();
        // Uncounted positions still cost state.
        assert_eq!((full.native_tokens(), full.input_tokens()), (1_000_000, 1_000_005));
    }
}

#[test]
fn truncation_gaps_reuse_and_foreign_tokenizers() {
    let contract = contract(1_100_000);
    let base = manifest(&[(Origin::Native, 600_000), (Origin::Native, 400_000)]);

    let mut cut = base.clone();
    cut.source_tokens = 1_000_001;
    assert!(matches!(contract.cover(&cut), Err(ContextError::Truncated { .. })));

    let mut gap = base.clone();
    gap.spans[1].start += 1;
    assert!(matches!(contract.cover(&gap), Err(ContextError::Skipped { .. })));

    let mut reuse = base.clone();
    reuse.spans[1].start -= 1;
    assert!(matches!(contract.cover(&reuse), Err(ContextError::Aliased { .. })));

    let mut foreign = base;
    foreign.spans[1].tokenizer = FOREIGN.into();
    assert!(matches!(contract.cover(&foreign), Err(ContextError::ForeignTokenizer)));
}

#[test]
fn contract_needs_an_answer_capacity_and_digest() {
    let pin = || TokenizerPin { sha256: DIGEST.into() };
    assert!(NativeContract::new(pin(), RULE, 999_999, ANSWER).is_err());
    assert!(NativeContract::new(pin(), RULE, 1_000_000, 0).is_err());
    let unpinned = TokenizerPin { sha256: "pending".into() };
    assert!(NativeContract::new(unpinned, RULE, 1_000_000, ANSWER).is_err());
}

#[test]
fn a_contract_with_another_tokenizer_digest_is_refused() {
    let wrong = TokenizerPin { sha256: FOREIGN.into() };
    let refused = NativeContract::new(wrong, RULE, 1_000_000, ANSWER);
    assert!(matches!(refused, Err(ContextError::Contract("tokenizer digest"))), "{refused:?}");
}

#[test]
fn the_digest_is_the_one_the_text_harness_pins() {
    let pin = include_str!("../../../../../../experiments/princeps-text/pin.json");
    let pin: serde_json::Value = serde_json::from_str(pin).unwrap();
    assert_eq!(pin["identity"]["file_sha256"], NATIVE_TOKENIZER_SHA256);
    assert_eq!(pin["identity"]["vocab_size"], 32_000);
}

#[test]
fn only_the_native_positional_rule_is_accepted() {
    let new =
        |rule| NativeContract::new(TokenizerPin { sha256: DIGEST.into() }, rule, 1_000_000, ANSWER);
    // Rescaled positions cover the window and are still refused.
    for base in [10_000.0, RULE.base] {
        let rescaled = new(PositionRule { base, scale: 200.0, ..RULE });
        assert!(matches!(rescaled, Err(ContextError::Contract("positional rule"))), "{rescaled:?}");
    }
    let larger = new(PositionRule { base: 2e7, ..RULE });
    assert!(matches!(larger, Err(ContextError::Contract("positional rule"))), "{larger:?}");
    for rule in [
        PositionRule { scale: f64::INFINITY, ..RULE },
        PositionRule { scale: f64::NAN, ..RULE },
        PositionRule { base: f64::INFINITY, ..RULE },
    ] {
        assert!(matches!(new(rule), Err(ContextError::PositionAlias { covered: 0, .. })));
    }
}

#[test]
fn position_rules_that_wrap_inside_the_window_are_refused() {
    let pin = TokenizerPin { sha256: DIGEST.into() };
    let common = PositionRule { base: 10_000.0, ..RULE };
    let refused = NativeContract::new(pin, common, 1_000_000, ANSWER);
    assert!(matches!(refused, Err(ContextError::PositionAlias { .. })), "{refused:?}");
    assert!(RULE.check(1_000_000 + ANSWER).is_ok());
    assert!(RULE.check(RULE.distinct_positions() + 1).is_err());
}
