//! Window accounting: which positions of one request count as native input.

use crate::looped::LoopConfig;

use super::{ContextError, NATIVE_MIN_INPUT_TOKENS};

/// RoPE frequency base of a native million-token model (owner decision, 27 December 2026). The
/// decoder's usual 10,000 wraps inside the window.
pub const NATIVE_ROPE_BASE: f64 = 1e7;

/// SHA-256 of the 32k byte BPE artifact, `identity.file_sha256` of
/// `experiments/princeps-text/pin.json`. The artifact itself is not in Git.
pub const NATIVE_TOKENIZER_SHA256: &str =
    "d8485cd00d5b8d9c5f57d8b1b586be77b7c4b67cc393feeba87de76e3b391cc8";

/// The tokenizer every input length is counted in.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TokenizerPin {
    /// SHA-256 of the artifact file. A contract accepts only [`NATIVE_TOKENIZER_SHA256`].
    pub sha256: String,
}

/// RoPE over absolute integer positions, counted from zero and never wrapped or rescaled
/// within a request. Framing and special tokens take positions like any other token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PositionRule {
    /// Frequency base.
    pub base: f64,
    /// Divisor of every position.
    pub scale: f64,
    /// Even number of values per head.
    pub head_dim: usize,
}

impl PositionRule {
    /// The native rule: [`NATIVE_ROPE_BASE`] over unscaled positions.
    pub const fn native(head_dim: usize) -> Self {
        Self { base: NATIVE_ROPE_BASE, scale: 1.0, head_dim }
    }

    /// The rule a dense decoder config applies.
    pub fn of(config: &LoopConfig) -> Self {
        Self { base: config.rope_base, scale: config.rope_scale, head_dim: config.head_dim }
    }

    /// Positions before the slowest rotation completes a turn, at most `i32::MAX` (the
    /// decoder's position type). Within this range no two positions share that rotation.
    pub fn distinct_positions(&self) -> u64 {
        let usable = |value: f64| value.is_finite() && value > 0.0;
        if self.head_dim < 2
            || !self.head_dim.is_multiple_of(2)
            || !usable(self.base)
            || !usable(self.scale)
        {
            return 0;
        }
        let exponent = (self.head_dim - 2) as f64 / self.head_dim as f64;
        let period = std::f64::consts::TAU * self.scale * self.base.powf(exponent);
        // `as` saturates and maps NaN to zero.
        (period as u64).min(i32::MAX as u64)
    }

    /// Refuses a rule that could alias any of `positions` positions.
    pub fn check(&self, positions: u64) -> Result<(), ContextError> {
        let covered = self.distinct_positions();
        if positions > covered {
            return Err(ContextError::PositionAlias { covered, required: positions });
        }
        Ok(())
    }
}

/// What produced a run of input positions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Origin {
    /// The request's own source and framing, read by the model in this call.
    Native,
    /// Text a retrieval step selected.
    Retrieval,
    /// A harness summary standing in for other text.
    HarnessSummary,
    /// Output of another model call.
    ExtraCall,
    /// Filler.
    Padding,
}

/// A contiguous run of input positions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Span {
    /// What produced the run. Only [`Origin::Native`] counts as coverage.
    pub origin: Origin,
    /// Digest of the tokenizer that counted it.
    pub tokenizer: String,
    /// First absolute position.
    pub start: u64,
    /// Number of positions.
    pub len: u64,
}

/// The positions of one request and the length of its untouched source.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputManifest {
    /// Token count of the whole native source under the pinned tokenizer, taken before any
    /// cut. Coverage must equal it.
    pub source_tokens: u64,
    /// Runs in position order.
    pub spans: Vec<Span>,
}

/// An admitted request's input. Only [`NativeContract::cover`] makes one, so the budget
/// cannot be priced for a shortened prompt under the same contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Coverage {
    native: u64,
    occupied: u64,
    answer: u64,
}

impl Coverage {
    /// Positions that count toward the native minimum.
    pub fn native_tokens(&self) -> u64 {
        self.native
    }

    /// All input positions, counted or not. Every one of them costs state.
    pub fn input_tokens(&self) -> u64 {
        self.occupied
    }

    /// Answer positions retained in addition to the input.
    pub fn answer_tokens(&self) -> u64 {
        self.answer
    }
}

/// Pinned tokenizer, positional rule, input capacity and answer allowance.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeContract {
    tokenizer: TokenizerPin,
    positions: PositionRule,
    max_input: u64,
    answer: u64,
}

impl NativeContract {
    /// Declares a contract. `max_input` must reach the native minimum, the answer allowance
    /// is separate and nonzero, and the positional rule must cover both together and be
    /// [`PositionRule::native`]: the native base over unscaled positions.
    pub fn new(
        tokenizer: TokenizerPin,
        positions: PositionRule,
        max_input: u64,
        answer: u64,
    ) -> Result<Self, ContextError> {
        if tokenizer.sha256 != NATIVE_TOKENIZER_SHA256 {
            return Err(ContextError::Contract("tokenizer digest"));
        }
        if max_input < NATIVE_MIN_INPUT_TOKENS {
            return Err(ContextError::Contract("input capacity below the native minimum"));
        }
        if answer == 0 {
            return Err(ContextError::Contract("zero answer allowance"));
        }
        let supported =
            max_input.checked_add(answer).ok_or(ContextError::Contract("capacity overflow"))?;
        positions.check(supported)?;
        if positions != PositionRule::native(positions.head_dim) {
            return Err(ContextError::Contract("positional rule"));
        }
        Ok(Self { tokenizer, positions, max_input, answer })
    }

    /// Input capacity plus answer allowance.
    pub fn supported_positions(&self) -> u64 {
        self.max_input + self.answer
    }

    /// The pinned positional rule.
    pub fn positions(&self) -> PositionRule {
        self.positions
    }

    /// Counts one request's input. Refuses gaps, reused positions, another tokenizer, a
    /// source cut short, too little native input and too much input.
    pub fn cover(&self, input: &InputManifest) -> Result<Coverage, ContextError> {
        let (mut next, mut native) = (0_u64, 0_u64);
        for span in &input.spans {
            if span.tokenizer != self.tokenizer.sha256 {
                return Err(ContextError::ForeignTokenizer);
            }
            check_next(next, span.start)?;
            next = next.checked_add(span.len).ok_or(ContextError::Contract("span overflow"))?;
            if span.origin == Origin::Native {
                native += span.len;
            }
        }
        if native != input.source_tokens {
            return Err(ContextError::Truncated { declared: input.source_tokens, covered: native });
        }
        if next > self.max_input {
            return Err(ContextError::OverLimit { limit: self.max_input, got: next });
        }
        if native < NATIVE_MIN_INPUT_TOKENS {
            return Err(ContextError::BelowMinimum { native });
        }
        Ok(Coverage { native, occupied: next, answer: self.answer })
    }
}

/// Positions must follow one another with neither a gap nor a reuse.
pub(super) fn check_next(expected: u64, got: u64) -> Result<(), ContextError> {
    match got.cmp(&expected) {
        std::cmp::Ordering::Greater => Err(ContextError::Skipped { expected, got }),
        std::cmp::Ordering::Less => Err(ContextError::Aliased { expected, got }),
        std::cmp::Ordering::Equal => Ok(()),
    }
}
