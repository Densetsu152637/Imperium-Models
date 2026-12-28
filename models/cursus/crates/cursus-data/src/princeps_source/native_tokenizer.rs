use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tokenizers::models::ModelWrapper;
use tokenizers::{Encoding, PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer};

use super::{SourceError, tokenizer_error};

// Supports the native million-token position envelope without letting tokenizer metadata
// request unbounded padding. This is an encoding ceiling, independent of a model's cache limit.
const MAX_PADDED_POSITIONS: usize = 1_048_576;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NativeTokenizerSpec {
    pub special_ids: BTreeMap<String, u32>,
    pub pad_id: u32,
}

#[derive(Deserialize)]
struct DeclaredToken {
    id: u32,
    content: String,
    special: bool,
}

#[derive(Deserialize)]
struct DeclaredAdditions {
    added_tokens: Vec<DeclaredToken>,
}

pub(super) struct NativeTokenizer {
    literal: Tokenizer,
    added_ids: BTreeSet<u32>,
    padding: Option<PaddingParams>,
    pad_id: u32,
}

impl NativeTokenizer {
    pub(super) fn check(
        bytes: &[u8],
        expected: &NativeTokenizerSpec,
        vocab: usize,
    ) -> Result<Self, SourceError> {
        let mut tokenizer = Tokenizer::from_bytes(bytes).map_err(tokenizer_error)?;
        if tokenizer.get_vocab_size(true) != vocab
            || (0..vocab).any(|id| tokenizer.id_to_token(id as u32).is_none())
        {
            return Err(tokenizer_error(
                "native vocabulary differs from the embedding and output rows",
            ));
        }
        if tokenizer.get_normalizer().is_some()
            || !matches!(tokenizer.get_model(), ModelWrapper::BPE(bpe) if bpe.dropout.unwrap_or(0.0) == 0.0)
            || tokenizer.get_truncation().is_some()
        {
            return Err(tokenizer_error(
                "native literal encoding requires deterministic BPE without normalization or truncation",
            ));
        }
        let added_ids = check_additions(bytes, &tokenizer, expected)?;
        let padding = tokenizer.get_padding().cloned();
        if let Some(padding) = &padding {
            check_padding(padding, expected)?;
        }
        tokenizer.with_padding(None);
        tokenizer.set_encode_special_tokens(true);
        Ok(Self { literal: tokenizer, added_ids, padding, pad_id: expected.pad_id })
    }

    fn encode_literal(&self, text: &str) -> Result<Encoding, SourceError> {
        let encoded = self.literal.encode(text, false).map_err(tokenizer_error)?;
        let ids = encoded.get_ids();
        if ids.iter().any(|id| self.added_ids.contains(id))
            || self.literal.decode(ids, false).map_err(tokenizer_error)?.as_bytes()
                != text.as_bytes()
        {
            return Err(tokenizer_error(
                "native encoding did not preserve literal bytes outside added-token IDs",
            ));
        }
        Ok(encoded)
    }

    pub(super) fn literal_ids(&self, text: &str) -> Result<Vec<u32>, SourceError> {
        Ok(self.encode_literal(text)?.get_ids().to_vec())
    }

    pub(super) fn causal_tokens(&self, text: &str) -> Result<Vec<usize>, SourceError> {
        let encoded = self.encode_padded(text)?;
        active_ids(&encoded, self.pad_id)
    }

    pub(super) fn encode_padded(&self, text: &str) -> Result<Encoding, SourceError> {
        let mut encoded = self.encode_literal(text)?;
        if let Some(padding) = &self.padding {
            let padded = padded_length(padding, encoded.len())?;
            encoded.pad(
                padded,
                padding.pad_id,
                padding.pad_type_id,
                &padding.pad_token,
                padding.direction,
            );
        }
        Ok(encoded)
    }

    pub(super) fn row_for(&self, token: &str, special: bool) -> Option<u32> {
        let id = self.literal.token_to_id(token)?;
        if special {
            let added = self.literal.get_added_tokens_decoder();
            return added.get(&id).filter(|item| item.special).map(|_| id);
        }
        (!self.added_ids.contains(&id)).then_some(id)
    }
}

fn check_additions(
    bytes: &[u8],
    tokenizer: &Tokenizer,
    expected: &NativeTokenizerSpec,
) -> Result<BTreeSet<u32>, SourceError> {
    // The library reassigns inconsistent serialized IDs on load. Check them against the
    // resolved roles and IDs before using them to route text or share model rows.
    let declared: DeclaredAdditions = serde_json::from_slice(bytes).map_err(tokenizer_error)?;
    let resolved = tokenizer.get_added_tokens_decoder();
    if declared.added_tokens.len() != resolved.len() {
        return Err(tokenizer_error("declared native added-token IDs or spellings differ"));
    }
    let mut added_ids = BTreeSet::new();
    let mut specials = BTreeMap::new();
    for token in declared.added_tokens {
        let same_role = resolved.get(&token.id).is_some_and(|actual| {
            actual.content == token.content && actual.special == token.special
        });
        if !same_role
            || !added_ids.insert(token.id)
            || tokenizer.token_to_id(&token.content) != Some(token.id)
        {
            return Err(tokenizer_error("declared native added-token IDs or spellings differ"));
        }
        if token.special {
            specials.insert(token.content, token.id);
        }
    }
    if specials != expected.special_ids || !specials.values().any(|&id| id == expected.pad_id) {
        return Err(tokenizer_error("native special or pad IDs differ"));
    }
    Ok(added_ids)
}

fn check_padding(
    padding: &PaddingParams,
    expected: &NativeTokenizerSpec,
) -> Result<(), SourceError> {
    if !matches!(padding.direction, PaddingDirection::Right)
        || padding.pad_id != expected.pad_id
        || expected.special_ids.get(&padding.pad_token) != Some(&padding.pad_id)
        || padding
            .pad_to_multiple_of
            .is_some_and(|multiple| !(1..=MAX_PADDED_POSITIONS).contains(&multiple))
    {
        return Err(tokenizer_error(
            "native padding contract differs or exceeds its encoding ceiling",
        ));
    }
    padded_length(padding, 0)?;
    Ok(())
}

fn padded_length(padding: &PaddingParams, unpadded: usize) -> Result<usize, SourceError> {
    let declared = match padding.strategy {
        PaddingStrategy::BatchLongest => unpadded,
        PaddingStrategy::Fixed(length) => length,
    };
    let rounded = match padding.pad_to_multiple_of {
        Some(multiple) => declared.checked_next_multiple_of(multiple),
        None => Some(declared),
    };
    rounded
        .map(|length| length.max(unpadded))
        .filter(|&length| length <= MAX_PADDED_POSITIONS)
        .ok_or_else(|| tokenizer_error("native padding exceeds its encoding ceiling"))
}

fn active_ids(encoding: &Encoding, pad_id: u32) -> Result<Vec<usize>, SourceError> {
    let ids = encoding.get_ids();
    let mask = encoding.get_attention_mask();
    let active = mask.iter().take_while(|&&value| value == 1).count();
    if active == 0
        || ids.len() != mask.len()
        || ids[..active].contains(&pad_id)
        || mask[active..].iter().any(|&value| value != 0)
        || ids[active..].iter().any(|&id| id != pad_id)
    {
        return Err(tokenizer_error(
            "expected a nonempty active prefix and contiguous right padding",
        ));
    }
    Ok(ids[..active].iter().map(|&id| id as usize).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_padding_checks_live_rounding_before_allocating() {
        let padding =
            PaddingParams { pad_to_multiple_of: Some(700_000), ..PaddingParams::default() };
        assert!(padded_length(&padding, 700_001).is_err());
        assert_eq!(padded_length(&padding, 700_000).unwrap(), 700_000);
    }
}
