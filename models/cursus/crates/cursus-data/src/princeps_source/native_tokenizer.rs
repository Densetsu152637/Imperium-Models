use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tokenizers::{Encoding, PaddingDirection, Tokenizer};

use super::{SourceError, tokenizer_error};

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NativeTokenizerSpec {
    pub special_ids: BTreeMap<String, u32>,
    pub pad_id: u32,
}

pub(super) fn check(
    bytes: &[u8],
    expected: &NativeTokenizerSpec,
    vocab: usize,
) -> Result<Tokenizer, SourceError> {
    let tokenizer = Tokenizer::from_bytes(bytes).map_err(tokenizer_error)?;
    if tokenizer.get_vocab_size(true) != vocab
        || (0..vocab).any(|id| tokenizer.id_to_token(id as u32).is_none())
    {
        return Err(tokenizer_error(
            "native vocabulary differs from the embedding and output rows",
        ));
    }
    let specials: BTreeMap<_, _> = tokenizer
        .get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, token)| token.special)
        .map(|(id, token)| (token.content, id))
        .collect();
    if specials != expected.special_ids || !specials.values().any(|&id| id == expected.pad_id) {
        return Err(tokenizer_error("native special or pad IDs differ"));
    }
    if tokenizer.get_padding().is_some_and(|padding| {
        padding.direction != PaddingDirection::Right
            || padding.pad_id != expected.pad_id
            || specials.get(&padding.pad_token) != Some(&padding.pad_id)
    }) {
        return Err(tokenizer_error("native padding contract differs"));
    }
    if tokenizer.get_truncation().is_some() {
        return Err(tokenizer_error("native tokenizer would silently truncate input"));
    }
    Ok(tokenizer)
}

pub(super) fn active_ids(encoding: &Encoding, pad_id: u32) -> Result<Vec<usize>, SourceError> {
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
