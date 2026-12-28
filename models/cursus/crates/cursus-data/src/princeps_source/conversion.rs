use tokenizers::Tokenizer;

use crate::tokenizer::{RawText, SPECIAL_TOKENS};

use super::{CheckedSource, SourceError, check_identity, digest, tokenizer_error};

const TARGET_VOCAB: usize = 32_000;

/// Same-byte, tokenizer-only comparison. Exposure and training cost still require separate
/// evidence before using a converted model as a matched control.
#[derive(Debug)]
pub struct ConversionComparison {
    /// Immutable native checkpoint revision.
    pub source_revision: String,
    /// SHA-256 of the unmodified native checkpoint.
    pub checkpoint_sha256: String,
    /// SHA-256 of the exact shared UTF-8 sample.
    pub sample_sha256: [u8; 32],
    /// SHA-256 of the untouched native tokenizer.
    pub native_tokenizer_sha256: String,
    /// SHA-256 of the 32k target tokenizer.
    pub target_tokenizer_sha256: [u8; 32],
    /// IDs from the native tokenizer on the shared sample.
    pub native_ids: Vec<u32>,
    /// IDs from the target tokenizer on the shared sample.
    pub target_ids: Vec<u32>,
    /// Indexed by target ID. Each entry is a candidate native input and tied head row, matched by
    /// token spelling and special-token role. None means a newly initialized row is required.
    pub native_row_by_target: Vec<Option<u32>>,
    /// New rows whose IDs occur in the target encoding of this sample.
    pub new_rows_exposed_in_sample: Vec<u32>,
    /// Scalar parameters in the native tied embedding/output weight.
    pub native_row_parameters: u128,
    /// Scalar parameters in the proposed target tied embedding/output weight.
    pub target_row_parameters: u128,
    /// Static native vocabulary readout multiply-accumulates for the sample.
    pub native_readout_macs: u128,
    /// Static target vocabulary readout multiply-accumulates for the sample.
    pub target_readout_macs: u128,
    /// Scalar values to copy into the new tied tensor, excluding rows to initialize.
    pub copied_scalars: u128,
    /// Scalar values to initialize in the target tensor, excluding copied rows.
    pub new_scalars: u128,
}

pub(super) fn compare(
    source: &CheckedSource,
    reference_bytes: &[u8],
    sample: &[u8],
    expected_target_digest: &str,
) -> Result<ConversionComparison, SourceError> {
    check_identity(reference_bytes, expected_target_digest, "32k target tokenizer")?;
    let target = Tokenizer::from_bytes(reference_bytes).map_err(tokenizer_error)?;
    if target.get_vocab_size(true) != TARGET_VOCAB {
        return Err(tokenizer_error("target must have exactly 32000 IDs"));
    }
    let text = std::str::from_utf8(sample).map_err(tokenizer_error)?;
    let target_ids =
        RawText::new(&target).and_then(|raw| raw.encode(text)).map_err(tokenizer_error)?;
    let native_ids = native_literal_ids(&source.tokenizer, text)?;

    let native_row_by_target = row_map(source, &target)?;
    let mut new_rows_exposed_in_sample: Vec<_> = target_ids
        .iter()
        .copied()
        .filter(|&id| native_row_by_target[id as usize].is_none())
        .collect();
    new_rows_exposed_in_sample.sort_unstable();
    new_rows_exposed_in_sample.dedup();
    let copied_rows = native_row_by_target.iter().flatten().count();
    let width = source.weights.config.width as u128;
    let native_row_parameters = source.weights.config.vocab as u128 * width;
    let target_row_parameters = TARGET_VOCAB as u128 * width;

    Ok(ConversionComparison {
        source_revision: source.manifest.revision.clone(),
        checkpoint_sha256: source.manifest.checkpoint_sha256.clone(),
        sample_sha256: digest(sample),
        native_tokenizer_sha256: source.manifest.tokenizer_sha256.clone(),
        target_tokenizer_sha256: digest(reference_bytes),
        native_readout_macs: native_ids.len() as u128 * native_row_parameters,
        target_readout_macs: target_ids.len() as u128 * target_row_parameters,
        native_ids,
        target_ids,
        native_row_by_target,
        new_rows_exposed_in_sample,
        native_row_parameters,
        target_row_parameters,
        copied_scalars: copied_rows as u128 * width,
        new_scalars: (TARGET_VOCAB - copied_rows) as u128 * width,
    })
}

fn native_literal_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, SourceError> {
    let mut native = tokenizer.clone();
    native.with_padding(None);
    native.set_encode_special_tokens(true);
    let ids = native.encode(text, false).map_err(tokenizer_error)?.get_ids().to_vec();
    let specials = native.get_added_tokens_decoder();
    if ids.iter().any(|id| specials.get(id).is_some_and(|token| token.special))
        || native.decode(&ids, false).map_err(tokenizer_error)?.as_bytes() != text.as_bytes()
    {
        return Err(tokenizer_error("native encoding did not preserve the literal bytes"));
    }
    Ok(ids)
}

fn row_map(source: &CheckedSource, target: &Tokenizer) -> Result<Vec<Option<u32>>, SourceError> {
    (0..TARGET_VOCAB)
        .map(|target_id| {
            let token = target
                .id_to_token(target_id as u32)
                .ok_or_else(|| tokenizer_error("target ID has no vocabulary row"))?;
            let is_target_special = target_id < SPECIAL_TOKENS.len();
            let is_native_special = source.manifest.tokenizer.special_ids.contains_key(&token);
            Ok(source
                .tokenizer
                .token_to_id(&token)
                .filter(|_| is_target_special == is_native_special))
        })
        .collect()
}
