use burn::tensor::Device;
use cursus_data::princeps_source::{CheckedSource, ConversionComparison, SourceKind};
use cursus_model::imported::{NativeControl, NativeStatus};

use crate::{
    Error, Result,
    evaluation::{Decoded, decode},
    manifest::sha256,
};

pub struct NativeReplay {
    pub status: NativeStatus,
    pub source_revision: String,
    pub tokenizer_sha256: String,
    pub unchanged: Decoded,
    pub same_bytes: ConversionComparison,
}

/// Scores the unchanged native checkpoint and exports the pinned 32k tokenization of the
/// identical literal bytes. A missing native source can never fall back to initialized weights.
pub fn compare(
    source: Option<CheckedSource>,
    reference_tokenizer: &[u8],
    sample: &str,
    steps: usize,
    device: &Device,
) -> Result<Option<NativeReplay>> {
    let Some(source) = source else {
        return Ok(None);
    };
    let status = match source.kind() {
        SourceKind::InitializedFixture if cfg!(test) => NativeStatus::Initialized,
        SourceKind::InitializedFixture => {
            return Err(Error::Admission("initialized native source is test-only"));
        }
        SourceKind::Pretrained => NativeStatus::Pretrained,
    };
    let same_bytes = source.compare_reference_32k(reference_tokenizer, sample.as_bytes())?;
    let tokens = source.causal_tokens(sample)?;
    let source_revision = source.revision().to_owned();
    let tokenizer_sha256 = sha256(source.native_tokenizer_bytes());
    let weights = source.into_weights();
    let imported = NativeControl::restore(weights.config.clone(), weights, device)?;
    let unchanged = decode(imported.model(), &tokens, steps, None)?;
    Ok(Some(NativeReplay { status, source_revision, tokenizer_sha256, unchanged, same_bytes }))
}
