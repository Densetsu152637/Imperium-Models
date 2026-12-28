use super::{Component, RouteKind, RouteManifest, TokenizerFormat, VisionError};

pub(super) fn estimate_host_bytes(manifest: &RouteManifest) -> Result<usize, VisionError> {
    let layout = manifest.layout;
    let config = &manifest.reasoner;
    let unique =
        config.weights().map_err(|_| VisionError::Incompatible("reasoner dimensions"))?.unique
            as u128;
    let (regions, patch_width, image_bytes) = manifest.preprocess.shape()?;
    if layout.max_positions == 0
        || layout.max_positions > 4096
        || layout.max_batch == 0
        || layout.max_batch > 64
        || layout.image_start.saturating_add(regions) > layout.max_positions
        || config.middle_passes > 4096
        || manifest.encoder_width == 0
    {
        return Err(VisionError::Bounds);
    }
    if manifest.route == RouteKind::Native && manifest.encoder_width != config.width {
        return Err(VisionError::Incompatible("native tower output width"));
    }
    let encoder_width = manifest.encoder_width as u128;
    let width = config.width as u128;
    let encoder_bytes = patch_width as u128 * encoder_width * 4;
    if manifest.components[&Component::Encoder].byte_count as u128 != encoder_bytes {
        return Err(VisionError::Incompatible("encoder projection size"));
    }
    if manifest.route == RouteKind::Adapter
        && manifest.components[&Component::Adapter].byte_count as u128 != encoder_width * width * 4
    {
        return Err(VisionError::Incompatible("adapter projection size"));
    }
    if (manifest.components[&Component::Reasoner].byte_count as u128) < unique * 4 {
        return Err(VisionError::Incompatible("reasoner checkpoint size"));
    }

    let source_bytes: u128 =
        manifest.components.values().map(|source| source.byte_count as u128).sum();
    let positions = layout.max_positions as u128;
    let logical_blocks = config.middle_passes as u128 + 2;
    let saved_rows = positions * width * (3 * logical_blocks + 2);
    let attention = positions * positions * (config.heads as u128 + 1) * 4;
    let logits = positions * config.vocab as u128;
    let feed_forward = positions * config.ff as u128 * 4;
    let features = regions as u128 * (encoder_width + width) + patch_width as u128;
    let tokenizer = if manifest.tokenizer.format == TokenizerFormat::NativeByteBpeV1 {
        // tokenizers 0.22.2 preallocates 10,000 entries during JSON loading. Reserve for
        // its table, then charge both vocabularies and JSON/merge staging during replacement.
        const DEFAULT_CACHE_LOAD_RESERVE: u128 = 2 * 1024 * 1024;
        let source = manifest.components[&Component::Tokenizer].byte_count as u128;
        DEFAULT_CACHE_LOAD_RESERVE + config.vocab as u128 * 512 + source * 6
    } else {
        0
    };
    let resident = 2 * source_bytes + 4 * unique + tokenizer;
    let per_request =
        image_bytes as u128 + 4 * (saved_rows + attention + logits + feed_forward + features);
    usize::try_from(resident + layout.max_batch as u128 * per_request)
        .map_err(|_| VisionError::Bounds)
}
