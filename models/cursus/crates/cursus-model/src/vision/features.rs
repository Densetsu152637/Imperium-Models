use serde::{Deserialize, Serialize};

use super::{RouteManifest, VisionError};

/// Version one consumes orientation-normalized, row-major RGB8 with no crop or resize.
/// Pixel values are divided by 255. Nonoverlapping square patches are emitted row-major.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Preprocess {
    /// Width in decoded source pixels.
    pub width: usize,
    /// Height in decoded source pixels.
    pub height: usize,
    /// Side length of a nonoverlapping square patch in pixels.
    pub patch: usize,
}

impl Preprocess {
    /// Number of feature rows, scalar inputs per patch, and expected decoded image bytes.
    pub fn shape(&self) -> Result<(usize, usize, usize), VisionError> {
        if self.width == 0
            || self.height == 0
            || self.width > 2048
            || self.height > 2048
            || self.patch == 0
            || !self.width.is_multiple_of(self.patch)
            || !self.height.is_multiple_of(self.patch)
        {
            return Err(VisionError::Bounds);
        }
        Ok((
            (self.width / self.patch) * (self.height / self.patch),
            self.patch * self.patch * 3,
            self.width * self.height * 3,
        ))
    }
}

struct Projection {
    columns: usize,
    weights: Vec<f32>,
}

impl Projection {
    fn load(bytes: &[u8], columns: usize) -> Result<Self, VisionError> {
        let weights = bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect::<Vec<_>>();
        if weights.iter().any(|weight| !weight.is_finite()) {
            return Err(VisionError::Incompatible("nonfinite projection"));
        }
        Ok(Self { columns, weights })
    }

    fn apply<'a>(&'a self, input: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
        self.weights
            .chunks_exact(self.columns)
            .map(move |row| row.iter().zip(input).map(|(weight, value)| weight * value).sum())
    }
}

pub(super) struct Extractor {
    preprocess: Preprocess,
    width: usize,
    encoder: Projection,
    adapter: Option<Projection>,
}

impl Extractor {
    pub(super) fn load(
        manifest: &RouteManifest,
        encoder: &[u8],
        adapter: Option<&[u8]>,
    ) -> Result<Self, VisionError> {
        let (_, patch_width, _) = manifest.preprocess.shape()?;
        Ok(Self {
            preprocess: manifest.preprocess,
            width: manifest.reasoner.width,
            encoder: Projection::load(encoder, patch_width)?,
            adapter: adapter
                .map(|bytes| Projection::load(bytes, manifest.encoder_width))
                .transpose()?,
        })
    }

    pub(super) fn extract(&self, rgb: &[u8]) -> Result<Vec<f32>, VisionError> {
        let (regions, patch_width, _) = self.preprocess.shape()?;
        let Preprocess { width, height, patch } = self.preprocess;
        let mut features = Vec::with_capacity(regions * self.width);
        let mut pixels = Vec::with_capacity(patch_width);
        for row in (0..height).step_by(patch) {
            for column in (0..width).step_by(patch) {
                pixels.clear();
                for y in row..row + patch {
                    let start = (y * width + column) * 3;
                    pixels.extend(
                        rgb[start..start + patch * 3].iter().map(|p| f32::from(*p) / 255.0),
                    );
                }
                match &self.adapter {
                    Some(adapter) => {
                        let embedding: Vec<f32> = self.encoder.apply(&pixels).collect();
                        features.extend(adapter.apply(&embedding));
                    }
                    None => features.extend(self.encoder.apply(&pixels)),
                }
            }
        }
        if features.iter().any(|value| !value.is_finite()) {
            return Err(VisionError::Incompatible("nonfinite projected feature"));
        }
        Ok(features)
    }
}
