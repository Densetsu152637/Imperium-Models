//! Bounded pixel observations for inline images.

use image::RgbImage;
use serde::{Deserialize, Serialize};
use tokio::sync::{Semaphore, SemaphorePermit};

pub mod chat;
mod colors;
mod config;
mod decode;
mod expert;
mod expert_format;
mod regions;
mod shapes;

pub use config::{ExpertConfig, VisionConfig};

pub(crate) const MAX_IMAGES: usize = 4;
pub(crate) const MAX_BYTES: usize = 4 * 1024 * 1024;
pub(crate) const MAX_PIXELS: u64 = 8_388_608;
pub(crate) const MAX_SIDE: u32 = 4096;
pub(crate) const MAX_FEATURES: usize = 32;
pub(crate) const MAX_LABEL_BYTES: usize = 96;
pub(crate) const CAPACITY_BUSY: &str = "image observation capacity is busy";

const MAX_CONCURRENT_OBSERVATIONS: u32 = 2;
static OBSERVATION_SLOTS: Semaphore = Semaphore::const_new(MAX_CONCURRENT_OBSERVATIONS as usize);

/// Half-open bounds in orientation-normalized source pixels, measured from the top left.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PixelBox {
    /// Left edge in pixels.
    pub x: u32,
    /// Top edge in pixels.
    pub y: u32,
    /// Positive horizontal extent in pixels.
    pub width: u32,
    /// Positive vertical extent in pixels.
    pub height: u32,
}

impl PixelBox {
    fn fits(self, width: u32, height: u32) -> bool {
        self.width > 0
            && self.height > 0
            && self.x.checked_add(self.width).is_some_and(|end| end <= width)
            && self.y.checked_add(self.height).is_some_and(|end| end <= height)
    }
}

/// A visible feature label and the bounded image region it describes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feature {
    /// Single-line untrusted evidence text.
    pub label: String,
    /// Region described by the label.
    pub region: PixelBox,
}

/// Image dimensions, provenance, and bounded untrusted evidence about visible features.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    /// Lowercase SHA-256 digest of the original file bytes, prefixed with `sha256:`.
    pub image_id: String,
    /// Orientation-normalized width in source pixels.
    pub width: u32,
    /// Orientation-normalized height in source pixels.
    pub height: u32,
    /// Identifier for the labeling mode or expert.
    pub source: String,
    /// Distinct features in the labeling mode's output order.
    pub features: Vec<Feature>,
}

impl Observation {
    /// Verify the observation's dimensions, hash format, source, and feature bounds.
    ///
    /// Returns a bounded error when the contract is violated. Verifying the digest
    /// itself requires the original file bytes.
    pub fn validate(&self) -> Result<(), String> {
        if self.width == 0
            || self.height == 0
            || self.width > MAX_SIDE
            || self.height > MAX_SIDE
            || u64::from(self.width) * u64::from(self.height) > MAX_PIXELS
        {
            return Err("invalid observation dimensions".into());
        }
        if !self.image_id.strip_prefix("sha256:").is_some_and(|digest| {
            digest.len() == 64
                && digest.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        }) {
            return Err("invalid observation image ID".into());
        }
        if self.source.trim().is_empty() {
            return Err("missing observation source".into());
        }
        validate_features(&self.features, self.width, self.height)
    }
}

pub(crate) struct Decoded {
    pub rgb: RgbImage,
    pub image_id: String,
}

pub(crate) fn validate_features(
    features: &[Feature],
    width: u32,
    height: u32,
) -> Result<(), String> {
    if features.len() > MAX_FEATURES {
        return Err("too many image features".into());
    }
    for (index, feature) in features.iter().enumerate() {
        let label = &feature.label;
        if label.is_empty()
            || label.len() > MAX_LABEL_BYTES
            || label.trim() != label
            || label.chars().any(is_invisible_label_character)
        {
            return Err("invalid image feature label".into());
        }
        if !feature.region.fits(width, height) {
            return Err("image feature region is out of bounds".into());
        }
        if features[..index].contains(feature) {
            return Err("duplicate image feature".into());
        }
    }
    Ok(())
}

fn is_invisible_label_character(character: char) -> bool {
    // Reject line breaks, invisible formatting and bidi controls in downstream evidence.
    character.is_control()
        || (character.is_whitespace() && character != ' ')
        || matches!(
            character,
            '\u{ad}'
                | '\u{34f}'
                | '\u{61c}'
                | '\u{115f}'..='\u{1160}'
                | '\u{17b4}'..='\u{17b5}'
                | '\u{180b}'..='\u{180f}'
                | '\u{200b}'..='\u{200f}'
                | '\u{202a}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}'
                | '\u{3164}'
                | '\u{fe00}'..='\u{fe0f}'
                | '\u{feff}'
                | '\u{ffa0}'
                | '\u{fff0}'..='\u{fffb}'
                | '\u{1bca0}'..='\u{1bca3}'
                | '\u{1d173}'..='\u{1d17a}'
                | '\u{e0000}'..='\u{e0fff}'
        )
}

/// Decode a bounded inline PNG or JPEG for display in the observation's coordinate space.
///
/// Returns orientation-normalized RGB pixels with transparency composited over white, and
/// the SHA-256 ID of the original file bytes. Invalid or unsupported inputs return an error.
/// Async callers should use a blocking worker.
pub fn decode_source(data_url: &str) -> Result<(RgbImage, String), String> {
    let Decoded { rgb, image_id } = decode::decode(data_url)?;
    Ok((rgb, image_id))
}

/// Decode an inline image data URL and label it in the enabled mode.
///
/// Returns an error for disabled vision, invalid images or observations,
/// unavailable expert results, or a full process-wide observation budget.
pub async fn observe(config: &VisionConfig, data_url: String) -> Result<Observation, String> {
    observe_batch(config, vec![data_url])
        .await?
        .pop()
        .ok_or_else(|| "image observation was missing".to_owned())
}

/// Observe a bounded group in input order after decoding every image before expert transport.
pub(crate) async fn observe_batch(
    config: &VisionConfig,
    data_urls: Vec<String>,
) -> Result<Vec<Observation>, String> {
    if !config.enabled() {
        return Err("image observation is disabled".into());
    }
    if config.components && config.expert.is_some() {
        return Err("conflicting image observation modes".into());
    }
    let permits = match data_urls.len() {
        1 => 1,
        // A batch can retain up to four decoded frames. Reserve all slots so it
        // cannot overlap with another observation.
        2..=MAX_IMAGES => MAX_CONCURRENT_OBSERVATIONS,
        _ => return Err("invalid number of images in the observation batch".into()),
    };
    let slot = OBSERVATION_SLOTS
        .try_acquire_many(permits)
        .map_err(|_| CAPACITY_BUSY)?;
    let source = config.source();
    if let Some(expert) = &config.expert {
        return observe_expert_batch(expert, data_urls, &source, slot).await;
    }

    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        data_urls
            .into_iter()
            .map(|url| {
                let Decoded { rgb, image_id } = decode::decode(&url)?;
                let features = component_labels(&rgb);
                observation(image_id, rgb.dimensions(), &source, features)
            })
            .collect()
    })
    .await
    .map_err(|_| "image processing worker failed")?
}

async fn observe_expert_batch(
    expert: &ExpertConfig,
    data_urls: Vec<String>,
    source: &str,
    slot: SemaphorePermit<'static>,
) -> Result<Vec<Observation>, String> {
    // The worker owns the slot: cancelled requests cannot free capacity while decoding.
    let (mut slot, images) = tokio::task::spawn_blocking(move || {
        let images =
            data_urls.into_iter().map(|url| decode::decode(&url)).collect::<Result<Vec<_>, _>>()?;
        Ok::<_, String>((slot, images))
    })
    .await
    .map_err(|_| "image processing worker failed")??;

    let mut observations = Vec::with_capacity(images.len());
    for Decoded { rgb, image_id } in images {
        let dimensions = rgb.dimensions();
        let (next_slot, features) = expert::label(expert, rgb, slot).await?;
        slot = next_slot;
        observations.push(observation(image_id, dimensions, source, features)?);
    }
    Ok(observations)
}

fn observation(
    image_id: String,
    (width, height): (u32, u32),
    source: &str,
    features: Vec<Feature>,
) -> Result<Observation, String> {
    let observation = Observation {
        image_id,
        width,
        height,
        source: source.to_owned(),
        features,
    };
    observation.validate()?;
    Ok(observation)
}

fn component_labels(rgb: &RgbImage) -> Vec<Feature> {
    let mut features = Vec::new();
    for region in regions::regions(rgb) {
        let color = colors::color_name(region.color);
        let shape = shapes::shape(&region);
        let feature = Feature { label: format!("{color} {shape}"), region: region.bounds };
        if !features.contains(&feature) {
            features.push(feature);
            if features.len() == MAX_FEATURES {
                break;
            }
        }
    }
    features
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_observation() -> Observation {
        Observation {
            image_id: format!("sha256:{}", "ab".repeat(32)),
            width: 40,
            height: 30,
            source: "components-v1".into(),
            features: vec![Feature {
                label: "red rectangle".into(),
                region: PixelBox { x: 30, y: 15, width: 10, height: 15 },
            }],
        }
    }

    #[test]
    fn accepts_features_that_end_at_the_image_edge() {
        let observation = valid_observation();
        assert_eq!(observation.validate(), Ok(()));
    }

    #[test]
    fn rejects_invalid_observation_metadata() {
        let mut observation = valid_observation();
        observation.width = MAX_SIDE;
        observation.height = MAX_SIDE;
        assert_eq!(observation.validate(), Err("invalid observation dimensions".into()));

        let mut observation = valid_observation();
        observation.image_id = format!("sha256:{}", "AB".repeat(32));
        assert_eq!(observation.validate(), Err("invalid observation image ID".into()));

        let mut observation = valid_observation();
        observation.source = " ".into();
        assert_eq!(observation.validate(), Err("missing observation source".into()));
    }

    #[test]
    fn rejects_invalid_feature_labels() {
        let labels = ["", " ", "\u{200b}", "red\nsquare", "red\u{2028}square", "red\u{202e}square"];
        for label in labels {
            let mut observation = valid_observation();
            observation.features[0].label = label.into();
            assert_eq!(observation.validate(), Err("invalid image feature label".into()));
        }
        let mut observation = valid_observation();
        observation.features[0].label = "é".repeat(MAX_LABEL_BYTES / 2 + 1);
        assert_eq!(observation.validate(), Err("invalid image feature label".into()));
    }

    #[test]
    fn rejects_duplicate_or_excess_features() {
        let mut observation = valid_observation();
        let feature = observation.features[0].clone();
        observation.features.resize(2, feature.clone());
        assert_eq!(observation.validate(), Err("duplicate image feature".into()));

        observation.features.resize(MAX_FEATURES + 1, feature);
        assert_eq!(observation.validate(), Err("too many image features".into()));
    }

    #[test]
    fn rejects_empty_overflowing_and_outside_regions() {
        for region in [
            PixelBox { x: 0, y: 0, width: 0, height: 1 },
            PixelBox { x: u32::MAX, y: 0, width: 1, height: 1 },
            PixelBox { x: 40, y: 29, width: 1, height: 1 },
        ] {
            let mut observation = valid_observation();
            observation.features[0].region = region;
            assert_eq!(observation.validate(), Err("image feature region is out of bounds".into()));
        }
    }
}
