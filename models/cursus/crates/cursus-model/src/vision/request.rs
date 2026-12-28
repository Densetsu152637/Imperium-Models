use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::{AdmittedRoute, VisionError, digest};
use crate::looped::SequenceOutput;

/// Absolute RoPE positions, with decoder-causal masking at every logical block.
/// Within a mixed sequence, image rows occupy one pinned contiguous interval.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    /// Absolute index of the first visual feature row.
    pub image_start: usize,
    /// Maximum positions in one sequence, including all visual rows.
    pub max_positions: usize,
    /// Maximum number of isolated requests in one execute call.
    pub max_batch: usize,
}

/// Slot index is the decoder position. A region index refers to row-major patch order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Slot {
    /// One active literal tokenizer ID.
    Text(usize),
    /// One row-major patch index.
    Region(usize),
}

/// An explicit text arm or approved image pixels. Every image declares canonical RGB8 input.
pub enum Input<'a> {
    /// A text-only sequence with no image cache.
    Text,
    /// An image sequence with canonical pixels and an optional matching cache.
    Image { rgb: &'a [u8], cache: Option<&'a VisualCache> },
}

/// One sequence. IDs must be unique within an execution and reused only for the same request.
pub struct Request<'a> {
    /// ID unique within this batch execution.
    pub id: u64,
    /// Ordered text and patch positions.
    pub slots: &'a [Slot],
    /// Explicit modality and its corresponding input.
    pub input: Input<'a>,
}

/// Immutable extracted rows for one image, route, batch and request layout.
pub struct VisualCache {
    scope: Arc<()>,
    served: [u8; 32],
    image: [u8; 32],
    request_id: u64,
    slots: Box<[Slot]>,
    rows: Arc<[f32]>,
}

/// Local output and timing for one request.
pub struct Observation {
    /// Dense Princeps output over the validated causal positions.
    pub output: SequenceOutput,
    /// Digest of the admitted and served route.
    pub served: [u8; 32],
    /// Digest of the exact canonical decoded pixels when present.
    pub image: Option<[u8; 32]>,
    /// Number of visual positions passed into the decoder.
    pub image_tokens: usize,
    /// Immutable feature reuse for the same scoped visual request.
    pub cache: Option<VisualCache>,
    /// Time spent extracting new features. Cached and text-only calls use zero.
    pub extraction: Duration,
    /// Elapsed local decoder and extraction time through synchronized readout.
    pub elapsed: Duration,
}

/// Isolates request-local caches across concurrent callers or separately started batches.
pub struct Batch<'a> {
    route: &'a AdmittedRoute,
    scope: Arc<()>,
}

struct CheckedImage<'a> {
    rgb: &'a [u8],
    image: [u8; 32],
    cache: Option<&'a VisualCache>,
    regions: usize,
}

struct CheckedRequest<'a> {
    request: &'a Request<'a>,
    tokens: Vec<usize>,
    image: Option<CheckedImage<'a>>,
}

impl<'a> Batch<'a> {
    pub(super) fn new(route: &'a AdmittedRoute) -> Self {
        Self { route, scope: Arc::new(()) }
    }

    /// Validates every member before extracting features or invoking the decoder.
    /// Each member gets independent positions, masking, and decoder state.
    pub fn execute(&self, requests: &[Request<'_>]) -> Result<Vec<Observation>, VisionError> {
        if requests.is_empty() || requests.len() > self.route.manifest.layout.max_batch {
            return Err(VisionError::Bounds);
        }
        let mut ids = BTreeSet::new();
        let checked: Vec<_> = requests
            .iter()
            .map(|request| {
                if !ids.insert(request.id) {
                    return Err(VisionError::Bounds);
                }
                self.check(request)
            })
            .collect::<Result<_, _>>()?;
        checked.into_iter().map(|request| self.run(request)).collect()
    }

    fn check<'r>(&self, request: &'r Request<'r>) -> Result<CheckedRequest<'r>, VisionError> {
        let manifest = &self.route.manifest;
        let (regions, _, image_bytes) = manifest.preprocess.shape()?;
        let start = manifest.layout.image_start;
        let count = request.slots.len();
        if count == 0 || count > manifest.layout.max_positions {
            return Err(VisionError::Bounds);
        }
        let image = match &request.input {
            Input::Text => None,
            Input::Image { rgb, cache } => {
                if rgb.len() != image_bytes || count < start + regions {
                    return Err(VisionError::Bounds);
                }
                let image = digest(rgb);
                if let Some(cache) = cache
                    && (!Arc::ptr_eq(&self.scope, &cache.scope)
                        || cache.served != self.route.identity
                        || cache.image != image
                        || cache.request_id != request.id
                        || cache.slots.as_ref() != request.slots)
                {
                    return Err(VisionError::Cache);
                }
                Some(CheckedImage { rgb, image, cache: *cache, regions })
            }
        };
        let mut tokens = Vec::with_capacity(count);
        for (position, slot) in request.slots.iter().enumerate() {
            let expected_region =
                image.as_ref().and(position.checked_sub(start)).filter(|&index| index < regions);
            match (slot, expected_region) {
                (Slot::Text(token), None) if self.route.tokenizer.is_literal(*token) => {
                    tokens.push(*token)
                }
                (Slot::Region(index), Some(expected)) if *index == expected => {}
                _ => return Err(VisionError::Bounds),
            }
        }
        Ok(CheckedRequest { request, tokens, image })
    }

    fn run(&self, checked: CheckedRequest<'_>) -> Result<Observation, VisionError> {
        let began = Instant::now();
        let mut extraction = Duration::ZERO;
        let (output, cache, image_tokens) = match checked.image {
            None => (self.route.reasoner.forward(&checked.tokens)?, None, 0),
            Some(image) => {
                let rows = match image.cache {
                    Some(cache) => Arc::clone(&cache.rows),
                    None => {
                        let started = Instant::now();
                        let rows = Arc::from(self.route.extractor.extract(image.rgb)?);
                        extraction = started.elapsed();
                        rows
                    }
                };
                let (prefix, suffix) =
                    checked.tokens.split_at(self.route.manifest.layout.image_start);
                let output =
                    self.route.reasoner.forward_visual(prefix, suffix, &rows, image.regions)?;
                let cache = VisualCache {
                    scope: Arc::clone(&self.scope),
                    served: self.route.identity,
                    image: image.image,
                    request_id: checked.request.id,
                    slots: checked.request.slots.into(),
                    rows,
                };
                (output, Some(cache), image.regions)
            }
        };
        // Materialize the readout before stopping the clock, including lazy backends.
        let _ = output.logits.clone().into_data();
        Ok(Observation {
            output,
            served: self.route.identity,
            image: cache.as_ref().map(|cache| cache.image),
            image_tokens,
            cache,
            extraction,
            elapsed: began.elapsed(),
        })
    }
}
