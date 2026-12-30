use cursus_model::looped::LoopConfig;

use crate::{Error, Result, arms::ArmOptions};

pub(super) fn sum(terms: &[u64]) -> Result<u64> {
    terms.iter().copied().try_fold(0, add)
}

pub(super) fn add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right).ok_or(Error::Invalid("CUDA payload byte extent overflow"))
}

pub(super) fn product(factors: &[u64]) -> Result<u64> {
    factors.iter().try_fold(1u64, |value, &factor| {
        value.checked_mul(factor).ok_or(Error::Invalid("CUDA payload byte extent overflow"))
    })
}

fn round_up(value: u64, alignment: u64) -> Result<u64> {
    product(&[value.div_ceil(alignment), alignment])
}

/// Requested CubeCL CUDA storage. Contiguous payloads supply one row.
/// CUDA pitch affects allocations, while the host copies use logical bytes.
pub(super) fn tensor(rows: u64, last: u64, element: u64) -> Result<u64> {
    let width = product(&[last, element])?;
    let pitch = if last == 1 {
        element
    } else {
        // Clamp before rounding to a power of two, so even an enormous width cannot wrap.
        width.clamp(16, 512).next_power_of_two()
    };
    round_up(product(&[rows, round_up(width, pitch)?])?, 512)
}

pub(super) struct ParameterPeak {
    pub native: u64,
    pub flat: u64,
    pub trainable: u64,
    pub largest: u64,
    pub wire_largest: u64,
}

impl ParameterPeak {
    pub(super) fn new<'a>(tensors: impl Iterator<Item = (&'a [usize], bool)>) -> Result<Self> {
        let mut peak = Self { native: 0, flat: 0, trainable: 0, largest: 0, wire_largest: 0 };
        for (dimensions, trainable) in tensors {
            let (&last, leading) =
                dimensions.split_last().ok_or(Error::Invalid("empty parameter shape"))?;
            let rows = leading.iter().try_fold(1, |rows, &width| product(&[rows, width as u64]))?;
            let values = product(&[rows, last as u64])?;
            if values == 0 || values > i32::MAX as u64 {
                return Err(Error::Invalid("unsupported CUDA parameter extent"));
            }
            let native = tensor(rows, last as u64, 4)?;
            let flat = tensor(1, values, 4)?;
            peak.native = add(peak.native, native)?;
            peak.flat = add(peak.flat, flat)?;
            if trainable {
                peak.trainable = add(peak.trainable, native.max(flat))?;
            }
            peak.largest = peak.largest.max(native.max(flat));
            peak.wire_largest = peak.wire_largest.max(product(&[4, values])?);
        }
        Ok(peak)
    }

    pub(super) fn resident(&self) -> Result<u64> {
        add(self.native, product(&[2, self.trainable])?)
    }

    pub(super) fn backward(&self, accumulated: bool) -> Result<u64> {
        sum(&[
            self.resident()?,
            self.native,
            self.flat,
            if accumulated { add(self.flat, self.largest)? } else { 0 },
        ])
    }

    pub(super) fn update(&self) -> Result<u64> {
        // Current and candidate weights, flattened readers, accumulated gradients,
        // both pairs of Adam moments and ten trainable-sized scratch tensors.
        sum(&[
            product(&[2, self.native])?,
            product(&[2, self.flat])?,
            product(&[14, self.trainable])?,
        ])
    }

    pub(super) fn publication(&self) -> Result<u64> {
        sum(&[product(&[2, self.native])?, self.flat, product(&[4, self.trainable])?, self.largest])
    }

    pub(super) fn restore(&self) -> Result<u64> {
        // Seeded native model remains while reading independent restored flat tensors.
        sum(&[self.publication()?, self.largest])
    }
}

pub(super) struct Geometry<'a> {
    config: &'a LoopConfig,
    pub tokens: u64,
    pub positions: u64,
    pub layers: u64,
    pub width: u64,
    pub keys: u64,
    kv_width: u64,
}

impl<'a> Geometry<'a> {
    pub(super) fn new(config: &'a LoopConfig, [batch, tokens]: [usize; 2]) -> Result<Self> {
        if batch == 0 || tokens < 2 {
            return Err(Error::Invalid("unsupported CUDA training extent"));
        }
        let positions = product(&[batch as u64, tokens as u64])?;
        for channels in [config.vocab, config.width, config.ff] {
            if product(&[positions, channels as u64])? > i32::MAX as u64 {
                return Err(Error::Invalid("unsupported CUDA activation extent"));
            }
        }
        Ok(Self {
            config,
            tokens: tokens as u64,
            positions,
            layers: add(config.middle_passes as u64, 2)?,
            width: config.width as u64,
            keys: config.window.unwrap_or(tokens).min(tokens - 1) as u64 + 1,
            kv_width: product(&[config.kv_heads as u64, config.head_dim as u64])?,
        })
    }

    pub(super) fn dense_graph(&self) -> Result<u64> {
        let hidden = tensor(self.positions, self.width, 4)?;
        let ff = tensor(self.positions, self.config.ff as u64, 4)?;
        let scores = tensor(product(&[self.positions, self.config.heads as u64])?, self.tokens, 4)?;
        let logits = tensor(self.positions, self.config.vocab as u64, 4)?;
        // QKV, projections, RMS, SwiGLU, scores and their saved backward operands
        // are charged at every applied depth, including shared middle passes.
        let block = sum(&[product(&[16, hidden])?, product(&[5, ff])?, product(&[3, scores])?])?;
        sum(&[
            product(&[self.layers, block])?,
            product(&[4, logits])?,
            self.forward_cache()?,
            self.tied_readout()?,
        ])
    }

    pub(super) fn forward_cache(&self) -> Result<u64> {
        // Cropped K/V views can pin QKV and rotated QK parents. Keep per-block
        // residuals and the final normalized hidden in addition.
        let parents = sum(&[
            tensor(self.positions, add(self.width, product(&[2, self.kv_width])?)?, 4)?,
            tensor(self.positions, self.width, 4)?,
            tensor(self.positions, self.kv_width, 4)?,
        ])?;
        add(
            product(&[self.layers, parents])?,
            product(&[add(self.layers, 1)?, tensor(self.positions, self.width, 4)?])?,
        )
    }

    pub(super) fn arm_graph(&self, options: &ArmOptions) -> Result<u64> {
        let twice_minus_one = product(&[2, self.layers])? - 1;
        let applications =
            if matches!(options, ArmOptions::OneCorrection { .. } | ArmOptions::DepthMixing) {
                twice_minus_one
            } else {
                self.layers
            };
        let dense = if matches!(options, ArmOptions::DepthMixing) {
            self.dense_graph()?
        } else {
            self.streaming_graph(applications)?
        };
        let packed = self.packed_attention(options, applications)?;
        let extension = match options {
            ArmOptions::AdaptiveHalting { .. } => tensor(1, self.width, 4)?,
            ArmOptions::DelayedFeedback { bottleneck }
            | ArmOptions::OneCorrection { bottleneck } => {
                let per_query = add(tensor(1, self.width, 4)?, tensor(1, *bottleneck as u64, 4)?)?;
                product(&[8, self.positions, per_query])?
            }
            ArmOptions::DepthMixing => {
                // The earlier input is still projected by the matched controls.
                let combined = tensor(self.positions, self.width, 4)?;
                let qkv =
                    tensor(self.positions, add(self.width, product(&[2, self.kv_width])?)?, 4)?;
                // Extra mixed projection and its adjoints, plus the gate/interpolation.
                let side_graph = add(product(&[7, combined])?, product(&[2, qkv])?)?;
                product(&[self.layers - 1, side_graph])?
            }
        };
        sum(&[dense, packed, extension])
    }

    fn streaming_graph(&self, applications: u64) -> Result<u64> {
        add(product(&[self.positions, self.stream_token(applications)?])?, self.tied_readout()?)
    }

    fn stream_token(&self, applications: u64) -> Result<u64> {
        let hidden = tensor(1, self.width, 4)?;
        let ff = tensor(1, self.config.ff as u64, 4)?;
        let scores = tensor(self.config.heads as u64, self.keys, 4)?;
        let logits = tensor(1, self.config.vocab as u64, 4)?;
        let parents =
            tensor(1, add(product(&[2, self.width])?, product(&[3, self.kv_width])?)?, 4)?;
        let masks = sum(&[
            product(&[3, tensor(1, self.keys, 4)?])?,
            product(&[4, tensor(1, self.keys, 1)?])?,
        ])?;
        let block = sum(&[
            product(&[17, hidden])?,
            product(&[5, ff])?,
            product(&[3, scores])?,
            parents,
            masks,
        ])?;
        add(product(&[applications, block])?, product(&[6, logits])?)
    }

    pub(super) fn evaluation(&self, options: Option<&ArmOptions>) -> Result<(u64, u64)> {
        let applications = if matches!(
            options,
            Some(ArmOptions::OneCorrection { .. } | ArmOptions::DepthMixing)
        ) {
            product(&[2, self.layers])? - 1
        } else {
            self.layers
        };
        // A streamed decode can hold independent pitched parents for every live KV row.
        // Bound its current-token workspace separately from the training graph.
        let parent_row = sum(&[
            tensor(1, add(self.width, product(&[2, self.kv_width])?)?, 4)?,
            tensor(1, self.width, 4)?,
            tensor(1, self.kv_width, 4)?,
        ])?;
        let cached_rows = product(&[self.keys, applications])?;
        let packed = product(&[
            2,
            tensor(
                product(&[self.keys, self.config.kv_heads as u64])?,
                self.config.head_dim as u64,
                4,
            )?,
        ])?;
        let extension = match options {
            Some(
                ArmOptions::DelayedFeedback { bottleneck }
                | ArmOptions::OneCorrection { bottleneck },
            ) => product(&[8, add(tensor(1, self.width, 4)?, tensor(1, *bottleneck as u64, 4)?)?])?,
            Some(ArmOptions::DepthMixing) => product(&[3, applications, parent_row])?,
            Some(ArmOptions::AdaptiveHalting { .. }) | None => 0,
        };
        Ok((
            sum(&[
                product(&[cached_rows, parent_row])?,
                self.stream_token(applications)?,
                self.tied_readout()?,
                packed,
                extension,
            ])?,
            product(&[cached_rows, 512])?,
        ))
    }

    fn tied_readout(&self) -> Result<u64> {
        // One materialized transpose for the current tied output projection.
        // Any queued repacks surviving this phase belong to the independent backend bound.
        tensor(self.width, self.config.vocab as u64, 4)
    }

    fn packed_attention(&self, options: &ArmOptions, applications: u64) -> Result<u64> {
        let rectangular = matches!(options, ArmOptions::DepthMixing);
        let rows = if rectangular { self.positions } else { self.keys };
        let operand =
            tensor(product(&[rows, self.config.kv_heads as u64])?, self.config.head_dim as u64, 4)?;
        let calls =
            if rectangular { applications } else { product(&[applications, self.positions])? };
        // Four retained operands/adjoints per application and one in-flight packed pair.
        add(product(&[4, calls, operand])?, product(&[2, operand])?)
    }

    pub(super) fn transfers(&self) -> Result<(u64, u64)> {
        let lane_count = self.positions / self.tokens;
        let indices = tensor(lane_count, self.tokens, 4)?;
        let mask = tensor(self.positions, self.tokens, 1)?;
        let ignore = tensor(lane_count, self.tokens, 1)?;
        let rope = tensor(self.tokens, self.config.head_dim as u64 / 2, 4)?;
        let rotation = tensor(self.config.head_dim as u64, self.config.head_dim as u64, 4)?;
        let readback = product(&[8, add(self.width, self.config.vocab as u64)?])?;
        let host = sum(&[
            product(&[26, self.positions])?,
            product(&[2, self.positions, self.tokens])?,
            // F32 sin/cos and rotation source plus one conversion/bounce copy.
            product(&[
                8,
                self.config.head_dim as u64,
                add(self.tokens, self.config.head_dim as u64)?,
            ])?,
            readback,
            512,
        ])?;
        let device = sum(&[product(&[2, indices])?, mask, ignore, product(&[2, rope])?, rotation])?;
        Ok((device, host))
    }
}
