use cursus_model::looped::LoopConfig;

use crate::{
    Error, Result,
    arms::{ArmOptions, selected::Position},
};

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
        // Current and candidate weights, flattened readers, accumulated gradients and
        // both pairs of moments, plus a policy reserve of ten trainable-sized scratch copies.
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
        if batch == 0 || tokens == 0 {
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

    fn parents(&self, positions: u64) -> Result<u64> {
        let qkv = tensor(positions, add(self.width, product(&[2, self.kv_width])?)?, 4)?;
        let qk_rows =
            product(&[positions, add(self.config.heads as u64, self.config.kv_heads as u64)?])?;
        let qk = tensor(qk_rows, self.config.head_dim as u64, 4)?;
        add(qkv, qk)
    }

    pub(super) fn forward_cache(&self) -> Result<u64> {
        // Each layer can retain a QKV parent and a separately rotated QK parent.
        // Keep corresponding adjoints, residual outputs and final normalized hidden.
        let parents = product(&[2, self.layers, self.parents(self.positions)?])?;
        add(parents, product(&[add(self.layers, 1)?, tensor(self.positions, self.width, 4)?])?)
    }

    pub(super) fn arm_graph(
        &self,
        options: &ArmOptions,
        positions: &[Position],
    ) -> Result<(u64, u64)> {
        if matches!(options, ArmOptions::DepthMixing) {
            return self.mixed_documents(positions);
        }
        let applications = self.applications(Some(options))?;
        let table_pairs = product(&[self.positions, Self::stream_table_pairs(Some(options))])?;
        let (rotary_device, rotary_host) = self.rotary(1, table_pairs)?;
        let packed = self.packed_attention(self.keys, product(&[self.positions, applications])?)?;
        let extension = match options {
            ArmOptions::AdaptiveHalting { .. } => tensor(1, self.width, 4)?,
            ArmOptions::DelayedFeedback { bottleneck }
            | ArmOptions::OneCorrection { bottleneck } => {
                product(&[self.positions, self.feedback(*bottleneck)?])?
            }
            ArmOptions::DepthMixing => 0,
        };
        let token = add(self.stream_token(applications)?, self.tied_readout()?)?;
        let padded_logits = self.padded_loss()?;
        Ok((
            sum(&[
                product(&[self.positions, token])?,
                packed,
                extension,
                rotary_device,
                padded_logits,
            ])?,
            rotary_host,
        ))
    }

    fn mixed_documents(&self, positions: &[Position]) -> Result<(u64, u64)> {
        // The padded loss joins every document graph. A shard can be sampled in any
        // lane, so bound each lane by the worst complete signed document layout.
        let (mut device, mut host) = (0, 0);
        for lane in positions {
            let (lane_device, lane_host) =
                lane.document_masks().try_fold((0, 0), |(device, host), mask| {
                    let segment = Self::new(self.config, [1, mask.len() + 1])?;
                    let (segment_device, segment_host) = segment.mixed_document()?;
                    Ok::<_, Error>((add(device, segment_device)?, add(host, segment_host)?))
                })?;
            device = device.max(lane_device);
            host = host.max(lane_host);
        }
        let lanes = self.positions / self.tokens;
        Ok((add(self.padded_loss()?, product(&[lanes, device])?)?, product(&[lanes, host])?))
    }

    fn mixed_document(&self) -> Result<(u64, u64)> {
        let applications = product(&[2, self.layers])? - 1;
        let attention = self.packed_attention(self.positions, applications)?;
        let hidden = tensor(self.positions, self.width, 4)?;
        let extension = product(&[
            self.layers - 1,
            add(product(&[7, hidden])?, product(&[2, self.parents(self.positions)?])?)?,
        ])?;
        let rotary = self.rotary(self.tokens, 1)?;
        let transfer = self.transfers()?;
        Ok((
            sum(&[self.dense_graph()?, attention, extension, rotary.0, transfer.0])?,
            add(rotary.1, transfer.1)?,
        ))
    }

    fn padded_loss(&self) -> Result<u64> {
        // Per-segment logits remain in their graphs while lane concatenations,
        // padding, joint loss, log probabilities and adjoints occupy the padded ABI.
        product(&[6, tensor(self.positions, self.config.vocab as u64, 4)?])
    }

    fn applications(&self, options: Option<&ArmOptions>) -> Result<u64> {
        if matches!(options, Some(ArmOptions::OneCorrection { .. } | ArmOptions::DepthMixing)) {
            Ok(product(&[2, self.layers])? - 1)
        } else {
            Ok(self.layers)
        }
    }

    fn stream_table_pairs(options: Option<&ArmOptions>) -> u64 {
        match options {
            Some(ArmOptions::AdaptiveHalting { .. }) => 3, // stage, advance and tail
            None => 2,                                     // dense streamed stage and tail
            Some(
                ArmOptions::DelayedFeedback { .. }
                | ArmOptions::OneCorrection { .. }
                | ArmOptions::DepthMixing,
            ) => 1,
        }
    }

    fn feedback(&self, bottleneck: usize) -> Result<u64> {
        product(&[8, add(tensor(1, self.width, 4)?, tensor(1, bottleneck as u64, 4)?)?])
    }

    fn stream_token(&self, applications: u64) -> Result<u64> {
        let hidden = tensor(1, self.width, 4)?;
        let ff = tensor(1, self.config.ff as u64, 4)?;
        let scores = tensor(self.config.heads as u64, self.keys, 4)?;
        let logits = tensor(1, self.config.vocab as u64, 4)?;
        let masks = sum(&[
            product(&[3, tensor(1, self.keys, 4)?])?,
            product(&[4, tensor(1, self.keys, 1)?])?,
        ])?;
        let block = sum(&[
            product(&[17, hidden])?,
            product(&[5, ff])?,
            product(&[3, scores])?,
            product(&[2, self.parents(1)?])?,
            masks,
        ])?;
        add(product(&[applications, block])?, product(&[6, logits])?)
    }

    pub(super) fn evaluation(&self, options: Option<&ArmOptions>) -> Result<(u64, u64)> {
        let applications = self.applications(options)?;
        // Evaluation may retain separate CUDA rows and transfer tables across calls.
        // Keep the entire signed pad in the table count, even though work is streamed.
        let cached_rows = product(&[self.keys, applications])?;
        let parent_row = self.parents(1)?;
        let rotary = self.rotary(1, product(&[self.tokens, Self::stream_table_pairs(options)])?)?;
        let packed = product(&[2, self.attention_operand(self.keys)?])?;
        let extension = match options {
            Some(
                ArmOptions::DelayedFeedback { bottleneck }
                | ArmOptions::OneCorrection { bottleneck },
            ) => self.feedback(*bottleneck)?,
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
                rotary.0,
            ])?,
            add(product(&[cached_rows, 512])?, rotary.1)?,
        ))
    }

    fn tied_readout(&self) -> Result<u64> {
        tensor(self.width, self.config.vocab as u64, 4)
    }

    fn attention_operand(&self, rows: u64) -> Result<u64> {
        tensor(product(&[rows, self.config.kv_heads as u64])?, self.config.head_dim as u64, 4)
    }

    fn packed_attention(&self, rows: u64, calls: u64) -> Result<u64> {
        let operand = self.attention_operand(rows)?;
        add(product(&[4, calls, operand])?, product(&[2, operand])?)
    }

    pub(super) fn rotary(&self, rows: u64, copies: u64) -> Result<(u64, u64)> {
        let width = self.config.head_dim as u64;
        // Cosine and sine are independent full-width F32 allocations, each with
        // source bytes and one conversion or upload bounce. Only R is cached.
        Ok((product(&[2, copies, tensor(rows, width, 4)?])?, product(&[16, copies, rows, width])?))
    }

    pub(super) fn transfers(&self) -> Result<(u64, u64)> {
        let lane_count = self.positions / self.tokens;
        let indices = tensor(lane_count, self.tokens, 4)?;
        let mask = tensor(self.positions, self.tokens, 1)?;
        let ignore = tensor(lane_count, self.tokens, 1)?;
        let width = self.config.head_dim as u64;
        let rotation = tensor(width, width, 4)?;
        let readback = product(&[8, add(self.width, self.config.vocab as u64)?])?;
        let host = sum(&[
            product(&[26, self.positions])?,
            product(&[2, self.positions, self.tokens])?,
            product(&[8, width, width])?,
            readback,
            512,
        ])?;
        let device = sum(&[product(&[2, indices])?, mask, ignore, rotation])?;
        Ok((device, host))
    }
}
