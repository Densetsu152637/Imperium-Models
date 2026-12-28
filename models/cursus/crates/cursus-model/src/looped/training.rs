use std::ops::Range;

use burn::tensor::{
    Bool, Device, Int, Tensor, TensorData, activation::log_softmax, module::embedding,
};

use super::{LoopConfig, LoopError, LoopLm, SequenceLayout, WorkLedger};

/// One right-padded lane. A target belongs to the query immediately preceding it.
pub struct TrainingLane<'a> {
    pub tokens: &'a [usize],
    pub observed: &'a [bool],
    /// Start offsets of isolated segments. The first implicit start is zero.
    pub segment_starts: &'a [usize],
}

impl<'a> TrainingLane<'a> {
    /// Constructs a lane with one segment and an explicit shifted-target mask.
    pub fn single(tokens: &'a [usize], observed: &'a [bool]) -> Self {
        Self { tokens, observed, segment_starts: &[] }
    }
}

/// Validated rectangular IDs, attention mask and shifted observed targets.
pub struct TrainingBatch {
    config: LoopConfig,
    ids: Vec<i32>,
    labels: Vec<i32>,
    ignored: Vec<bool>,
    masked: Vec<bool>,
    shape: [usize; 2],
    observed: usize,
    legal_pairs: u128,
}

impl TrainingBatch {
    /// Validates lanes and builds the right-padded mask before touching a device.
    pub fn new(config: &LoopConfig, lanes: &[TrainingLane<'_>]) -> Result<Self, LoopError> {
        config.weights()?;
        let tokens = lanes.iter().map(|lane| lane.tokens.len()).max().ok_or(LoopError::Bounds)?;
        let n = lanes.len().checked_mul(tokens).ok_or(LoopError::Bounds)?;
        let scores = n.checked_mul(tokens).ok_or(LoopError::Bounds)?;
        if tokens < 2 || n > i32::MAX as usize || scores > i32::MAX as usize {
            return Err(LoopError::Bounds);
        }
        let mut batch = Self {
            config: config.clone(),
            ids: vec![0; n],
            labels: vec![0; n],
            ignored: vec![true; n],
            masked: vec![true; scores],
            shape: [lanes.len(), tokens],
            observed: 0,
            legal_pairs: 0,
        };
        for (index, lane) in lanes.iter().enumerate() {
            batch.populate(index, lane)?;
        }
        if batch.observed == 0 {
            return Err(LoopError::Bounds);
        }
        Ok(batch)
    }

    fn populate(&mut self, index: usize, lane: &TrainingLane<'_>) -> Result<(), LoopError> {
        let tokens = self.shape[1];
        let len = lane.tokens.len();
        if len == 0 || lane.observed.len() != len - 1 {
            return Err(LoopError::Bounds);
        }
        let mut start = 0;
        for end in lane.segment_starts.iter().copied().chain(std::iter::once(len)) {
            if end <= start || end > len {
                return Err(LoopError::Bounds);
            }
            self.segment(index, lane, start..end)?;
            start = end;
        }
        for query in len..tokens {
            // A padded row still needs a finite softmax. Its logit never contributes to loss.
            self.masked[(index * tokens + query) * tokens] = false;
        }
        Ok(())
    }

    fn segment(
        &mut self,
        index: usize,
        lane: &TrainingLane<'_>,
        range: Range<usize>,
    ) -> Result<(), LoopError> {
        let tokens = self.shape[1];
        let window = self.config.window.unwrap_or(tokens);
        for query in range.clone() {
            let id = lane.tokens[query];
            self.config.check_token(id)?;
            let row = index * tokens + query;
            self.ids[row] = id as i32;
            let first = range.start.max((query + 1).saturating_sub(window));
            self.masked[row * tokens + first..row * tokens + query + 1].fill(false);
            self.legal_pairs += (query + 1 - first) as u128;
            if query + 1 == range.end {
                if lane.observed.get(query) == Some(&true) {
                    return Err(LoopError::Config);
                }
            } else if lane.observed[query] {
                self.config.check_token(lane.tokens[query + 1])?;
                self.labels[row] = lane.tokens[query + 1] as i32;
                self.ignored[row] = false;
                self.observed += 1;
            }
        }
        Ok(())
    }

    /// The batch size and padded position count.
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    /// Number of eligible shifted targets in this batch.
    pub fn observed(&self) -> usize {
        self.observed
    }

    /// Physical padded execution is counted separately from useful legal attention pairs.
    pub fn work(&self) -> Result<WorkLedger, LoopError> {
        let [lanes, tokens] = self.shape;
        let mut work = self.config.work(
            &vec![self.config.full_schedule(); tokens],
            SequenceLayout::Uncached,
            4,
        )?;
        let lanes = lanes as u128;
        work.tokens *= self.shape[0];
        work.block_tokens *= lanes;
        work.block_weight_applications *= lanes;
        work.final_norm_applications *= lanes;
        work.embedding_lookup_values *= lanes;
        work.readout_weight_applications *= lanes;
        work.legal_pairs =
            self.legal_pairs * (self.config.middle_passes + 2) as u128 * self.config.heads as u128;
        work.score_slots *= lanes;
        work.projection_macs *= lanes;
        work.rotation_macs *= lanes;
        work.attention_macs *= lanes;
        work.readout_macs *= lanes;
        work.score_scratch_bytes *= lanes;
        work.kv_scratch_bytes *= lanes;
        work.backward_macs = work.backward_macs.map(|macs| macs * lanes);
        work.backward_shared_parameter_adds =
            work.backward_shared_parameter_adds.map(|count| count * lanes);
        Ok(work)
    }
}

/// Baseline forward result. The sum normalizes once across all microbatches.
pub struct TrainingOutput {
    pub logits: Tensor<3>,
    pub loss_sum: Tensor<1>,
}

impl LoopLm {
    /// Runs dense autodiff across all lanes with grouped causal attention.
    pub fn forward_training(&self, batch: &TrainingBatch) -> Result<TrainingOutput, LoopError> {
        if self.config() != &batch.config {
            return Err(LoopError::Config);
        }
        let [lanes, tokens] = batch.shape;
        let device = self.embedding_weight().device();
        let ids: Tensor<2, Int> =
            Tensor::from_data(TensorData::new(batch.ids.clone(), batch.shape), &device);
        let mask: Tensor<3, Bool> = Tensor::from_data(
            TensorData::new(batch.masked.clone(), [lanes, tokens, tokens]),
            &device,
        );
        let rope = self.rope(0, tokens, &device);
        let mut residual = embedding(self.embedding_weight(), ids);
        let blocks = std::iter::once(&self.lead)
            .chain((1..=self.config().middle_passes).map(|pass| self.middle(pass)))
            .chain(std::iter::once(&self.tail));
        for block in blocks {
            residual = block.forward_batch(residual, &rope, mask.clone());
        }
        let (_, logits) = self.readout(residual);
        Ok(batch.with_loss(logits, &device))
    }
}

impl TrainingBatch {
    fn with_loss(&self, logits: Tensor<3>, device: &Device) -> TrainingOutput {
        let [lanes, tokens] = self.shape;
        let labels =
            Tensor::from_data(TensorData::new(self.labels.clone(), [lanes, tokens, 1]), device);
        let ignored =
            Tensor::from_data(TensorData::new(self.ignored.clone(), [lanes, tokens, 1]), device);
        let loss_sum =
            log_softmax(logits.clone(), 2).gather(2, labels).mask_fill(ignored, 0.0).sum() * -1.0;
        TrainingOutput { logits, loss_sum }
    }
}

/// One isolated segment with its original position and validated next-token target mask.
#[derive(Clone, Copy)]
pub struct ArmSegment<'a> {
    pub lane: usize,
    pub segment: usize,
    pub start: usize,
    pub tokens: &'a [usize],
    observed: &'a [bool],
}

impl ArmSegment<'_> {
    /// A shifted target belongs to its query and is absent at the segment boundary.
    pub fn target(&self, query: usize) -> Option<usize> {
        let next = query.checked_add(1)?;
        if self.observed.get(query) == Some(&true) { self.tokens.get(next).copied() } else { None }
    }
}

/// Explicitly opt-in view borrowing the original lanes and their validated dense batch.
pub struct ArmTrainingBatch<'a> {
    batch: TrainingBatch,
    lanes: &'a [TrainingLane<'a>],
}

impl<'a> ArmTrainingBatch<'a> {
    /// Validates the baseline mask and preserves segment boundaries for token-ordered arms.
    pub fn new(config: &LoopConfig, lanes: &'a [TrainingLane<'a>]) -> Result<Self, LoopError> {
        Ok(Self { batch: TrainingBatch::new(config, lanes)?, lanes })
    }

    /// The unchanged dense loss and execution input.
    pub fn dense(&self) -> &TrainingBatch {
        &self.batch
    }

    /// Total padded position slots across the validated batch.
    pub fn shape_positions(&self) -> usize {
        let [lanes, positions] = self.batch.shape();
        lanes * positions
    }

    /// Checks that the same geometry validated the mask and will execute the lanes.
    pub fn matches_config(&self, config: &LoopConfig) -> bool {
        &self.batch.config == config
    }

    /// Independent segments in lane and then position order.
    pub fn segments(&self) -> impl Iterator<Item = ArmSegment<'a>> + '_ {
        self.lanes.iter().enumerate().flat_map(|(index, lane)| {
            let ends = lane.segment_starts.iter().copied().chain([lane.tokens.len()]);
            let starts = std::iter::once(0).chain(lane.segment_starts.iter().copied());
            starts.zip(ends).enumerate().map(move |(segment, (start, end))| ArmSegment {
                lane: index,
                segment,
                start,
                tokens: &lane.tokens[start..end],
                observed: &lane.observed[start..end - 1],
            })
        })
    }

    pub(crate) fn forward_segments<T, E: From<LoopError>>(
        &self,
        model: &LoopLm,
        mut forward: impl FnMut(ArmSegment<'_>) -> Result<(Tensor<3>, T), E>,
    ) -> Result<ArmBatchOutput<T>, E> {
        let config = model.config();
        if config != &self.batch.config {
            return Err(LoopError::Config.into());
        }
        let device = model.embedding_weight().device();
        let [lanes, width] = self.batch.shape;
        let mut logits: Vec<Vec<Tensor<3>>> = (0..lanes).map(|_| Vec::new()).collect();
        let mut receipts = Vec::new();
        for segment in self.segments() {
            let (rows, receipt) = forward(segment)?;
            if rows.dims() != [1, segment.tokens.len(), config.vocab] {
                return Err(LoopError::Bounds.into());
            }
            logits[segment.lane].push(rows);
            receipts.push(receipt);
        }
        let lanes = logits
            .into_iter()
            .zip(self.lanes)
            .map(|(mut chunks, lane)| {
                let padding = width - lane.tokens.len();
                if padding != 0 {
                    chunks.push(Tensor::zeros([1, padding, config.vocab], &device));
                }
                Tensor::cat(chunks, 1)
            })
            .collect();
        Ok(ArmBatchOutput {
            training: self.batch.with_loss(Tensor::cat(lanes, 0), &device),
            segments: receipts,
        })
    }
}

/// The original summed language-model loss and ordered per-segment arm receipts.
pub struct ArmBatchOutput<T> {
    pub training: TrainingOutput,
    pub segments: Vec<T>,
}
