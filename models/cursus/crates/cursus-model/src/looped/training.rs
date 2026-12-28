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

    /// Refuses raw lane dimensions before allocating the rectangular attention mask.
    pub fn new_bounded(
        config: &LoopConfig,
        lanes: &'a [TrainingLane<'a>],
        capacity: [usize; 2],
    ) -> Result<Self, LoopError> {
        let [batch, positions] = capacity;
        if lanes.len() > batch || lanes.iter().any(|lane| lane.tokens.len() > positions) {
            return Err(LoopError::Bounds);
        }
        Self::new(config, lanes)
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

#[cfg(test)]
pub(crate) fn assert_named_gradients(
    model: &LoopLm,
    actual: &burn::tensor::Gradients,
    oracle: &burn::tensor::Gradients,
) {
    use burn::module::{Module, ModuleVisitor, Param};

    struct Compare<'a> {
        path: Vec<String>,
        actual: &'a burn::tensor::Gradients,
        oracle: &'a burn::tensor::Gradients,
    }

    impl ModuleVisitor for Compare<'_> {
        fn enter_module(&mut self, name: &str, _: &str) {
            self.path.push(name.to_owned());
        }

        fn exit_module(&mut self, _: &str, _: &str) {
            self.path.pop();
        }

        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let name = self.path.join(".");
            let value = param.val();
            let read = |gradients| {
                value
                    .grad(gradients)
                    .unwrap_or_else(|| panic!("missing gradient for {name}"))
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap()
            };
            let (actual, oracle) = (read(self.actual), read(self.oracle));
            assert_eq!(actual.len(), oracle.len(), "{name}");
            for (index, (actual, oracle)) in actual.into_iter().zip(oracle).enumerate() {
                assert!(
                    (actual - oracle).abs() <= 1e-4,
                    "{name}[{index}]: {actual} versus {oracle}"
                );
            }
        }
    }

    model.visit(&mut Compare { path: Vec::new(), actual, oracle });
}

#[cfg(test)]
mod arm_oracles {
    use burn::tensor::activation::sigmoid;

    use super::super::{
        MiddleWeights,
        block::DenseBlock,
        depth_mix::{DepthMix, MixMode},
    };
    use super::*;
    use crate::halting::{
        AdaptivePolicy, AffineScore, DecisionRule, DepthBounds, FrozenScorer, GainEstimator,
        HaltingArm, HaltingMode,
    };
    use crate::layers::Rope;

    type Row = (Tensor<4>, Tensor<4>);

    fn config(shared: bool) -> LoopConfig {
        LoopConfig {
            vocab: 11,
            width: 4,
            heads: 2,
            kv_heads: 1,
            head_dim: 2,
            ff: 6,
            middle_passes: 2,
            middle_weights: if shared { MiddleWeights::Shared } else { MiddleWeights::Untied },
            window: Some(2),
            rope_base: 10_000.0,
            rope_scale: 1.0,
            norm_eps: 1e-6,
        }
    }

    fn matches<const D: usize>(actual: &Tensor<D>, oracle: &Tensor<D>) {
        let actual = actual.to_data().try_into_vec::<f32>().unwrap();
        let oracle = oracle.to_data().try_into_vec::<f32>().unwrap();
        assert_eq!(actual.len(), oracle.len());
        for (a, b) in actual.iter().zip(oracle) {
            assert!((a - b).abs() <= 1e-4, "{a} differs from explicit oracle {b}");
        }
    }

    fn apply(
        block: &DenseBlock,
        residual: Tensor<3>,
        rope: &Rope,
        past: impl Iterator<Item = Row>,
    ) -> (Tensor<3>, Row) {
        let own = block.project(&residual, rope);
        let current = (own.key.clone(), own.value.clone());
        let (keys, values): (Vec<_>, Vec<_>) = past.chain([current.clone()]).unzip();
        let output = block.apply(residual, own, Tensor::cat(keys, 2), Tensor::cat(values, 2), None);
        (output, current)
    }

    fn explicit_exit(
        model: &LoopLm,
        ids: &[usize],
        policy: &AdaptivePolicy,
    ) -> (Tensor<3>, Vec<usize>) {
        let device = model.embedding_weight().device();
        let mut tape: Vec<Vec<Row>> = Vec::new();
        let mut logits = Vec::new();
        let mut depths = Vec::new();
        for (position, &id) in ids.iter().enumerate() {
            let last = position.saturating_sub(1);
            let history = &tape[last..];
            let rope = model.rope(position, 1, &device);
            let embed = model.embed(&[id], &device);
            let (stem, lead) =
                apply(&model.lead, embed, &rope, history.iter().map(|rows| rows[0].clone()));
            let sources = history.iter().map(|rows| rows[1].clone());
            let (probe, row) = apply(model.middle(1), stem, &rope, sources);
            let mut rows = vec![lead, row];
            let features = probe.to_data().try_into_vec::<f32>().unwrap();
            let head = &policy.scorer.signed;
            let signed = features
                .iter()
                .zip(&head.weights)
                .fold(head.bias, |sum, (&x, &w)| sum + f64::from(x) * w);
            let (residual, depth) = if signed > 0.0 {
                let sources = history.iter().map(|rows| rows[2.min(rows.len() - 2)].clone());
                let (deep, row) = apply(model.middle(2), probe, &rope, sources);
                rows.push(row);
                (deep, 2)
            } else {
                (probe, 1)
            };
            depths.push(depth);
            let sources = history.iter().map(|rows| rows.last().unwrap().clone());
            let (tail, row) = apply(&model.tail, residual, &rope, sources);
            rows.push(row);
            tape.push(rows);
            logits.push(model.readout(tail).1);
        }
        (Tensor::cat(logits, 1), depths)
    }

    fn split_policy(model: &LoopLm, ids: &[usize]) -> AdaptivePolicy {
        let state = model.new_state(11, ids.len()).unwrap();
        let shallow = model.stage(&state, ids[0], 1).unwrap();
        let read = |fork: &super::super::DepthFork| {
            fork.traces().last().unwrap().activation.to_data().try_into_vec::<f32>().unwrap()
        };
        let a = read(&shallow);
        let (prefix, _) = model.finish(shallow, 1).unwrap();
        let b = read(&model.stage(&prefix, ids[1], 1).unwrap());
        let difference: Vec<_> =
            a.iter().zip(&b).map(|(&a, &b)| f64::from(b) - f64::from(a)).collect();
        let norm = difference.iter().map(|value| value * value).sum::<f64>();
        assert!(norm > 0.0);
        let weights: Vec<_> = difference.iter().map(|value| value * 4.0 / norm).collect();
        let bias = a
            .into_iter()
            .zip(b)
            .zip(&weights)
            .map(|((a, b), w)| -0.5 * w * (f64::from(a) + f64::from(b)))
            .sum();
        let zero = || AffineScore { bias: 0.0, weights: vec![0.0; weights.len()] };
        let [repair, damage, later] = [zero(), zero(), zero()];
        AdaptivePolicy {
            bounds: DepthBounds { probe: 1, fallback: 2, continuation: 2 },
            rule: DecisionRule {
                estimator: GainEstimator::Signed,
                state_weight: 0.0,
                price_per_pass: 0.0,
            },
            scorer: FrozenScorer { signed: AffineScore { bias, weights }, repair, damage, later },
        }
    }

    #[test]
    fn arm_training_parity_explicit_mixed_depth_unroll() {
        let device = Device::flex().autodiff();
        let cfg = config(true);
        let model = LoopLm::new(cfg.clone(), &device).unwrap();
        let ids = [1, 3, 7, 2];
        let lanes = [TrainingLane::single(&ids, &[true, false, true])];
        let batch = ArmTrainingBatch::new(&cfg, &lanes).unwrap();
        let policy = split_policy(&model, &ids);
        let arm = HaltingArm::new(&model, HaltingMode::Adaptive(policy.clone())).unwrap();
        let native = arm.forward_training(&batch).unwrap();
        let depths: Vec<_> = native.segments[0].iter().map(|exit| exit.depth).collect();
        assert_eq!(depths[..2], [1, 2]);
        let (expected, independent_depths) = explicit_exit(&model, &ids, &policy);
        assert_eq!(depths, independent_depths);
        matches(&native.training.logits, &expected);
        let native_grad = native.training.loss_sum.backward();
        let expected_grad = masked_oracle(expected.clone(), &ids).backward();
        assert_named_gradients(&model, &native_grad, &expected_grad);
        for cut in 0..=ids.len() {
            let mut state = arm.new_state(10, ids.len() + 1).unwrap();
            let first = arm.prefill(&mut state, &ids[..cut]).unwrap();
            let prefix = state.snapshot();
            let edit = arm.step(&mut state, 5).unwrap();
            let mut tokens = ids[..cut].to_vec();
            tokens.push(5);
            let alternative = explicit_exit(&model, &tokens, &policy).0;
            matches(&edit.token.logits, &alternative.narrow(1, cut, 1));
            state.restore(&prefix).unwrap();
            let last = arm.prefill(&mut state, &ids[cut..]).unwrap();
            let rows = first.into_iter().chain(last).map(|out| out.token.logits).collect();
            matches(&Tensor::cat(rows, 1), &expected);
        }
    }

    fn masked_oracle(logits: Tensor<3>, ids: &[usize]) -> Tensor<1> {
        let device = logits.device();
        [0, 2]
            .into_iter()
            .map(|query| {
                let label = Tensor::from_data(
                    TensorData::new(vec![ids[query + 1] as i32], [1, 1, 1]),
                    &device,
                );
                -log_softmax(logits.clone().narrow(1, query, 1), 2).gather(2, label).sum()
            })
            .reduce(|a, b| a + b)
            .unwrap()
    }

    fn explicit_mix(model: &LoopLm, ids: &[usize], scale: Tensor<1>) -> Tensor<3> {
        let device = model.embedding_weight().device();
        let rope = model.rope(0, ids.len(), &device);
        let ids_i32: Vec<_> = (0..ids.len() as i32).collect();
        let mask = crate::cache::build_mask(&device, &ids_i32, &ids_i32, model.config().window);
        let mut residual = model.embed(ids, &device);
        let mut earlier: Option<Tensor<3>> = None;
        for block in [&model.lead, model.middle(1), model.middle(2), &model.tail] {
            let query = block.project(&residual, &rope);
            let (key, value) = match earlier.take() {
                Some(prior) => {
                    let change = residual.clone() - prior.clone();
                    let weight =
                        sigmoid(change.clone().mean_dim(2) * scale.clone().reshape([1, 1, 1]));
                    let blended = block.project(&(prior + change * weight), &rope);
                    (blended.key, blended.value)
                }
                None => (query.key.clone(), query.value.clone()),
            };
            earlier = Some(residual.clone());
            residual = block.apply(residual, query, key, value, Some(mask.clone()));
        }
        model.readout(residual).1
    }

    #[test]
    fn arm_training_parity_explicit_gain_unroll() {
        let device = Device::flex().autodiff();
        let cfg = config(false);
        let model = LoopLm::new(cfg.clone(), &device).unwrap();
        let ids = [1, 3, 7, 2];
        let lanes = [TrainingLane::single(&ids, &[true, false, true])];
        let batch = ArmTrainingBatch::new(&cfg, &lanes).unwrap();
        let primary = Tensor::full([1], 1.25, &device).require_grad();
        let independent = Tensor::full([1], 1.25, &device).require_grad();
        let mix = DepthMix::new(&model, MixMode::Gated).with_gain(primary.clone()).unwrap();
        let native = mix.forward_training(&batch).unwrap();
        let expected = explicit_mix(&model, &ids, independent.clone());
        matches(&native.training.logits, &expected);
        let actual = native.training.loss_sum.backward();
        let oracle = masked_oracle(expected.clone(), &ids).backward();
        assert_named_gradients(&model, &actual, &oracle);
        let actual_grad = primary.grad(&actual).unwrap();
        let reference_grad = independent.grad(&oracle).unwrap();
        matches(&actual_grad, &reference_grad);
        assert!(reference_grad.into_scalar::<f32>().abs() > 0.0);
        for cut in 0..=ids.len() {
            let mut state = mix.new_state(10, ids.len() + 1).unwrap();
            let first = mix.prefill(&mut state, &ids[..cut]).unwrap();
            let prefix = state.snapshot();
            let edit = mix.step(&mut state, 5).unwrap();
            let mut tokens = ids[..cut].to_vec();
            tokens.push(5);
            let alternative = explicit_mix(&model, &tokens, Tensor::full([1], 1.25, &device));
            matches(&edit.output.logits, &alternative.narrow(1, cut, 1));
            state.restore(&prefix).unwrap();
            let last = mix.prefill(&mut state, &ids[cut..]).unwrap();
            let rows = first.into_iter().chain(last).map(|out| out.output.logits).collect();
            matches(&Tensor::cat(rows, 1), &expected);
        }
    }
}
