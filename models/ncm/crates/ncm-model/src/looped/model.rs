use std::sync::Arc;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, RmsNorm};
use burn::tensor::{Bool, Device, Tensor, TensorData};

use crate::cache::build_mask;
use crate::fused::linear_transposed;
use crate::layers::{Rope, init_normal, rms_norm};
use crate::quant;

use super::block::DenseBlock;
use super::{LoopConfig, LoopError, MiddleWeights};

/// Output from the fully executed, uncached sequence path (batch size one).
#[derive(Debug)]
pub struct SequenceOutput {
    /// Residual stream after the lead, each middle pass, and the tail.
    pub activations: Vec<Tensor<3>>,
    /// Projected keys and values per logical application, in activation order.
    pub rows: Vec<(Tensor<4>, Tensor<4>)>,
    /// Final normalized hidden states.
    pub hidden: Tensor<3>,
    /// One logit vector per input position, predicting its next token.
    pub logits: Tensor<3>,
}

/// Dense decoder with a tied embedding and independently tracked logical depth.
#[derive(Module, Debug)]
pub struct LoopLm {
    emb: Embedding,
    pub(super) lead: DenseBlock,
    middle: Vec<DenseBlock>,
    pub(super) tail: DenseBlock,
    norm: RmsNorm,
    #[module(skip)]
    pub(super) config: LoopConfig,
    #[module(skip)]
    pub(super) identity: Arc<()>,
}

impl LoopLm {
    /// Initializes the exact dense architecture described by `config`.
    pub fn new(config: LoopConfig, device: &Device) -> Result<Self, LoopError> {
        let weights = config.weights()?;
        Ok(quant::build(None, || Self {
            emb: EmbeddingConfig::new(config.vocab, config.width)
                .with_initializer(init_normal())
                .init(device),
            lead: DenseBlock::new(&config, device),
            middle: (0..weights.stored_blocks - 2)
                .map(|_| DenseBlock::new(&config, device))
                .collect(),
            tail: DenseBlock::new(&config, device),
            norm: rms_norm(config.width, config.norm_eps, device),
            config,
            identity: Arc::new(()),
        }))
    }

    /// Validated model dimensions and depth schedule.
    pub fn config(&self) -> &LoopConfig {
        &self.config
    }

    pub(super) fn middle(&self, pass: usize) -> &DenseBlock {
        match self.config.middle_weights {
            MiddleWeights::Shared => &self.middle[0],
            MiddleWeights::Untied => &self.middle[pass - 1],
        }
    }

    pub(super) fn rope(&self, start: usize, len: usize, device: &Device) -> Rope {
        Rope::new(
            start,
            len,
            self.config.head_dim,
            self.config.rope_base,
            self.config.rope_scale,
            device,
        )
    }

    pub(super) fn embed(&self, tokens: &[usize], device: &Device) -> Tensor<3> {
        let ids: Vec<i32> = tokens.iter().map(|&token| token as i32).collect();
        self.emb.forward(Tensor::from_data(TensorData::new(ids, [1, tokens.len()]), device))
    }

    pub(super) fn embedding_weight(&self) -> Tensor<2> {
        self.emb.weight.val()
    }

    pub(super) fn readout(&self, residual: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let hidden = self.norm.forward(residual);
        let logits = linear_transposed(self.embedding_weight(), hidden.clone());
        (hidden, logits)
    }

    /// Applies every logical block to a nonempty causal sequence. Usable with autodiff.
    pub fn forward(&self, tokens: &[usize]) -> Result<SequenceOutput, LoopError> {
        if tokens.is_empty() || tokens.len() > i32::MAX as usize {
            return Err(LoopError::Bounds);
        }
        for &token in tokens {
            self.config.check_token(token)?;
        }
        let device = self.embedding_weight().device();
        let positions: Vec<i32> = (0..tokens.len() as i32).collect();
        let mask = build_mask(&device, &positions, &positions, self.config.window);
        let rope = self.rope(0, tokens.len(), &device);
        let mut residual = self.embed(tokens, &device);
        let blocks = std::iter::once(&self.lead)
            .chain((1..=self.config.middle_passes).map(|pass| self.middle(pass)))
            .chain(std::iter::once(&self.tail));
        let mut activations = Vec::with_capacity(self.config.middle_passes + 2);
        let mut rows = Vec::with_capacity(activations.capacity());
        for block in blocks {
            let (output, kv) = sequence_block(block, residual, &rope, &mask);
            residual = output;
            activations.push(residual.clone());
            rows.push(kv);
        }
        let (hidden, logits) = self.readout(residual);
        Ok(SequenceOutput { activations, rows, hidden, logits })
    }
}

type KvTensors = (Tensor<4>, Tensor<4>);

fn sequence_block(
    block: &DenseBlock,
    input: Tensor<3>,
    rope: &Rope,
    mask: &Tensor<2, Bool>,
) -> (Tensor<3>, KvTensors) {
    let projection = block.project(&input, rope);
    let key = projection.key.clone();
    let value = projection.value.clone();
    let output = block.apply(input, projection, key.clone(), value.clone(), Some(mask.clone()));
    (output, (key, value))
}
