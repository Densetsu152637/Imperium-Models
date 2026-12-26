//! Explicit unroll using the existing attention and cache primitives.

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, RmsNorm};
use burn::tensor::{Bool, Device, Tensor, TensorData};
use ncm_model::cache::KvCache;
use ncm_model::layers::{Attention, Mlp, Rope, rms_norm};
use ncm_model::looped::{LoopConfig, SequenceOutput};

use super::fixture::{tensor_close, token_tensor};

pub type Kv = (Tensor<4>, Tensor<4>);

#[derive(Module, Debug)]
pub struct RefBlock {
    n1: RmsNorm,
    attn: Attention,
    n2: RmsNorm,
    mlp: Mlp,
}

impl RefBlock {
    pub fn new(cfg: &LoopConfig, device: &Device) -> Self {
        Self {
            n1: rms_norm(cfg.width, cfg.norm_eps, device),
            attn: Attention::new(
                cfg.width,
                cfg.heads,
                cfg.kv_heads,
                cfg.head_dim,
                cfg.window,
                device,
            ),
            n2: rms_norm(cfg.width, cfg.norm_eps, device),
            mlp: Mlp::new(cfg.width, cfg.ff, device),
        }
    }

    fn finish(&self, residual: Tensor<3>) -> Tensor<3> {
        residual.clone() + self.mlp.forward(self.n2.forward(residual))
    }

    fn sequence(&self, input: Tensor<3>, rope: &Rope, mask: &Tensor<2, Bool>) -> Tensor<3> {
        let normalized = self.n1.forward(input.clone());
        let mixed = self.attn.forward_masked(normalized, rope, Some(mask.clone()));
        self.finish(input + mixed)
    }

    pub fn token(
        &self,
        input: Tensor<3>,
        rope: &Rope,
        past: &[&Kv],
        cfg: &LoopConfig,
    ) -> (Tensor<3>, Kv) {
        let mut cache =
            KvCache::new(1, cfg.kv_heads, cfg.head_dim, past.len() + 1, None, &input.device());
        if !past.is_empty() {
            cache.write(
                Tensor::cat(past.iter().map(|row| row.0.clone()).collect(), 2),
                Tensor::cat(past.iter().map(|row| row.1.clone()).collect(), 2),
            );
        }
        let mixed = self.attn.forward(self.n1.forward(input.clone()), rope, Some(&mut cache));
        let (key, value) = cache.view();
        (
            self.finish(input + mixed),
            (key.narrow(2, past.len(), 1), value.narrow(2, past.len(), 1)),
        )
    }
}

#[derive(Module, Debug)]
pub struct Oracle {
    emb: Embedding,
    pub lead: RefBlock,
    pub middle: Vec<RefBlock>,
    pub tail: RefBlock,
    norm: RmsNorm,
}

pub struct Unroll {
    pub activations: Vec<Tensor<3>>,
    pub hidden: Tensor<3>,
    pub logits: Tensor<3>,
}

pub fn assert_unroll(got: &SequenceOutput, expected: &Unroll) {
    assert_eq!(got.activations.len(), expected.activations.len());
    for (actual, reference) in got.activations.iter().zip(&expected.activations) {
        tensor_close(actual, reference);
    }
    tensor_close(&got.hidden, &expected.hidden);
    tensor_close(&got.logits, &expected.logits);
}

impl Oracle {
    pub fn new(cfg: &LoopConfig, device: &Device) -> Self {
        Self {
            emb: EmbeddingConfig::new(cfg.vocab, cfg.width).init(device),
            lead: RefBlock::new(cfg, device),
            middle: (0..cfg.middle_passes).map(|_| RefBlock::new(cfg, device)).collect(),
            tail: RefBlock::new(cfg, device),
            norm: rms_norm(cfg.width, cfg.norm_eps, device),
        }
    }

    pub fn embed(&self, ids: &[usize], device: &Device) -> Tensor<3> {
        self.emb.forward(token_tensor(ids, device))
    }

    pub fn readout(&self, activation: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let hidden = self.norm.forward(activation);
        let logits = hidden.clone().matmul(self.emb.weight.val().transpose().unsqueeze_dim(0));
        (hidden, logits)
    }

    pub fn full(&self, ids: &[usize], cfg: &LoopConfig, device: &Device) -> Unroll {
        let rope = Rope::new(0, ids.len(), cfg.head_dim, cfg.rope_base, cfg.rope_scale, device);
        let window = cfg.window.unwrap_or(ids.len());
        let mask: Vec<_> = (0..ids.len())
            .flat_map(|query| (0..ids.len()).map(move |key| key > query || query - key >= window))
            .collect();
        let mask = Tensor::from_data(TensorData::new(mask, [ids.len(), ids.len()]), device);
        let lead = self.lead.sequence(self.embed(ids, device), &rope, &mask);
        let mut activations = vec![lead];
        for block in &self.middle {
            let input = activations.last().unwrap().clone();
            activations.push(block.sequence(input, &rope, &mask));
        }
        let tail = self.tail.sequence(activations.last().unwrap().clone(), &rope, &mask);
        let (hidden, logits) = self.readout(tail.clone());
        activations.push(tail);
        Unroll { activations, hidden, logits }
    }
}
