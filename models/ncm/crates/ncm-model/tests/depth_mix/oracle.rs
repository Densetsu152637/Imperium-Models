//! Independent explicit unroll with separate Q/K/V linear slices.

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, RmsNorm};
use burn::tensor::activation::sigmoid;
use burn::tensor::{Bool, Device, Tensor, TensorData};
use ncm_model::layers::{Mlp, Rope, apply_rope, attend, dense_linear, rms_norm};
use ncm_model::looped::{LoopConfig, MiddleWeights, SequenceOutput};

use super::fixture::token_ids;

type Kv = (Tensor<4>, Tensor<4>);

#[derive(Clone, Copy)]
pub enum Routing {
    Mean,
    Gate,
    FrozenGateGradient,
}

#[derive(Module, Debug)]
struct ReferenceAttention {
    qkv: Linear,
    o: Linear,
}

#[derive(Module, Debug)]
struct ReferenceBlock {
    n1: RmsNorm,
    attn: ReferenceAttention,
    n2: RmsNorm,
    mlp: Mlp,
}

impl ReferenceBlock {
    fn new(config: &LoopConfig, device: &Device) -> Self {
        let width = config.width;
        let kv = config.kv_heads * config.head_dim;
        Self {
            n1: rms_norm(width, config.norm_eps, device),
            attn: ReferenceAttention {
                qkv: dense_linear(width, width + 2 * kv, device),
                o: dense_linear(width, width, device),
            },
            n2: rms_norm(width, config.norm_eps, device),
            mlp: Mlp::new(width, config.ff, device),
        }
    }

    fn forward(
        &self,
        ordinary: Tensor<3>,
        kv_input: Tensor<3>,
        config: &LoopConfig,
        rope: &Rope,
        mask: &Tensor<2, Bool>,
    ) -> (Tensor<3>, Kv) {
        let [batch, positions, width] = ordinary.dims();
        let kv = config.kv_heads * config.head_dim;
        let shape = [batch, positions, config.kv_heads, config.head_dim];
        let weight = self.attn.qkv.weight.val();
        let q_weight = weight.clone().narrow(1, 0, width);
        let k_weight = weight.clone().narrow(1, width, kv);
        let v_weight = weight.narrow(1, width + kv, kv);

        let q = self.n1.forward(ordinary.clone()).matmul(q_weight.unsqueeze_dim(0));
        let q = q.reshape([batch, positions, config.heads, config.head_dim]).swap_dims(1, 2);
        let q = apply_rope(q, rope);
        let kv_input = self.n1.forward(kv_input);
        let k = kv_input.clone().matmul(k_weight.unsqueeze_dim(0)).reshape(shape).swap_dims(1, 2);
        let k = apply_rope(k, rope);
        let v = kv_input.matmul(v_weight.unsqueeze_dim(0)).reshape(shape).swap_dims(1, 2);
        let context = attend(q, k.clone(), v.clone(), Some(mask.clone()));
        let context = context.swap_dims(1, 2).reshape([batch, positions, width]);
        let after_attention = ordinary + self.attn.o.forward(context);
        let mlp = self.mlp.forward(self.n2.forward(after_attention.clone()));
        (after_attention + mlp, (k, v))
    }
}

#[derive(Module, Debug)]
pub struct Reference {
    emb: Embedding,
    lead: ReferenceBlock,
    middle: Vec<ReferenceBlock>,
    tail: ReferenceBlock,
    norm: RmsNorm,
}

impl Reference {
    pub fn new(config: &LoopConfig, device: &Device) -> Self {
        let stored_middle = match config.middle_weights {
            MiddleWeights::Shared => 1,
            MiddleWeights::Untied => config.middle_passes,
        };
        Self {
            emb: EmbeddingConfig::new(config.vocab, config.width).init(device),
            lead: ReferenceBlock::new(config, device),
            middle: (0..stored_middle)
                .map(|_| ReferenceBlock::new(config, device))
                .collect(),
            tail: ReferenceBlock::new(config, device),
            norm: rms_norm(config.width, config.norm_eps, device),
        }
    }

    pub fn forward(
        &self,
        ids: &[usize],
        config: &LoopConfig,
        device: &Device,
        routing: Routing,
    ) -> SequenceOutput {
        let len = ids.len();
        let window = config.window.unwrap_or(len);
        let mask: Vec<_> = (0..len)
            .flat_map(|q| (0..len).map(move |k| !(q.saturating_sub(window - 1)..=q).contains(&k)))
            .collect();
        let mask = Tensor::from_data(TensorData::new(mask, [len, len]), device);
        let rope = Rope::new(0, len, config.head_dim, config.rope_base, config.rope_scale, device);

        let embed = self.emb.forward(token_ids(ids, device));
        let (lead, lead_kv) = self.lead.forward(embed.clone(), embed.clone(), config, &rope, &mask);
        let mut inputs = vec![embed];
        let mut activations = vec![lead];
        let mut rows = vec![lead_kv];
        let middle = self.middle.iter().cycle().take(config.middle_passes);
        for block in middle.chain(std::iter::once(&self.tail)) {
            let current = activations.last().unwrap().clone();
            let earlier = inputs.last().unwrap().clone();
            let kv_input = blend(current.clone(), earlier, routing);
            let (output, kv) = block.forward(current.clone(), kv_input, config, &rope, &mask);
            inputs.push(current);
            activations.push(output);
            rows.push(kv);
        }
        let hidden = self.norm.forward(activations.last().unwrap().clone());
        let logits = hidden.clone().matmul(self.emb.weight.val().transpose().unsqueeze_dim(0));
        SequenceOutput { activations, rows, hidden, logits }
    }
}

fn blend(current: Tensor<3>, earlier: Tensor<3>, routing: Routing) -> Tensor<3> {
    if matches!(routing, Routing::Mean) {
        return current * 0.5 + earlier * 0.5;
    }

    // Reduce the two inputs independently to check the router as well as the blend.
    let weight = sigmoid(current.clone().mean_dim(2) - earlier.clone().mean_dim(2));
    let weight = match routing {
        Routing::FrozenGateGradient => weight.detach(),
        _ => weight,
    };
    current * weight.clone() + earlier * (weight.neg() + 1.0)
}
