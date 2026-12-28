use burn::module::Module;
use burn::nn::{Linear, RmsNorm};
use burn::tensor::{Bool, Device, Tensor};

use crate::layers::{Mlp, Rope, apply_rope, attend, dense_linear, rms_norm};

use super::LoopConfig;

#[derive(Debug)]
pub(super) struct Projection {
    query: Tensor<4>,
    pub(super) key: Tensor<4>,
    pub(super) value: Tensor<4>,
}

#[derive(Module, Debug)]
struct DenseAttention {
    qkv: Linear,
    o: Linear,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl DenseAttention {
    fn new(config: &LoopConfig, device: &Device) -> Self {
        let query = config.width;
        let kv = config.kv_heads * config.head_dim;
        Self {
            qkv: dense_linear(config.width, query + 2 * kv, device),
            o: dense_linear(query, config.width, device),
            heads: config.heads,
            kv_heads: config.kv_heads,
            head_dim: config.head_dim,
        }
    }

    // Keep projected rows available before attention so a cached query can select the
    // supplying pass separately for each historical position.
    fn project(&self, input: Tensor<3>, rope: &Rope) -> Projection {
        let [batch, tokens, _] = input.dims();
        let qkv = self.qkv.forward(input);
        let qk_heads = self.heads + self.kv_heads;
        let qk = qkv.clone().narrow(2, 0, qk_heads * self.head_dim);
        let qk =
            apply_rope(qk.reshape([batch, tokens, qk_heads, self.head_dim]).swap_dims(1, 2), rope);
        let value = qkv
            .narrow(2, qk_heads * self.head_dim, self.kv_heads * self.head_dim)
            .reshape([batch, tokens, self.kv_heads, self.head_dim])
            .swap_dims(1, 2);
        Projection {
            query: qk.clone().narrow(1, 0, self.heads),
            key: qk.narrow(1, self.heads, self.kv_heads),
            value,
        }
    }

    fn mix(
        &self,
        query: Tensor<4>,
        key: Tensor<4>,
        value: Tensor<4>,
        mask: Option<Tensor<2, Bool>>,
    ) -> Tensor<3> {
        let [batch, heads, tokens, head_dim] = query.dims();
        let mixed = attend(query, key, value, mask);
        self.o.forward(mixed.swap_dims(1, 2).reshape([batch, tokens, heads * head_dim]))
    }
}

#[derive(Module, Debug)]
pub(super) struct DenseBlock {
    n1: RmsNorm,
    attn: DenseAttention,
    n2: RmsNorm,
    mlp: Mlp,
}

impl DenseBlock {
    pub(super) fn new(config: &LoopConfig, device: &Device) -> Self {
        Self {
            n1: rms_norm(config.width, config.norm_eps, device),
            attn: DenseAttention::new(config, device),
            n2: rms_norm(config.width, config.norm_eps, device),
            mlp: Mlp::new(config.width, config.ff, device),
        }
    }

    pub(super) fn project(&self, input: &Tensor<3>, rope: &Rope) -> Projection {
        self.attn.project(self.n1.forward(input.clone()), rope)
    }

    pub(super) fn apply(
        &self,
        input: Tensor<3>,
        projection: Projection,
        key: Tensor<4>,
        value: Tensor<4>,
        mask: Option<Tensor<2, Bool>>,
    ) -> Tensor<3> {
        let residual = input + self.attn.mix(projection.query, key, value, mask);
        let update = self.mlp.forward(self.n2.forward(residual.clone()));
        residual + update
    }
}

impl DenseBlock {
    pub(super) fn forward_batch(
        &self,
        input: Tensor<3>,
        rope: &Rope,
        mask: Tensor<3, Bool>,
    ) -> Tensor<3> {
        let Projection { query, key, value } = self.project(&input, rope);
        let [batch, heads, tokens, dim] = query.dims();
        let [_, kv_heads, _, _] = key.dims();
        let groups = heads / kv_heads;
        let query = query.reshape([batch, kv_heads, groups * tokens, dim]);
        let mask = mask
            .repeat_dim(1, groups)
            .reshape([batch, 1, groups * tokens, tokens])
            .expand([batch, kv_heads, groups * tokens, tokens]);
        let scores = (query.matmul(key.swap_dims(2, 3)) * (1.0 / (dim as f64).sqrt()))
            .mask_fill(mask, f32::NEG_INFINITY);
        let mixed = burn::tensor::activation::softmax(scores, 3)
            .matmul(value)
            .reshape([batch, heads, tokens, dim])
            .swap_dims(1, 2)
            .reshape([batch, tokens, heads * dim]);
        let residual = input + self.attn.o.forward(mixed);
        let update = self.mlp.forward(self.n2.forward(residual.clone()));
        residual + update
    }
}
