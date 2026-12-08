//! Shared by the growth tests (`grow.rs` on the CPU, `grow_cuda.rs` on CUDA): the tiny configs,
//! a fixed batch and the loss of a model on it.
#![allow(dead_code)]

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
use ncm_model::NcmConfig;
use ncm_model::config::{tiny_hybrid, tiny_v2};
use ncm_model::hybrid::{HybridLm, TrainPlan};

/// The tiny hybrid with a backbone of width `bb` (DeltaNet heads of 16: `bb / 16` of them) and
/// MLP width `ff`.
pub fn config(bb: usize, ff: usize) -> NcmConfig {
    NcmConfig { bb_dim: bb, bb_ff_dim: ff, ..tiny_hybrid(tiny_v2(2, 2, 4)) }
}

/// A fixed batch of tokens `[2, 6 blocks]` from a xorshift stream.
pub fn batch(device: &Device, cfg: &NcmConfig) -> Tensor<2, Int> {
    let n = 6 * cfg.hybrid.as_ref().expect("hybrid").block;
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let data: Vec<i32> = (0..2 * n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % cfg.vocab_size as u64) as i32
        })
        .collect();
    Tensor::from_data(TensorData::new(data, [2, n]), device)
}

/// The codes of `tokens` `[B * nb, Σℓ]` under `model`'s tokenizer.
pub fn codes(model: &HybridLm, tokens: &Tensor<2, Int>) -> Tensor<2, Int> {
    let [b, n] = tokens.dims();
    let l = model.config().block;
    model.tokenizer().encode(tokens.clone().reshape([b * n / l, l]))
}

/// Code loss plus token loss of `model` on `tokens` with the given block `codes`, with the
/// exact plan (no corruption, no known prefix, z-hat everywhere).
pub fn loss(model: &HybridLm, tokens: &Tensor<2, Int>, codes: &Tensor<2, Int>) -> f32 {
    let plan = TrainPlan::exact(codes.clone());
    let out = model.forward_train_targets(tokens.clone(), codes.clone(), &plan);
    let loss = model.loss_targets(&out, tokens.clone(), codes.clone(), &plan);
    let total = loss.code + loss.token;
    total.into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 loss")[0]
}

pub struct Cast(pub FloatDType);

impl ModuleMapper for Cast {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|tensor| tensor.cast(self.0))
    }
}

/// `model` in `dtype`.
pub fn cast(model: HybridLm, dtype: FloatDType) -> HybridLm {
    model.map(&mut Cast(dtype))
}
