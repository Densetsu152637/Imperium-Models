use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor, TensorData};

use super::{FeedbackWeights, LoopConfig, LoopLm, MiddleWeights};

pub fn config(window: Option<usize>) -> LoopConfig {
    LoopConfig {
        vocab: 17,
        width: 8,
        heads: 2,
        kv_heads: 1,
        head_dim: 4,
        ff: 12,
        middle_passes: 2,
        middle_weights: MiddleWeights::Untied,
        window,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-6,
    }
}

struct Initialize<'a> {
    device: &'a Device,
    path: Vec<String>,
}

impl ModuleMapper for Initialize<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.shape().dims::<D>();
        let name = self.path.join(".");
        let mut key = name
            .bytes()
            .fold(2_166_136_261_u32, |acc, byte| acc.wrapping_mul(16_777_619) ^ u32::from(byte));
        let data: Vec<_> = (0..shape.into_iter().product::<usize>())
            .map(|_| {
                key = key.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let fraction = (key >> 8) as f32 / 16_777_216.0;
                if name.ends_with(".gamma") {
                    0.87 + 0.26 * fraction
                } else {
                    0.5 * (fraction - 0.5)
                }
            })
            .collect();
        Param::from_tensor(Tensor::from_data(TensorData::new(data, shape), self.device))
    }
}

pub fn model(config: LoopConfig, device: &Device) -> LoopLm {
    LoopLm::new(config, device).unwrap().map(&mut Initialize { device, path: Vec::new() })
}

pub fn weights(device: &Device, zero: bool) -> FeedbackWeights {
    weights_with_bottleneck(device, 6, zero)
}

pub fn weights_with_bottleneck(device: &Device, bottleneck: usize, zero: bool) -> FeedbackWeights {
    let down: Vec<_> = (0..8 * bottleneck).map(|i| ((i * 11 % 23) as f32 - 11.0) / 31.0).collect();
    let up: Vec<_> = (0..8 * bottleneck)
        .map(|i| if zero { 0.0 } else { ((i * 7 % 29) as f32 - 14.0) / 29.0 })
        .collect();
    FeedbackWeights {
        down: Tensor::from_data(TensorData::new(down, [8, bottleneck]), device),
        up: Tensor::from_data(TensorData::new(up, [bottleneck, 8]), device),
    }
}

pub fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.clone().into_data().try_into_vec::<f32>().expect("f32 fixture")
}

pub fn close(got: &[f32], want: &[f32], abs: f32, rel: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    for (i, (&actual, &expected)) in got.iter().zip(want).enumerate() {
        let limit = abs + rel * expected.abs();
        let difference = (actual - expected).abs();
        assert!(difference <= limit, "{label}[{i}] {actual} vs {expected} within {limit}");
    }
}

pub fn assert_tensor<const D: usize>(got: &Tensor<D>, want: &Tensor<D>) {
    assert_eq!(got.dims(), want.dims());
    close(&values(got), &values(want), 2e-4, 1e-3, "forward");
}
