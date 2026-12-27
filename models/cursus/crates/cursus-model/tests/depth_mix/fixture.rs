use std::collections::BTreeMap;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::tensor::{Device, Gradients, Int, Tensor, TensorData};
use cursus_model::looped::{LoopConfig, MiddleWeights};

pub const IDS: [usize; 5] = [2, 11, 5, 13, 3];
pub const GRADIENT: (f32, f32) = (1e-5, 1e-3);
pub const FORWARD: (f32, f32) = (2e-4, 1e-3);

pub fn config(passes: usize, window: Option<usize>) -> LoopConfig {
    LoopConfig {
        vocab: 17,
        width: 8,
        heads: 2,
        kv_heads: 1,
        head_dim: 4,
        ff: 12,
        middle_passes: passes,
        middle_weights: MiddleWeights::Untied,
        window,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-6,
    }
}

pub fn token_ids(ids: &[usize], device: &Device) -> Tensor<2, Int> {
    let values: Vec<_> = ids.iter().map(|&id| id as i32).collect();
    Tensor::from_data(TensorData::new(values, [1, ids.len()]), device)
}

pub fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.clone().into_data().try_into_vec::<f32>().unwrap()
}

pub fn comparison_bound(expected: f32, (absolute, relative): (f32, f32)) -> f32 {
    absolute + relative * expected.abs()
}

pub fn close(got: &[f32], want: &[f32], tolerance: (f32, f32), label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    for (index, (&actual, &expected)) in got.iter().zip(want).enumerate() {
        let bound = comparison_bound(expected, tolerance);
        assert!(
            actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= bound,
            "{label}[{index}] = {actual}, expected {expected} within {bound}",
        );
    }
}

pub fn tensor_close<const D: usize>(got: &Tensor<D>, want: &Tensor<D>) {
    assert_eq!(got.dims(), want.dims());
    close(&values(got), &values(want), FORWARD, "tensor");
}

pub fn different<const D: usize>(got: &Tensor<D>, want: &Tensor<D>) -> bool {
    values(got).into_iter().zip(values(want)).any(|(a, b)| (a - b).abs() > 2e-4)
}

pub fn init<M: Module>(model: M, device: &Device, poison: Option<&str>) -> M {
    model.map(&mut Initialize { path: Vec::new(), device, poison })
}

struct Initialize<'a> {
    path: Vec<String>,
    device: &'a Device,
    poison: Option<&'a str>,
}

impl ModuleMapper for Initialize<'_> {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let name = self.path.join(".");
        let shape = param.shape().dims::<D>();
        let mut state = name
            .bytes()
            .fold(0x811c_9dc5_u32, |hash, byte| hash.wrapping_mul(16_777_619) ^ u32::from(byte));
        let poison = self.poison.is_some_and(|prefix| name.starts_with(prefix));
        let data: Vec<f32> = (0..shape.into_iter().product())
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = ((state >> 8) as f32) / 16_777_216.0;
                let value =
                    if name.ends_with(".gamma") { 0.85 + 0.3 * unit } else { (unit - 0.5) * 0.44 };
                if poison { 0.17 - 1.5 * value } else { value }
            })
            .collect();
        Param::from_tensor(Tensor::from_data(TensorData::new(data, shape), self.device))
    }
}

pub fn gradients(model: &impl Module, grad: &Gradients) -> BTreeMap<String, Vec<f32>> {
    let mut collector = GradientVisitor { grad, path: Vec::new(), values: BTreeMap::new() };
    model.visit(&mut collector);
    collector.values
}

struct GradientVisitor<'a> {
    grad: &'a Gradients,
    path: Vec<String>,
    values: BTreeMap<String, Vec<f32>>,
}

impl ModuleVisitor for GradientVisitor<'_> {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let key = self.path.join(".");
        let value = param.val().grad(self.grad).unwrap_or_else(|| panic!("missing {key} gradient"));
        assert!(self.values.insert(key, values(&value)).is_none());
    }
}
