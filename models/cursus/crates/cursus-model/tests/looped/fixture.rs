use std::collections::{BTreeMap, HashSet};

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::tensor::{Device, Gradients, Int, Tensor, TensorData};
use cursus_model::looped::{LoopConfig, MiddleWeights};

pub const IDS: [usize; 5] = [2, 11, 5, 13, 3];
pub const FORWARD: (f32, f32) = (2e-4, 1e-3);
pub const GRADIENT: (f32, f32) = (1e-5, 1e-3);

pub fn config(depth: usize, window: Option<usize>, middle_weights: MiddleWeights) -> LoopConfig {
    LoopConfig {
        vocab: 17,
        width: 8,
        heads: 2,
        kv_heads: 1,
        head_dim: 4,
        ff: 12,
        middle_passes: depth,
        middle_weights,
        window,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-6,
    }
}

pub fn token_tensor(ids: &[usize], device: &Device) -> Tensor<2, Int> {
    let ids: Vec<_> = ids.iter().map(|&id| id as i32).collect();
    let len = ids.len();
    Tensor::from_data(TensorData::new(ids, [1, len]), device)
}

pub fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.clone().into_data().try_into_vec::<f32>().expect("f32 values")
}

pub fn close(got: &[f32], want: &[f32], (absolute, relative): (f32, f32), label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    for (index, (&actual, &expected)) in got.iter().zip(want).enumerate() {
        let bound = absolute + relative * expected.abs();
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

pub fn distinguishable(left: &Tensor<3>, right: &Tensor<3>) -> bool {
    let (absolute, relative) = FORWARD;
    values(left).into_iter().zip(values(right)).any(|(a, b)| {
        a.is_finite() && b.is_finite() && (a - b).abs() > absolute + relative * b.abs()
    })
}

fn ordinary_name(name: &str) -> String {
    let block = name.strip_prefix("stack.blocks.").and_then(|suffix| suffix.split_once('.'));
    if let Some((index, field)) = block {
        let destination = match index {
            "0" => "lead",
            "1" => "middle.0",
            "2" => "tail",
            _ => panic!("unexpected block {index} in the three-block baseline"),
        };
        return match field.strip_prefix("attn.Attention.") {
            Some(projection) => format!("{destination}.attn.{projection}"),
            None => format!("{destination}.{field}"),
        };
    }
    name.strip_prefix("stack.").unwrap_or(name).to_owned()
}

fn parameter_name(path: &[String], tie_middle: bool) -> String {
    let name = ordinary_name(&path.join("."));
    let middle = name.strip_prefix("middle.").and_then(|rest| rest.split_once('.'));
    if tie_middle && let Some((_, suffix)) = middle {
        return format!("middle.0.{suffix}");
    }
    name
}

struct Assignment<'a> {
    path: Vec<String>,
    device: &'a Device,
    tie_middle: bool,
    replacements: Option<&'a BTreeMap<String, Vec<f32>>>,
}

impl ModuleMapper for Assignment<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let name = parameter_name(&self.path, self.tie_middle);
        let shape = param.shape().dims::<D>();
        let data = match self.replacements {
            Some(replacements) => replacements[&name].clone(),
            None => deterministic(&name, shape.into_iter().product()),
        };
        Param::from_tensor(Tensor::from_data(TensorData::new(data, shape), self.device))
    }
}

fn deterministic(name: &str, len: usize) -> Vec<f32> {
    let mut state = name
        .bytes()
        .fold(0x811c_9dc5_u32, |hash, byte| hash.wrapping_mul(16_777_619) ^ u32::from(byte));
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = ((state >> 8) as f32) / 16_777_216.0;
            if name.ends_with(".gamma") { 0.85 + 0.3 * unit } else { (unit - 0.5) * 0.44 }
        })
        .collect()
}

pub fn initialized<M: Module>(module: M, device: &Device, tie_middle: bool) -> M {
    module.map(&mut Assignment { path: Vec::new(), device, tie_middle, replacements: None })
}

pub fn assigned<M: Module>(
    module: M,
    device: &Device,
    replacements: &BTreeMap<String, Vec<f32>>,
) -> M {
    module.map(&mut Assignment {
        path: Vec::new(),
        device,
        tie_middle: true,
        replacements: Some(replacements),
    })
}

#[derive(Default)]
struct Inventory<'a> {
    path: Vec<String>,
    ids: HashSet<ParamId>,
    values: BTreeMap<String, Vec<f32>>,
    gradients: Option<&'a Gradients>,
}

impl ModuleVisitor for Inventory<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let key = self.path.join(".");
        assert!(self.ids.insert(param.id), "parameter id reused at {key}");
        let tensor = match self.gradients {
            None => param.val(),
            Some(grads) => {
                let value = param.val();
                assert!(value.is_require_grad(), "untracked parameter {key}");
                value.grad(grads).unwrap_or_else(|| panic!("missing gradient at {key}"))
            }
        };
        assert!(self.values.insert(key, values(&tensor)).is_none(), "duplicate parameter path");
    }
}

pub type Parameters = BTreeMap<String, Vec<f32>>;

pub fn token_baseline_inventory(module: &cursus_model::TokenLm) -> Parameters {
    let mut canonical = Parameters::new();
    for (path, values) in inventory(module, None) {
        assert!(canonical.insert(ordinary_name(&path), values).is_none(), "{path}");
    }
    canonical
}

pub fn inventory(module: &impl Module, gradients: Option<&Gradients>) -> Parameters {
    let mut visitor = Inventory { gradients, ..Inventory::default() };
    module.visit(&mut visitor);
    visitor.values
}
