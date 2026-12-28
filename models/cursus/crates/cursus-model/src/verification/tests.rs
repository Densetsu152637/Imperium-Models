mod arms;
mod scores;
mod slots;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor, TensorData};

use crate::looped::{CachedToken, KvRow, LoopConfig, LoopLm, TokenTrace};

use super::{Control, Request, Sampling, Verify};

const PROMPT: [usize; 3] = [2, 1, 3];
const LOOP_SPEC: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../experiments/princeps-loop/pair-v1.json"
));

fn loop_config() -> LoopConfig {
    let pair: serde_json::Value = serde_json::from_str(LOOP_SPEC).unwrap();
    serde_json::from_value(pair["shared_config"].clone()).unwrap()
}

struct FixedWeights<'a> {
    device: &'a Device,
    offset: usize,
}

impl ModuleMapper for FixedWeights<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.shape().dims::<D>();
        let start = self.offset;
        self.offset += shape.into_iter().product::<usize>();
        let data: Vec<_> = (start..self.offset)
            .map(|index| {
                let value = (index.wrapping_mul(29).wrapping_add(index / 19) % 71) as f32 / 165.0;
                if D == 1 { 0.8 + value } else { value - 0.21 }
            })
            .collect();
        Param::initialized(param.id, Tensor::from_data(TensorData::new(data, shape), self.device))
    }
}

fn model(config: LoopConfig, device: &Device) -> LoopLm {
    LoopLm::new(config, device).unwrap().map(&mut FixedWeights { device, offset: 0 })
}

struct AxisWeights<'a> {
    device: &'a Device,
    path: Vec<String>,
}

impl ModuleMapper for AxisWeights<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let name = self.path.join(".");
        let shape = param.shape().dims::<D>();
        let len = shape.into_iter().product();
        let data: Vec<f32> = match name.as_str() {
            "emb.weight" => vec![-2.0, 0.0, -1.0, 0.0, 1.0, 0.0, 2.0, 0.0],
            _ if name.ends_with(".attn.qkv.weight") => {
                vec![0.25, 0.0, 0.35, 0.0, 1.0, 0.0, 0.0, 0.25, 0.0, 0.35, 0.0, 1.0]
            }
            _ if name.ends_with(".gamma") => vec![1.0; len],
            _ => vec![0.0; len],
        };
        Param::initialized(param.id, Tensor::from_data(TensorData::new(data, shape), self.device))
    }
}

// The residual is along one axis, with a negative sign for IDs 0 and 1. Projections
// produce actual K/V rows, while zero residual updates preserve the analytic sign/order.
fn axis_model(device: &Device) -> LoopLm {
    let cfg = LoopConfig { vocab: 4, width: 2, heads: 1, head_dim: 2, ff: 4, ..loop_config() };
    LoopLm::new(cfg, device).unwrap().map(&mut AxisWeights { device, path: Vec::new() })
}

fn request(limit: usize) -> Request {
    Request { id: 71, max_positions: limit, draft_limit: 4, sampling: Sampling::Greedy }
}

fn greedy_control(vocab: usize) -> Control {
    Control::new(vec![true; vocab].into_boxed_slice(), None, None)
}

fn only(vocab: usize, id: usize) -> Box<[bool]> {
    (0..vocab).map(|token| token == id).collect()
}

fn options(budget: usize, bonus: bool) -> Verify {
    Verify { budget, bonus }
}

fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    let values = tensor.clone().into_data().try_into_vec::<f32>().unwrap();
    assert!(values.iter().all(|value| value.is_finite()));
    values
}

fn same_row(got: &KvRow, want: &KvRow) {
    assert_eq!(got.tag, want.tag);
    assert_eq!(values(&got.key), values(&want.key), "retained key payload diverged");
    assert_eq!(values(&got.value), values(&want.value), "retained value payload diverged");
}

fn same_token(got: &CachedToken, want: &CachedToken) {
    assert_eq!(got.schedule, want.schedule);
    assert_eq!(got.middle.len(), want.middle.len());
    same_row(&got.lead, &want.lead);
    for (got, want) in got.middle.iter().zip(&want.middle) {
        same_row(got, want);
    }
    same_row(&got.tail, &want.tail);
}

fn same_trace(got: &TokenTrace, want: &TokenTrace) {
    assert_eq!(got.schedule, want.schedule);
    assert_eq!(values(&got.logits), values(&want.logits));
    assert_eq!(values(&got.hidden), values(&want.hidden));
    assert_eq!(got.blocks.len(), want.blocks.len());
    for (got, want) in got.blocks.iter().zip(&want.blocks) {
        assert_eq!(got.visible, want.visible);
        assert_eq!(got.score_shape, want.score_shape);
        assert_eq!(values(&got.activation), values(&want.activation));
        same_row(&got.row, &want.row);
        assert_eq!(got.sources.len(), want.sources.len());
        for (got, want) in got.sources.iter().zip(&want.sources) {
            same_row(got, want);
        }
    }
}

/// Independent serial greedy comparator. Ascending ID is the secondary sort key.
fn oracle_id(row: &[f32], legal: &[bool]) -> usize {
    (0..row.len())
        .filter(|&id| legal[id])
        .min_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then_with(|| a.cmp(&b)))
        .unwrap()
}
