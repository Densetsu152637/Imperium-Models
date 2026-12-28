use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::tensor::{Device, Gradients, Tensor, TensorData};
use cursus_model::draft::DraftHead;
use cursus_model::looped::{LoopConfig, LoopLm, MiddleWeights};

pub(super) const VOCAB: usize = 32;
pub(super) const WIDTH: usize = 2;
pub(super) const TOP: usize = 20;
pub(super) const REJECT: usize = 21;

pub(super) fn model(device: &Device) -> LoopLm {
    let config = LoopConfig {
        vocab: VOCAB,
        width: WIDTH,
        heads: 1,
        kv_heads: 1,
        head_dim: WIDTH,
        ff: 4,
        middle_passes: 1,
        middle_weights: MiddleWeights::Shared,
        window: Some(8),
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-5,
    };
    LoopLm::new(config, device).unwrap().map(&mut Fixed { path: Vec::new(), head: false })
}

pub(super) fn fixed_head(head: DraftHead) -> DraftHead {
    head.map(&mut Fixed { path: Vec::new(), head: true })
}

struct Fixed {
    path: Vec<String>,
    head: bool,
}

impl ModuleMapper for Fixed {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into());
    }

    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let path = self.path.join(".");
        let old = param.val();
        let dims = old.dims();
        let size: usize = dims.into_iter().product();
        let data: Vec<f32> = match (self.head, path.as_str()) {
            (false, "emb.weight") => (0..VOCAB)
                .flat_map(|id| match id {
                    TOP => [2.0, 0.0],
                    REJECT => [-2.0, 0.0],
                    _ => [0.25 + 0.003 * id as f32, 0.0],
                })
                .collect(),
            (true, "output.weight") => (0..VOCAB * WIDTH)
                .map(|i| if i % VOCAB == REJECT && i < VOCAB { 3.0 } else { 0.0 })
                .collect(),
            (true, _) => vec![0.2; size],
            (false, _) if path.ends_with(".gamma") => vec![1.0; size],
            (false, _) => (0..size).map(|i| 0.001 * (i + 1) as f32).collect(),
        };
        let next = Tensor::from_data(TensorData::new(data, dims), &old.device());
        Param::initialized(param.id, next.set_require_grad(old.is_require_grad()))
    }
}

pub(super) fn mask(ids: &[usize]) -> Box<[bool]> {
    (0..VOCAB).map(|id| ids.contains(&id)).collect()
}

pub(super) fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_into_vec().unwrap()
}

pub(super) fn head_parameter(head: &DraftHead, name: &str) -> Vec<f32> {
    let mut probe = Probe { path: Vec::new(), name, found: None, gradients: None };
    head.visit(&mut probe);
    probe.found.unwrap()
}

pub(super) fn head_derivative(head: &DraftHead, name: &str, gradients: &Gradients) -> Vec<f32> {
    let mut probe = Probe { path: Vec::new(), name, found: None, gradients: Some(gradients) };
    head.visit(&mut probe);
    probe.found.unwrap()
}

struct Probe<'a> {
    path: Vec<String>,
    name: &'a str,
    found: Option<Vec<f32>>,
    gradients: Option<&'a Gradients>,
}

impl ModuleVisitor for Probe<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into());
    }

    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.path.join(".") == self.name {
            let value = param.val();
            self.found = match self.gradients {
                Some(gradients) => value.grad(gradients).map(values),
                None => Some(values(value)),
            };
        }
    }
}
