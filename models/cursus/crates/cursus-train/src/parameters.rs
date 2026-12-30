use std::collections::{BTreeMap, HashSet};

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::tensor::{Gradients, Tensor};
use cursus_model::looped::{LoopConfig, LoopLm};

use crate::{Error, Result, reason::StopReason};

pub(crate) type Values = BTreeMap<String, Tensor<1>>;

/// Serializes device seeding and the eager materialization of lazy native model parameters.
pub(crate) static MODEL_INITIALIZE: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn seeded_model(
    config: &LoopConfig,
    device: &burn::tensor::Device,
    seed: u64,
) -> Result<LoopLm> {
    seeded_model_on_device(config, seed, || Ok(device.clone())).map(|(model, _)| model)
}

pub(crate) fn seeded_model_on_device(
    config: &LoopConfig,
    seed: u64,
    make_device: impl FnOnce() -> Result<burn::tensor::Device>,
) -> Result<(LoopLm, burn::tensor::Device)> {
    let _lock =
        MODEL_INITIALIZE.lock().map_err(|_| Error::Invalid("model initialization is poisoned"))?;
    #[cfg(test)]
    crate::trainer::effects::record(|effects| effects.model_creation += 1);
    let device = make_device()?;
    #[cfg(test)]
    crate::trainer::accelerator::require_flex(&device, crate::trainer::accelerator::Call::Seed)?;
    device.seed(seed);
    let model = LoopLm::new(config.clone(), &device)?;
    let _ = weights(&model)?;
    #[cfg(test)]
    crate::trainer::accelerator::require_flex(&device, crate::trainer::accelerator::Call::Sync)?;
    device.sync().map_err(|_| Error::Stop(StopReason::DeviceLost))?;
    Ok((model, device))
}

/// Stable names of the native layout, also used by the mask and checkpoint readers before allocation.
pub(crate) fn shapes(config: &LoopConfig) -> Result<BTreeMap<String, Vec<usize>>> {
    let counts = config.weights()?;
    if counts.stored_blocks > 4098 {
        return Err(Error::Invalid("too many stored blocks"));
    }
    let mut shapes = BTreeMap::from([
        ("emb.weight".to_owned(), vec![config.vocab, config.width]),
        ("norm.gamma".to_owned(), vec![config.width]),
    ]);
    let blocks = ["lead".to_owned(), "tail".to_owned()]
        .into_iter()
        .chain((0..counts.stored_blocks - 2).map(|index| format!("middle.{index}")));
    for block in blocks {
        let width = config.width;
        let params = [
            ("n1.gamma", vec![width]),
            ("attn.qkv.weight", vec![width, width + 2 * config.kv_heads * config.head_dim]),
            ("attn.o.weight", vec![width, width]),
            ("n2.gamma", vec![width]),
            ("mlp.gate_up.weight", vec![width, 2 * config.ff]),
            ("mlp.down.weight", vec![config.ff, width]),
        ];
        shapes.extend(params.into_iter().map(|(name, shape)| (format!("{block}.{name}"), shape)));
    }
    Ok(shapes)
}

struct Reader<'a> {
    path: Vec<String>,
    all: Values,
    expected: BTreeMap<String, Vec<usize>>,
    ids: HashSet<ParamId>,
    gradients: Option<&'a Gradients>,
    error: Option<Error>,
}

impl ModuleVisitor for Reader<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into());
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.error.is_some() {
            return;
        }
        let name = self.path.join(".");
        let val = param.val();
        let shape = val.dims();
        if self.expected.remove(&name).as_deref() != Some(shape.as_slice())
            || !self.ids.insert(param.id)
        {
            self.error = Some(Error::Invalid("unexpected parameter name, alias or shape"));
            return;
        }
        let value = match self.gradients {
            Some(gradients) => val.grad(gradients),
            None => Some(val),
        };
        if let Some(value) = value {
            self.all.insert(name, value.flatten(0, D - 1));
        } else {
            self.error = Some(Error::Invalid("missing parameter gradient"));
        }
    }
}

fn read(model: &LoopLm, gradients: Option<&Gradients>) -> Result<Values> {
    let mut reader = Reader {
        path: Vec::new(),
        all: BTreeMap::new(),
        expected: shapes(model.config())?,
        ids: HashSet::new(),
        gradients,
        error: None,
    };
    model.visit(&mut reader);
    if let Some(error) = reader.error {
        return Err(error);
    }
    if !reader.expected.is_empty() {
        return Err(Error::Invalid("incomplete parameter inventory"));
    }
    Ok(reader.all)
}

pub(crate) fn weights(model: &LoopLm) -> Result<Values> {
    read(model, None)
}

pub(crate) fn grads(model: &LoopLm, gradients: &Gradients) -> Result<Values> {
    let values = read(model, Some(gradients))?;
    if !values.values().all(finite) {
        return Err(Error::Stop(StopReason::NonFiniteGradient));
    }
    Ok(values)
}

pub(crate) fn finite<const D: usize>(tensor: &Tensor<D>) -> bool {
    tensor.clone().is_finite().all().into_data().iter::<bool>().all(|finite| finite)
}

struct Setter {
    path: Vec<String>,
    values: Values,
}

impl ModuleMapper for Setter {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into());
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(new) = self.values.remove(&self.path.join(".")) else {
            return param;
        };
        let (id, old, mapper) = param.consume();
        let new = if old.is_autodiff() && !new.is_autodiff() { new.autodiff() } else { new };
        let value = new.reshape(old.dims()).detach().set_require_grad(old.is_require_grad());
        Param::from_mapped_value(id, value, mapper)
    }
}

pub(crate) fn replace(model: LoopLm, values: Values) -> Result<LoopLm> {
    let mut setter = Setter { path: Vec::new(), values };
    let model = model.map(&mut setter);
    if !setter.values.is_empty() {
        return Err(Error::Invalid("parameter replacement inventory"));
    }
    Ok(model)
}
