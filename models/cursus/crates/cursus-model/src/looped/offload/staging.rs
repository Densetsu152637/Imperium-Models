use std::collections::BTreeMap;
use std::path::Path;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::store::burn_pack::Tensor as PackTensor;
use burn::store::{ModuleSnapshot, ModuleStore, SafetensorsStore};
use burn::tensor::{DType, Device, FloatDType, Tensor, bf16};

use crate::looped::{LoopConfig, LoopError, LoopLm};

use super::OffloadError;

pub(super) fn stage_weights(
    path: &Path,
    config: &LoopConfig,
    staging: &Device,
    primary_dtype: FloatDType,
) -> Result<LoopLm, OffloadError> {
    let mut model = LoopLm::new(config.clone(), staging)?;
    let mut store = SafetensorsStore::from_file(path);
    let tensors = store.get_all_tensors().map_err(weights_error)?;
    let mut inventory = Inventory { tensors, path: Vec::new(), matched: 0, error: None };
    model.visit(&mut inventory);
    if let Some(error) = inventory.error {
        return Err(error);
    }
    if inventory.matched != tensors.len() {
        return Err(weights_error("checkpoint contains unexpected tensors"));
    }
    // The v1 loader's shape and inventory checks remain in force while applying
    // the same mapping whose descriptors were checked above.
    let result = model.load_from(&mut store).map_err(weights_error)?;
    if !result.is_success() || !result.unused.is_empty() {
        return Err(weights_error(result));
    }
    drop(store);
    let model = model.map(&mut Widen);
    let mut validation = Validate { staging, dtype: primary_dtype, error: None };
    model.visit(&mut validation);
    if let Some(error) = validation.error {
        return Err(error);
    }
    Ok(model)
}

pub(super) fn weights_error(error: impl std::fmt::Display) -> OffloadError {
    LoopError::Weights(error.to_string()).into()
}

pub(super) fn rounded(value: f32, dtype: FloatDType) -> f32 {
    match dtype {
        FloatDType::BF16 => bf16::from_f32(value).to_f32(),
        _ => value,
    }
}

struct Inventory<'a> {
    tensors: &'a BTreeMap<String, PackTensor>,
    path: Vec<String>,
    matched: usize,
    error: Option<OffloadError>,
}

impl ModuleVisitor for Inventory<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.into());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.error.is_some() {
            return;
        }
        let name = self.path.join(".");
        let Some(tensor) = self.tensors.get(&name) else {
            self.error = Some(weights_error(format!("missing checkpoint tensor {name}")));
            return;
        };
        if tensor.shape != param.lazy_shape()
            || !matches!(tensor.dtype, DType::F32 | DType::BF16 | DType::F16)
        {
            self.error = Some(weights_error(format!(
                "checkpoint tensor {name} has an invalid shape or dtype"
            )));
            return;
        }
        self.matched += 1;
    }
}

struct Widen;

impl ModuleMapper for Widen {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|tensor| tensor.cast(FloatDType::F32))
    }
}

struct Validate<'a> {
    staging: &'a Device,
    dtype: FloatDType,
    error: Option<OffloadError>,
}

impl ModuleVisitor for Validate<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.error.is_some() {
            return;
        }
        let tensor = param.val();
        let shape = tensor.shape();
        let placed_on_cpu = tensor.device() == *self.staging;
        let data = tensor.try_into_data().map_err(weights_error).and_then(|data| {
            let values = data.as_slice::<f32>().map_err(weights_error)?;
            if shape != *data.shape()
                || !placed_on_cpu
                || values
                    .iter()
                    .any(|&weight| !weight.is_finite() || !rounded(weight, self.dtype).is_finite())
            {
                return Err(weights_error(
                    "checkpoint weight shape, placement or value is invalid",
                ));
            }
            Ok(())
        });
        self.error = data.err();
    }
}
