use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use burn::backend::{Device as _, DispatchDeviceId};
use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{DType, Device, Tensor, TensorData};

use crate::looped::{LoopConfig, LoopError, LoopLm};

use super::OffloadError;
use super::health::{PrimaryHealth, PrimaryOwned};
use super::layout::{Layout, OffloadFootprint, OffloadOptions};
use super::primary::Primary;
use super::staging::{rounded, stage_weights, weights_error};

pub(super) struct Placement {
    pub primary: PrimaryOwned<Primary>,
    pub suffix: Box<[f32]>,
    pub layout: Layout,
    pub footprint: OffloadFootprint,
}

pub(super) fn load(
    path: &Path,
    config: &LoopConfig,
    options: OffloadOptions,
    staging: &Device,
    primary: &Device,
    health: &PrimaryHealth,
    #[cfg(test)] hooks: &super::tests::Hooks,
) -> Result<Placement, OffloadError> {
    let layout = Layout::new(config, options)?;
    if !is_flex(staging) || staging.is_autodiff() {
        return Err(OffloadError::Configuration("checkpoint staging requires Flex inference"));
    }
    if primary.is_autodiff() || !(is_flex(primary) || crate::fused::on_cuda(primary)) {
        return Err(OffloadError::Configuration("primary requires Flex or CUDA inference"));
    }
    let file = std::fs::metadata(path).map_err(weights_error)?;
    if !file.is_file() || LoopLm::read_checkpoint_config(path)?.as_ref() != Some(config) {
        return Err(LoopError::WeightDescriptor.into());
    }
    let footprint = layout.footprint(config, file.len())?;
    if footprint.load_host_peak_bytes > options.max_load_host_bytes {
        return Err(OffloadError::Configuration("checkpoint exceeds the host staging budget"));
    }
    let (staged, tied, suffix) = catch_unwind(AssertUnwindSafe(|| {
        let staged = stage_weights(path, config, staging, options.dtype)?;
        split_tied(staged, layout)
    }))
    .map_err(|_| weights_error("CPU staging failed while decoding checkpoint tensors"))??;
    health.run(|| {
        if !primary.supports_dtype(options.dtype) || primary.settings().float_dtype != options.dtype
        {
            return Err(OffloadError::Configuration(
                "primary device must be configured for the selected precision",
            ));
        }
        Ok(())
    })?;
    let settings = Upload {
        device: primary,
        health,
        layout,
        footprint,
        bytes: 0,
        error: None,
        #[cfg(test)]
        hooks,
    };
    let primary = upload(staged, tied, settings)?;
    Ok(Placement { primary, suffix, layout, footprint })
}

fn is_flex(device: &Device) -> bool {
    // In Burn 0.22.1 the high byte is the Dispatch backend and the low byte is
    // the backend-specific type. The enum is available even without Burn Flex.
    device.as_dispatch().to_id().type_id >> 8 == u16::from(DispatchDeviceId::Flex)
}

#[cfg(test)]
pub(super) fn tied_probe(staged: LoopLm, layout: Layout) -> (TensorData, Box<[f32]>) {
    let (_, prefix, suffix) = split_tied(staged, layout).unwrap();
    (prefix, suffix)
}

struct Trunk {
    config: LoopConfig,
    lead: crate::looped::block::DenseBlock,
    middle: Vec<crate::looped::block::DenseBlock>,
    tail: crate::looped::block::DenseBlock,
    norm: burn::nn::RmsNorm,
}

fn split_tied(
    staged: LoopLm,
    layout: Layout,
) -> Result<(Trunk, TensorData, Box<[f32]>), OffloadError> {
    let LoopLm { config, emb, lead, middle, tail, norm, identity: _ } = staged;
    let table = emb.weight.into_value();
    if table.dims() != [layout.vocab, layout.width] {
        return Err(weights_error("tied weight shape differs from the validated layout"));
    }
    let data = table.try_into_data().map_err(weights_error)?;
    let values = data.as_slice::<f32>().map_err(weights_error)?;
    let seam = layout.first_cpu_id.checked_mul(layout.width).ok_or(LoopError::Bounds)?;
    let (prefix, suffix) = values.split_at(seam);
    // Copy directly into independently sized buffers before any primary upload.
    let prefix = TensorData::new(prefix.to_vec(), [layout.first_cpu_id, layout.width])
        .convert_dtype(layout.dtype.into());
    let suffix = suffix.iter().map(|&value| rounded(value, layout.dtype)).collect();
    Ok((Trunk { config, lead, middle, tail, norm }, prefix, suffix))
}

fn upload(
    trunk: Trunk,
    tied: TensorData,
    mut boundary: Upload<'_>,
) -> Result<PrimaryOwned<Primary>, OffloadError> {
    let Upload { device, footprint, health, .. } = boundary;
    let tied = boundary.tensor::<2>(tied, true)?;
    let Trunk { config, lead, middle, tail, norm } = trunk;
    let primary = PrimaryOwned::new(
        Primary {
            config,
            identity: Arc::new(()),
            tied,
            device: device.clone(),
            lead: lead.map(&mut boundary),
            middle: middle.into_iter().map(|block| block.map(&mut boundary)).collect(),
            tail: tail.map(&mut boundary),
            norm: norm.map(&mut boundary),
        },
        health,
    );
    if let Some(error) = boundary.error {
        return Err(error);
    }
    if boundary.bytes != footprint.primary_weights_bytes {
        return Err(weights_error("uploaded weights do not cover the declared primary allocation"));
    }
    Ok(primary)
}

struct Upload<'a> {
    device: &'a Device,
    health: &'a PrimaryHealth,
    layout: Layout,
    footprint: OffloadFootprint,
    bytes: usize,
    error: Option<OffloadError>,
    #[cfg(test)]
    hooks: &'a super::tests::Hooks,
}

impl Upload<'_> {
    fn tensor<const D: usize>(
        &mut self,
        data: TensorData,
        tied: bool,
    ) -> Result<Tensor<D>, OffloadError> {
        let shape = data.shape().clone();
        let dtype = DType::from(self.layout.dtype);
        let bytes = data.bytes().len();
        if data.dtype() != dtype
            || (tied
                && (shape.as_slice() != [self.layout.first_cpu_id, self.layout.width]
                    || bytes != self.footprint.primary_tied_bytes))
        {
            return Err(weights_error("primary upload differs from the checked shard allocation"));
        }
        let total = self.bytes.checked_add(bytes).ok_or(LoopError::Bounds)?;
        if total > self.footprint.primary_weights_bytes {
            return Err(weights_error("primary upload exceeds the checked weight allocation"));
        }
        #[cfg(test)]
        self.hooks.record_upload(shape.as_slice(), dtype, bytes, tied);
        let tensor = self.health.run(|| Ok(Tensor::from_data(data, (self.device, dtype))))?;
        let tensor = PrimaryOwned::new(tensor, self.health);
        self.health.sync(self.device)?;
        if tensor.shape() != shape || tensor.device() != *self.device || tensor.dtype() != dtype {
            return Err(weights_error("primary allocation differs from uploaded tensor"));
        }
        self.bytes = total;
        Ok(tensor.into_inner())
    }
}

impl ModuleMapper for Upload<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.error.is_some() {
            return param;
        }
        param.map(|host| {
            let placed =
                host.clone().try_into_data().map_err(weights_error).and_then(|data| {
                    self.tensor(data.convert_dtype(self.layout.dtype.into()), false)
                });
            match placed {
                Ok(tensor) => tensor,
                Err(error) => {
                    self.error = Some(error);
                    host
                }
            }
        })
    }
}
