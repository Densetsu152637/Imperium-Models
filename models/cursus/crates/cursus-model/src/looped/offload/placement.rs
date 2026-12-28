use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use burn::backend::{Device as _, DispatchDeviceId};
use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{DType, Device, Element, FloatDType, Tensor, TensorData, bf16};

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
    (prefix.checked_data(layout).unwrap().0, suffix)
}

#[cfg(test)]
pub(super) fn reject_tied_backing_probe(
    prefix: Vec<f32>,
    layout: Layout,
    footprint: OffloadFootprint,
    device: &Device,
    hooks: &super::tests::Hooks,
) -> Result<(), OffloadError> {
    let health = PrimaryHealth::default();
    let mut boundary =
        Upload { device, health: &health, layout, footprint, bytes: 0, error: None, hooks };
    let result = boundary.tied(TiedPrefix::F32(prefix));
    assert_eq!(boundary.bytes, 0);
    result.map(drop)
}

enum TiedPrefix {
    F32(Vec<f32>),
    Bf16(Vec<bf16>),
}

impl TiedPrefix {
    fn checked_data(self, layout: Layout) -> Result<(TensorData, usize), OffloadError> {
        match self {
            Self::F32(values) => checked_tied_data(values, layout),
            Self::Bf16(values) => checked_tied_data(values, layout),
        }
    }
}

fn checked_tied_data<T: Element>(
    values: Vec<T>,
    layout: Layout,
) -> Result<(TensorData, usize), OffloadError> {
    let shape = [layout.first_cpu_id, layout.width];
    let expected = shape[0].checked_mul(shape[1]).ok_or(LoopError::Bounds)?;
    let backing = values.capacity();
    #[cfg(test)]
    let backing = if super::scoring::negative_control("split_checkpoint_placement") {
        values.len()
    } else {
        backing
    };
    if values.len() != expected || backing != expected || T::dtype() != DType::from(layout.dtype) {
        return Err(weights_error("primary tied rows must have an exactly sized owned backing"));
    }
    let backing_bytes = backing.checked_mul(size_of::<T>()).ok_or(LoopError::Bounds)?;
    Ok((TensorData::new(values, shape), backing_bytes))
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
) -> Result<(Trunk, TiedPrefix, Box<[f32]>), OffloadError> {
    let LoopLm { config, emb, lead, middle, tail, norm, identity: _ } = staged;
    let table = emb.weight.into_value();
    if table.dims() != [layout.vocab, layout.width] {
        return Err(weights_error("tied weight shape differs from the validated layout"));
    }
    let data = table.try_into_data().map_err(weights_error)?;
    let values = data.as_slice::<f32>().map_err(weights_error)?;
    let seam = layout.first_cpu_id.checked_mul(layout.width).ok_or(LoopError::Bounds)?;
    let (prefix, suffix) = values
        .split_at_checked(seam)
        .ok_or_else(|| weights_error("tied payload is shorter than its declared shape"))?;
    let suffix_size = layout.cpu_rows().checked_mul(layout.width).ok_or(LoopError::Bounds)?;
    if suffix.len() != suffix_size {
        return Err(weights_error("tied payload differs from its declared shape"));
    }
    // Both copies are independent of the full table. In BF16 the primary owns
    // a BF16 allocation from the start, rather than a converted F32 slice.
    let prefix = match layout.dtype {
        FloatDType::BF16 => TiedPrefix::Bf16(prefix.iter().copied().map(bf16::from_f32).collect()),
        _ => TiedPrefix::F32(prefix.to_vec()),
    };
    let suffix = suffix.iter().map(|&value| rounded(value, layout.dtype)).collect();
    Ok((Trunk { config, lead, middle, tail, norm }, prefix, suffix))
}

fn upload(
    trunk: Trunk,
    tied: TiedPrefix,
    mut boundary: Upload<'_>,
) -> Result<PrimaryOwned<Primary>, OffloadError> {
    let Upload { device, footprint, health, .. } = boundary;
    let tied = boundary.tied(tied)?;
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
    fn tied(&mut self, prefix: TiedPrefix) -> Result<Tensor<2>, OffloadError> {
        let (data, backing) = prefix.checked_data(self.layout)?;
        self.tensor(data, Some(backing))
    }

    fn tensor<const D: usize>(
        &mut self,
        data: TensorData,
        tied_backing: Option<usize>,
    ) -> Result<Tensor<D>, OffloadError> {
        let shape = data.shape().clone();
        let dtype = DType::from(self.layout.dtype);
        let bytes = data.bytes().len();
        if data.dtype() != dtype
            || tied_backing.is_some_and(|backing| {
                shape.as_slice() != [self.layout.first_cpu_id, self.layout.width]
                    || bytes != self.footprint.primary_tied_bytes
                    || bytes != backing
            })
        {
            return Err(weights_error("primary upload differs from the checked shard allocation"));
        }
        let total = self.bytes.checked_add(bytes).ok_or(LoopError::Bounds)?;
        if total > self.footprint.primary_weights_bytes {
            return Err(weights_error("primary upload exceeds the checked weight allocation"));
        }
        #[cfg(test)]
        self.hooks.record_upload(shape.as_slice(), dtype, bytes, tied_backing);
        let tensor = self.health.run(|| Ok(Tensor::from_data(data, (self.device, dtype))))?;
        let tensor = PrimaryOwned::new(tensor, self.health);
        #[cfg(not(test))]
        self.health.sync(self.device)?;
        #[cfg(test)]
        self.health.sync_result(|| {
            self.device.sync()?;
            self.hooks.after_placement_sync()
        })?;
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
                    self.tensor(data.convert_dtype(self.layout.dtype.into()), None)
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
