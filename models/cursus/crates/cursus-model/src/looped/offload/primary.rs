use std::sync::Arc;

use burn::nn::RmsNorm;
use burn::tensor::module::embedding;
use burn::tensor::{DType, Device, Tensor, TensorData};

use crate::fused::linear_transposed;
use crate::looped::block::DenseBlock;
use crate::looped::stream::StreamLayers;
use crate::looped::{LoopConfig, LoopState};

use super::health::{PrimaryHealth, PrimaryOwned};
use super::layout::Layout;
use super::{OffloadError, OffloadStats};

pub(super) struct Primary {
    pub config: LoopConfig,
    pub identity: Arc<()>,
    pub lead: DenseBlock,
    pub middle: Vec<DenseBlock>,
    pub tail: DenseBlock,
    pub norm: RmsNorm,
    pub tied: Tensor<2>,
    pub device: Device,
}

impl Primary {
    pub fn layers(&self) -> StreamLayers<'_> {
        StreamLayers {
            config: &self.config,
            lead: &self.lead,
            middle: &self.middle,
            tail: &self.tail,
        }
    }

    pub fn embed(&self, token: usize) -> Tensor<3> {
        let id = TensorData::new(vec![token as i32], [1, 1]);
        embedding(self.tied.clone(), Tensor::from_data(id, &self.device))
    }

    pub fn upload_embedding(&self, row: Vec<f32>, layout: Layout) -> Tensor<3> {
        let dtype = DType::from(layout.dtype);
        let data = TensorData::new(row, [1, 1, layout.width]).convert_dtype(dtype);
        Tensor::from_data(data, (&self.device, dtype))
    }

    pub fn new_state(&self, request: u64, limit: usize) -> Result<LoopState, OffloadError> {
        Ok(LoopState::new(&self.config, &self.identity, request, limit, || {
            (self.device.clone(), self.tied.dtype())
        })?)
    }

    pub fn check_state(&self, state: &LoopState) -> Result<(), OffloadError> {
        Ok(state.check_placement(&self.identity, &self.device, self.tied.dtype())?)
    }

    pub fn hidden_to_host(
        &self,
        hidden: &Tensor<3>,
        layout: Layout,
        health: &PrimaryHealth,
    ) -> Result<Vec<f32>, OffloadError> {
        self.read_row(
            hidden,
            layout.width,
            layout.dtype.into(),
            health,
            #[cfg(test)]
            None,
        )
    }

    pub fn project(
        &self,
        hidden: &Tensor<3>,
        layout: Layout,
        health: &PrimaryHealth,
        stats: &mut OffloadStats,
        #[cfg(test)] hooks: &super::tests::Hooks,
    ) -> Result<Vec<f32>, OffloadError> {
        #[cfg(test)]
        health.run(|| hooks.before_primary_compute())?;
        let logits = health.run(|| Ok(linear_transposed(self.tied.clone(), hidden.clone())))?;
        let logits = PrimaryOwned::new(logits, health);
        stats.primary_projections = stats.primary_projections.saturating_add(1);
        let result = self.read_row(
            &logits,
            layout.first_cpu_id,
            layout.dtype.into(),
            health,
            #[cfg(test)]
            Some(hooks),
        )?;
        stats.logit_downloads = stats.logit_downloads.saturating_add(1);
        #[cfg(test)]
        health.run(|| hooks.after_primary_read())?;
        Ok(result)
    }

    fn read_row(
        &self,
        tensor: &Tensor<3>,
        width: usize,
        dtype: DType,
        health: &PrimaryHealth,
        #[cfg(test)] hooks: Option<&super::tests::Hooks>,
    ) -> Result<Vec<f32>, OffloadError> {
        self.check_row_tensor(tensor, width, dtype)?;
        let data = health.read(tensor)?;
        if data.shape().as_slice() != [1, 1, width] || data.dtype() != dtype {
            return Err(OffloadError::Transfer("readback shape or dtype differs".into()));
        }
        let values = health.materialize(data)?;
        #[cfg(test)]
        if let Some(hooks) = hooks {
            health.transfer(|| hooks.after_primary_transfer())?;
        }
        if values.len() != width || values.iter().any(|value| !value.is_finite()) {
            return Err(OffloadError::Transfer("readback row is incomplete or nonfinite".into()));
        }
        Ok(values)
    }

    pub fn check_row_tensor(
        &self,
        tensor: &Tensor<3>,
        width: usize,
        dtype: DType,
    ) -> Result<(), OffloadError> {
        if tensor.dims() != [1, 1, width]
            || tensor.dtype() != dtype
            || tensor.device() != self.device
        {
            return Err(OffloadError::Transfer(
                "primary row shape, dtype or device differs".into(),
            ));
        }
        Ok(())
    }
}
