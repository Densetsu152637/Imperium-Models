use std::path::PathBuf;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, FloatDType, Tensor, TensorData};
use tempfile::TempDir;

use crate::looped::{LoopConfig, LoopLm, MiddleWeights, Schedule};

use super::Hooks;
use crate::looped::offload::{OffloadLm, OffloadOptions, VocabularyPlacement};

pub const VOCAB: usize = 7;
pub const WIDTH: usize = 4;
pub const SUFFIX: usize = 3;
pub const SEAM: usize = VOCAB - SUFFIX;
pub const IDS: [usize; 4] = [0, SEAM - 1, SEAM, VOCAB - 1];
pub const TIED: [[f32; WIDTH]; VOCAB] = [
    [2.0, 0.30, -0.10, 0.20],
    [0.0, 2.10, 0.30, -0.10],
    [0.2, -0.20, 2.00, 0.10],
    [-0.1, 0.20, 0.10, 2.20],
    [-2.3, -0.10, 0.18, 0.13],
    [-0.2, -2.15, 0.28, 0.10],
    [0.13, 0.20, -2.02, 0.27],
];

pub struct Fixture {
    pub directory: TempDir,
    pub path: PathBuf,
    pub config: LoopConfig,
    pub device: Device,
    pub schedule: Schedule,
}

impl Fixture {
    pub fn new(middle_weights: MiddleWeights) -> Self {
        Self::with_tied(middle_weights, TIED)
    }

    pub fn with_tied(middle_weights: MiddleWeights, tied: [[f32; WIDTH]; VOCAB]) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("weights.safetensors");
        let config = LoopConfig {
            vocab: VOCAB,
            width: WIDTH,
            heads: 1,
            kv_heads: 1,
            head_dim: WIDTH,
            ff: 5,
            middle_passes: 3,
            middle_weights,
            window: Some(3),
            rope_base: 10_000.0,
            rope_scale: 1.0,
            norm_eps: 1e-6,
        };
        let schedule = match middle_weights {
            MiddleWeights::Shared => Schedule { readout: 1, executed: 2 },
            MiddleWeights::Untied => config.full_schedule(),
        };
        let device = Device::flex();
        LoopLm::new(config.clone(), &device)
            .unwrap()
            .map(&mut Assign { path: Vec::new(), tied })
            .save_checkpoint(&path)
            .unwrap();
        Self { directory, path, config, device, schedule }
    }

    pub fn ordinary(&self) -> LoopLm {
        LoopLm::load_checkpoint(&self.path, FloatDType::F32, &self.device).unwrap()
    }

    pub fn options(&self, placement: VocabularyPlacement) -> OffloadOptions {
        OffloadOptions {
            placement,
            schedule: self.schedule,
            dtype: FloatDType::F32,
            max_load_host_bytes: 1024 * 1024,
        }
    }

    pub fn mixed(&self, placement: VocabularyPlacement, hooks: Hooks) -> OffloadLm {
        OffloadLm::load(
            &self.path,
            &self.config,
            self.options(placement),
            &self.device,
            &self.device,
            hooks,
        )
        .unwrap_or_else(|error| panic!("mixed load failed: {error}"))
    }
}

struct Assign {
    path: Vec<String>,
    tied: [[f32; WIDTH]; VOCAB],
}

impl ModuleMapper for Assign {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.into());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let name = self.path.join(".");
        let phase = name.bytes().map(usize::from).sum::<usize>();
        param.map(|tensor| {
            let dims = tensor.dims();
            let size = dims.iter().product::<usize>();
            let values = match name.as_str() {
                "emb.weight" => self.tied.into_iter().flatten().collect(),
                name if name.ends_with(".gamma") => vec![1.0; size],
                _ => (0..size)
                    .map(|index| ((phase + index * 3) % 13) as f32 * 0.006 - 0.036)
                    .collect(),
            };
            assert_eq!(values.len(), size);
            Tensor::from_data(TensorData::new(values, dims), &tensor.device())
        })
    }
}

pub fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.clone().into_data().try_into_vec::<f32>().unwrap()
}

pub fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(actual.is_finite() && expected.is_finite());
        let tolerance = 1e-5 + 1e-4 * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "row {index}: {actual} differs from {expected} by more than {tolerance}"
        );
    }
}
