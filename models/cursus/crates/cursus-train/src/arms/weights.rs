use std::collections::BTreeMap;

use burn::tensor::{Device, Gradients, Tensor, TensorData};
use cursus_model::looped::{LoopConfig, feedback::FeedbackWeights};

use super::{ArmOptions, ArmSpec};
use crate::{
    Error, Result,
    manifest::Adam,
    parameters::{Values, finite},
    state::{Rng, StopReason},
    step::{Optimizer, update},
};

const DOWN: &str = "feedback.down";
const UP: &str = "feedback.up";
const GAIN: &str = "mix.gain";

pub(crate) type Inventory = BTreeMap<String, Vec<usize>>;

pub(super) fn inventory(spec: &ArmSpec, config: &LoopConfig) -> Inventory {
    let width = config.width;
    match spec.options {
        ArmOptions::AdaptiveHalting { .. } => Inventory::new(),
        ArmOptions::DelayedFeedback { bottleneck } | ArmOptions::OneCorrection { bottleneck } => {
            Inventory::from([
                (DOWN.into(), vec![width, bottleneck]),
                (UP.into(), vec![bottleneck, width]),
            ])
        }
        ArmOptions::DepthMixing => Inventory::from([(GAIN.into(), vec![1])]),
    }
}

#[derive(Clone)]
pub(crate) struct ArmWeights {
    pub values: Values,
}

impl ArmWeights {
    pub fn initialized(inventory: &Inventory, seed: u64, device: &Device) -> Self {
        let mut rng = Rng { state: seed, draws: 0 };
        let values = inventory
            .iter()
            .map(|(name, shape)| {
                let size: usize = shape.iter().product();
                let value = if name == GAIN {
                    Tensor::ones([1], device)
                } else {
                    let data: Vec<_> = (0..size)
                        .map(|_| {
                            let unit = (rng.draw() >> 40) as f32 / ((1 << 24) as f32);
                            (unit - 0.5) * 0.25
                        })
                        .collect();
                    Tensor::from_data(TensorData::new(data, [size]), device)
                };
                (name.clone(), value.require_grad())
            })
            .collect();
        Self { values }
    }

    pub fn feedback(&self, width: usize, rank: usize) -> FeedbackWeights {
        FeedbackWeights {
            down: self.values[DOWN].clone().reshape([width, rank]),
            up: self.values[UP].clone().reshape([rank, width]),
        }
    }

    pub fn detached(&self) -> Self {
        Self {
            values: self
                .values
                .iter()
                .map(|(name, tensor)| {
                    (name.clone(), tensor.clone().detach().set_require_grad(false))
                })
                .collect(),
        }
    }

    /// Borrows the current values through the inner inference backend.
    pub fn inference(&self) -> Self {
        Self {
            values: self
                .values
                .iter()
                .map(|(name, tensor)| (name.clone(), tensor.clone().without_autodiff()))
                .collect(),
        }
    }

    pub fn gain(&self) -> Tensor<1> {
        self.values[GAIN].clone()
    }

    pub fn accumulate(&self, gradients: &Gradients, active: bool, into: &mut Values) -> Result<()> {
        for (name, value) in &self.values {
            let gradient = match (active, value.grad(gradients)) {
                (false, None) => continue,
                (true, Some(gradient)) if finite(&gradient) => gradient,
                (true, Some(_)) => return Err(Error::Stop(StopReason::NonFiniteGradient)),
                _ => return Err(Error::Invalid("conditional arm gradient inventory")),
            };
            let sum = match into.remove(name) {
                Some(old) => old + gradient,
                None => gradient,
            };
            into.insert(name.clone(), sum);
        }
        Ok(())
    }

    pub fn update(
        &self,
        optimizer: &Optimizer,
        gradients: Values,
        targets: u128,
        config: Adam,
        rate: f64,
    ) -> Result<(Self, Optimizer)> {
        let mut next = self.clone();
        let mut moments = optimizer.clone();
        for (name, gradient) in gradients {
            let old = self.values.get(&name).ok_or(Error::Invalid("arm optimizer inventory"))?;
            let (weight, state) = update(
                old.clone().detach(),
                gradient * (1.0 / targets as f64),
                optimizer.get(&name),
                config,
                rate,
            )?;
            next.values.insert(name.clone(), weight.detach().require_grad());
            moments.insert(name, state);
        }
        Ok((next, moments))
    }
}
