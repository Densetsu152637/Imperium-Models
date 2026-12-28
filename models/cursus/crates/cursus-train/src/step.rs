use std::collections::BTreeMap;

use burn::tensor::Tensor;
use cursus_model::looped::{LoopLm, TrainingBatch};

use crate::{
    Error, Result,
    ledger::Work,
    manifest::{Adam, Selection},
    parameters::{Values, finite, grads, replace, weights},
    state::StopReason,
};

#[derive(Clone)]
pub(crate) struct Moments {
    pub first: Tensor<1>,
    pub second: Tensor<1>,
    pub time: u64,
}

pub(crate) type Optimizer = BTreeMap<String, Moments>;

#[derive(Default)]
pub(crate) struct Accumulated {
    pub work: Work,
    values: Values,
}

impl Accumulated {
    pub fn add(&mut self, model: &LoopLm, batch: &TrainingBatch) -> Result<()> {
        let mut forward_work = Work::default();
        forward_work.add_batch(batch)?;
        let backward_macs = std::mem::take(&mut forward_work.backward_macs);
        self.work.add(forward_work);
        let forward = model.forward_training(batch)?;
        if !finite(&forward.loss_sum) {
            return Err(Error::Stop(StopReason::NonFiniteLoss));
        }
        self.work.backward_macs = self.work.backward_macs.saturating_add(backward_macs);
        let result = grads(model, &forward.loss_sum.backward())?;
        for (name, value) in result {
            let total = match self.values.remove(&name) {
                Some(previous) => previous + value,
                None => value,
            };
            self.values.insert(name, total);
        }
        Ok(())
    }
}

pub(crate) fn apply(
    model: &LoopLm,
    optimizer: &Optimizer,
    mut accumulated: Accumulated,
    config: Adam,
    learning_rate: f64,
    mask: &Selection,
) -> Result<(LoopLm, Optimizer, Work)> {
    let before = weights(model)?;
    let mut updated = BTreeMap::new();
    let mut moments = BTreeMap::new();
    for (name, value) in before {
        if !mask.contains(&name) {
            continue;
        }
        let gradient = accumulated
            .values
            .remove(&name)
            .ok_or(Error::Invalid("optimizer gradient inventory"))?
            * (1.0 / accumulated.work.target_tokens as f64);
        let (next, state) =
            update(value.clone().detach(), gradient, optimizer.get(&name), config, learning_rate)?;
        let modified = next.clone().not_equal(value).int().sum().into_scalar::<i64>();
        accumulated.work.changed_values +=
            u128::try_from(modified).map_err(|_| Error::Invalid("changed parameter count"))?;
        accumulated.work.optimizer_states += 1;
        updated.insert(name.clone(), next);
        moments.insert(name, state);
    }
    Ok((replace(model.clone(), updated)?, moments, accumulated.work))
}

fn update(
    value: Tensor<1>,
    gradient: Tensor<1>,
    previous: Option<&Moments>,
    config: Adam,
    learning_rate: f64,
) -> Result<(Tensor<1>, Moments)> {
    let Adam { beta1, beta2, epsilon } = config;
    let mut first = gradient.clone() * (1.0 - beta1);
    let mut second = gradient.square() * (1.0 - beta2);
    let mut time = 1;
    if let Some(state) = previous {
        time = state.time.checked_add(1).ok_or(Error::Invalid("optimizer step overflow"))?;
        first = state.first.clone() * beta1 + first;
        second = state.second.clone() * beta2 + second;
    }
    let first_correction = 1.0 / (1.0 - beta1.powf(time as f64));
    let second_correction = 1.0 / (1.0 - beta2.powf(time as f64));
    let next = value
        - ((first.clone() * first_correction)
            / ((second.clone() * second_correction).sqrt() + epsilon))
            * learning_rate;
    if !finite(&next) || !finite(&first) || !finite(&second) {
        return Err(Error::Stop(StopReason::NonFiniteGradient));
    }
    Ok((next, Moments { first, second, time }))
}

#[cfg(test)]
pub(crate) fn sgd_reference_step(
    model: &LoopLm,
    batch: &TrainingBatch,
    rate: f64,
) -> Result<(LoopLm, Work)> {
    let mut accumulated = Accumulated::default();
    accumulated.add(model, batch)?;
    let mut updates = Values::new();
    let rate = rate / accumulated.work.target_tokens as f64;
    for (name, value) in weights(model)? {
        let gradient =
            accumulated.values.remove(&name).ok_or(Error::Invalid("SGD gradient inventory"))?;
        updates.insert(name, value.detach() - gradient * rate);
    }
    Ok((replace(model.clone(), updates)?, accumulated.work))
}
