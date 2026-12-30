use burn::tensor::{Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use super::weights::Inventory;
use crate::{
    Error, Result,
    parameters::Values,
    step::{Moments, Optimizer},
};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TensorRecord {
    name: String,
    shape: Vec<usize>,
    weight: Vec<u32>,
    first: Vec<u32>,
    second: Vec<u32>,
    time: u64,
}

impl TensorRecord {
    pub(super) fn export_directory(name: String, shape: Vec<usize>) -> Self {
        Self { name, shape, weight: Vec::new(), first: Vec::new(), second: Vec::new(), time: 0 }
    }
}

pub(super) fn capture(
    values: Values,
    shape: &Inventory,
    optimizer: &Optimizer,
) -> Result<Vec<TensorRecord>> {
    if values.len() != shape.len() || optimizer.keys().any(|name| !values.contains_key(name)) {
        return Err(Error::Invalid("arm checkpoint tensor inventory"));
    }
    values
        .into_iter()
        .map(|(name, tensor)| {
            let dims = shape.get(&name).ok_or(Error::Invalid("arm checkpoint tensor shape"))?;
            let (first, second, time) = match optimizer.get(&name) {
                Some(moments) => (bits(&moments.first)?, bits(&moments.second)?, moments.time),
                None => (Vec::new(), Vec::new(), 0),
            };
            Ok(TensorRecord {
                name,
                shape: dims.clone(),
                weight: bits(&tensor)?,
                first,
                second,
                time,
            })
        })
        .collect()
}

pub(super) fn restore(
    records: Vec<TensorRecord>,
    inventory: &Inventory,
    time_range: impl Fn(&str) -> (u64, u64),
    device: &Device,
) -> Result<(Values, Optimizer)> {
    if records.len() != inventory.len() {
        return Err(Error::Invalid("arm checkpoint record count"));
    }
    let mut values = Values::new();
    let mut optimizer = Optimizer::new();
    for (record, (name, dims)) in records.into_iter().zip(inventory) {
        let count: usize = dims.iter().product();
        let (min, max) = time_range(name);
        let state_count = if record.time == 0 { 0 } else { count };
        if &record.name != name
            || &record.shape != dims
            || !(min..=max).contains(&record.time)
            || record.weight.len() != count
            || record.first.len() != state_count
            || record.second.len() != state_count
            || record.second.iter().any(|&value| f32::from_bits(value) < 0.0)
        {
            return Err(Error::Invalid("arm checkpoint shape or Adam counter"));
        }
        values.insert(name.clone(), tensor(record.weight, device)?);
        if record.time != 0 {
            optimizer.insert(
                name.clone(),
                Moments {
                    first: tensor(record.first, device)?,
                    second: tensor(record.second, device)?,
                    time: record.time,
                },
            );
        }
    }
    Ok((values, optimizer))
}

fn bits(tensor: &Tensor<1>) -> Result<Vec<u32>> {
    let data =
        tensor.to_data().try_into_vec::<f32>().map_err(|_| Error::Invalid("arm tensor dtype"))?;
    if data.iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid("nonfinite arm checkpoint tensor"));
    }
    Ok(data.into_iter().map(f32::to_bits).collect())
}

fn tensor(bits: Vec<u32>, device: &Device) -> Result<Tensor<1>> {
    let values: Vec<_> = bits.into_iter().map(f32::from_bits).collect();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::Invalid("nonfinite arm checkpoint tensor"));
    }
    let size = values.len();
    Ok(Tensor::from_data(TensorData::new(values, [size]), device))
}
