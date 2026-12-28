use burn::tensor::{Tensor, activation::softmax};
use serde::Serialize;

use crate::looped::{ArmSegment, ArmTrainingBatch, LoopError, LoopLm, Schedule};

use super::{DepthBounds, HaltingError};

/// A detached probe row and outcomes from both branches of the identical prefix.
#[derive(Debug, Serialize)]
pub struct HaltingPair {
    pub features: Vec<f32>,
    /// 0 is unchanged, 1 is repair and 2 is damage.
    pub event: i32,
    pub signed: f32,
    pub later: f32,
}

/// Collects labelled stop/continue pairs with forced IDs over a fixed horizon.
/// Every candidate has an observed source target and a fully observed suffix horizon.
pub fn collect_pairs(
    model: &LoopLm,
    batch: &ArmTrainingBatch<'_>,
    bounds: DepthBounds,
    horizon: usize,
) -> Result<Vec<HaltingPair>, HaltingError> {
    if bounds.probe == 0
        || bounds.probe >= bounds.continuation
        || bounds.continuation > model.config().middle_passes
        || horizon == 0
        || !batch.matches_config(model.config())
        || model.config().middle_weights != crate::looped::MiddleWeights::Shared
    {
        return Err(HaltingError::DepthBounds);
    }
    let mut pairs = Vec::new();
    for segment in batch.segments() {
        let mut prefix =
            model.new_segment_state(segment.lane as u64, segment.segment, segment.tokens.len())?;
        for (query, &id) in segment.tokens.iter().enumerate() {
            let probe = model.stage(&prefix, id, bounds.probe)?;
            let Some(targets) = targets(segment, query, horizon) else {
                (prefix, _) = model.finish(probe, bounds.probe)?;
                continue;
            };
            let features = probe
                .traces()
                .last()
                .ok_or(LoopError::Bounds)?
                .activation
                .clone()
                .detach()
                .into_data()
                .try_into_vec::<f32>()
                .map_err(|_| HaltingError::InvalidPolicy)?;
            let full = model.advance(&probe, bounds.continuation)?;
            let (deep, deep_source) = model.finish(full, bounds.continuation)?;
            let (shallow, shallow_source) = model.finish(probe, bounds.probe)?;
            let target = targets[0];
            let signed = f32::from(u8::from(correct(deep_source.logits, target)?))
                - f32::from(u8::from(correct(shallow_source.logits, target)?));
            let event = if signed > 0.0 {
                1
            } else if signed < 0.0 {
                2
            } else {
                0
            };
            let paired_suffix = (&segment.tokens[query + 1..=query + horizon], &targets[1..]);
            let later = later_probability(model, deep, bounds.probe, paired_suffix)?
                - later_probability(model, shallow.fork(), bounds.probe, paired_suffix)?;
            pairs.push(HaltingPair { features, event, signed, later });
            prefix = shallow;
        }
    }
    Ok(pairs)
}

fn targets(segment: ArmSegment<'_>, query: usize, horizon: usize) -> Option<Vec<usize>> {
    let last = query.checked_add(horizon)?;
    if last >= segment.tokens.len() {
        return None;
    }
    (query..=last).map(|index| segment.target(index)).collect()
}

fn correct(logits: Tensor<3>, target: usize) -> Result<bool, HaltingError> {
    let logits = logits.detach();
    if !logits.clone().is_finite().all().into_data().iter::<bool>().all(|finite| finite) {
        return Err(HaltingError::InvalidPolicy);
    }
    Ok(logits.argmax(2).into_scalar::<i64>() == target as i64)
}

fn later_probability(
    model: &LoopLm,
    mut state: crate::looped::LoopState,
    depth: usize,
    (ids, targets): (&[usize], &[usize]),
) -> Result<f32, HaltingError> {
    let mut total = 0.0;
    for (&id, &target) in ids.iter().zip(targets) {
        let trace = model.step(&mut state, id, Schedule { readout: depth, executed: depth })?;
        let probability =
            softmax(trace.logits.detach(), 2).narrow(2, target, 1).into_scalar::<f32>();
        if !probability.is_finite() {
            return Err(HaltingError::InvalidPolicy);
        }
        total += probability;
    }
    Ok(total / ids.len() as f32)
}
