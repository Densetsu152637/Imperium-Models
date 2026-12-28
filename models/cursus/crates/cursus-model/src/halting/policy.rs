use serde::{Deserialize, Serialize};

use crate::looped::DepthFork;

use super::HaltingError;

/// Middle-pass depths fixed before a request begins.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DepthBounds {
    /// Candidate depth for an early exit, starting at one.
    pub probe: usize,
    /// Fixed readout and execution depth used if scoring fails.
    pub fallback: usize,
    /// Readout and execution depth used when the gate continues.
    pub continuation: usize,
}

/// Estimate of the current-token benefit of continuing.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GainEstimator {
    /// Predict the signed correctness difference directly.
    Signed,
    /// Subtract the probability of damage from the probability of repair.
    RepairMinusDamage,
}

/// Frozen trade-off between current accuracy, later accuracy and middle work.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionRule {
    /// Current-token estimate to use.
    pub estimator: GainEstimator,
    /// Nonnegative multiplier on the predicted mean suffix target-probability change.
    pub state_weight: f64,
    /// Nonnegative price per additional middle pass in accuracy units.
    pub price_per_pass: f64,
}

/// Outcomes produced by the adaptive controller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Decision {
    /// Kept the probe depth.
    Stop,
    /// Extended the staged token through the continuation depth.
    Continue,
    /// Scoring failed. Executed the configured fixed fallback.
    Fallback,
    /// Probe and continuation coincide, so there is no decision to score.
    AtLimit,
}

/// Predictions made before continuation, all on the same population of candidate positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PredictedGains {
    /// Signed change in current-token correctness, in [-1, 1].
    pub signed: f64,
    /// Probability that continuation fixes a shallow error.
    pub repair: f64,
    /// Probability that continuation breaks a correct shallow prediction.
    pub damage: f64,
    /// Mean change in target probability over the frozen suffix horizon, in [-1, 1].
    pub later: f64,
}

impl DecisionRule {
    /// Returns the frozen price of advancing between the two admitted depths.
    ///
    /// Returns an error for invalid depth order or nonfinite or negative prices and weights.
    pub fn incremental_price(self, bounds: DepthBounds) -> Result<f64, HaltingError> {
        if bounds.probe == 0
            || bounds.probe > bounds.fallback
            || bounds.fallback > bounds.continuation
        {
            return Err(HaltingError::DepthBounds);
        }
        let price = self.price_per_pass * (bounds.continuation - bounds.probe) as f64;
        if ![self.price_per_pass, self.state_weight, price]
            .into_iter()
            .all(|value| value.is_finite() && value >= 0.0)
        {
            return Err(HaltingError::InvalidPolicy);
        }
        Ok(price)
    }

    /// Selects the branch using predictions and the frozen price. Ties stop.
    ///
    /// Invalid or absent predictions select fallback. Bounds and prices must be valid.
    pub fn decide(
        self,
        bounds: DepthBounds,
        scores: Option<PredictedGains>,
    ) -> Result<Decision, HaltingError> {
        let price = self.incremental_price(bounds)?;
        if bounds.probe == bounds.continuation {
            return Ok(Decision::AtLimit);
        }
        let Some(scores) = scores.filter(PredictedGains::valid) else {
            return Ok(Decision::Fallback);
        };
        let current = match self.estimator {
            GainEstimator::Signed => scores.signed,
            GainEstimator::RepairMinusDamage => scores.repair - scores.damage,
        };
        let benefit = current + self.state_weight * scores.later;
        Ok(if !benefit.is_finite() {
            Decision::Fallback
        } else if benefit > price {
            Decision::Continue
        } else {
            Decision::Stop
        })
    }
}

impl PredictedGains {
    fn valid(&self) -> bool {
        (-1.0..=1.0).contains(&self.signed)
            && (-1.0..=1.0).contains(&self.later)
            && (0.0..=1.0).contains(&self.repair)
            && (0.0..=1.0).contains(&self.damage)
            && self.repair + self.damage <= 1.0
    }
}

/// One frozen affine projection of the probe activation.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AffineScore {
    /// One finite coefficient for each residual channel.
    pub weights: Vec<f64>,
    /// Finite intercept added to the projection.
    pub bias: f64,
}

impl AffineScore {
    fn valid(&self, width: usize) -> bool {
        self.weights.len() == width
            && self.bias.is_finite()
            && self.weights.iter().all(|weight| weight.is_finite())
    }

    fn project(&self, features: &ProbeFeatures) -> f64 {
        features
            .residual
            .iter()
            .zip(&self.weights)
            .fold(self.bias, |sum, (&value, &weight)| sum + f64::from(value) * weight)
    }
}

/// Four frozen projections evaluated exclusively on the current probe activation.
///
/// Signed and later gains use tanh. Repair and damage are probabilities from a
/// three-event softmax with zero logit for unchanged correctness.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenScorer {
    /// Direct current-token gain projection.
    pub signed: AffineScore,
    /// Repair event logit projection.
    pub repair: AffineScore,
    /// Damage event logit projection.
    pub damage: AffineScore,
    /// Later target-probability gain projection.
    pub later: AffineScore,
}

impl FrozenScorer {
    fn heads(&self) -> [&AffineScore; 4] {
        [&self.signed, &self.repair, &self.damage, &self.later]
    }

    pub(super) fn validate(&self, width: usize) -> Result<(), HaltingError> {
        if self.heads().into_iter().all(|head| head.valid(width)) {
            Ok(())
        } else {
            Err(HaltingError::InvalidPolicy)
        }
    }

    pub(super) fn score(&self, features: &ProbeFeatures) -> Option<PredictedGains> {
        let raw = self.heads().map(|head| head.project(features));
        let [signed, repair, damage, later] = raw;
        if !raw.into_iter().all(f64::is_finite) {
            return None;
        }
        let center = repair.max(damage).max(0.0);
        let weights = [(repair - center).exp(), (damage - center).exp(), (-center).exp()];
        let total: f64 = weights.iter().sum();
        let repair = weights[0] / total;
        let damage = (weights[1] / total).min(1.0 - repair);
        Some(PredictedGains { signed: signed.tanh(), repair, damage, later: later.tanh() })
    }
}

// The scorer receives one owned data row. No fork, state, token IDs or labels cross this boundary.
pub(super) struct ProbeFeatures {
    residual: Vec<f32>,
}

impl ProbeFeatures {
    pub(super) fn width(&self) -> usize {
        self.residual.len()
    }

    pub(super) fn read(fork: &DepthFork) -> Option<Self> {
        let activation = &fork.traces().last()?.activation;
        let residual = activation.clone().into_data().convert::<f32>().try_into_vec().ok()?;
        Some(Self { residual })
    }
}

/// Complete adaptive policy frozen when the reference arm is created.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptivePolicy {
    /// Feasible probe, fallback and continuation depths.
    pub bounds: DepthBounds,
    /// Frozen scoring rule and price.
    pub rule: DecisionRule,
    /// Frozen feature projections.
    pub scorer: FrozenScorer,
}
