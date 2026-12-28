use super::Error;

/// Maximum absolute log mass for a row declared to be normalized.
pub const LOG_MASS_TOLERANCE: f64 = 0.005;

/// What the caller asserts about the unmasked input row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScoreKind {
    /// Unnormalized model scores.
    Logits,
    /// Log probabilities on the full vocabulary, prior to applying the legality mask.
    LogProbabilities,
}

/// A validated score row with a separately supplied legality mask.
pub struct Scores<'a> {
    values: &'a [f32],
    legal: &'a [bool],
    greedy: usize,
    max: f64,
    mass: f64,
}

impl<'a> Scores<'a> {
    /// Validates all entries, including masked values, and freezes the lowest-ID tie order.
    /// The mask must leave at least one eligible token. Normalization uses f64 accumulation.
    pub fn new(values: &'a [f32], kind: ScoreKind, legal: &'a [bool]) -> Result<Self, Error> {
        if values.len() != legal.len()
            || values.is_empty()
            || values.iter().any(|value| !value.is_finite())
        {
            return Err(Error::ScoreRow);
        }
        if kind == ScoreKind::LogProbabilities {
            let max = f64::from(values.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let mass: f64 = values.iter().map(|&value| (f64::from(value) - max).exp()).sum();
            let log_mass = max + mass.ln();
            if log_mass.abs() > LOG_MASS_TOLERANCE {
                return Err(Error::LogMass(log_mass));
            }
        }
        let mut best = None;
        for (id, (&score, &allowed)) in values.iter().zip(legal).enumerate() {
            if allowed && best.is_none_or(|previous| score > values[previous]) {
                best = Some(id);
            }
        }
        let greedy = best.ok_or(Error::NoLegalToken)?;
        let max = f64::from(values[greedy]);
        let mass = weights(values, legal, max).sum();
        Ok(Self { values, legal, greedy, max, mass })
    }

    /// The first legal ID at the maximum score. No confidence threshold is applied.
    pub fn greedy(&self) -> usize {
        self.greedy
    }

    /// Natural log of the sum of exponentiated legal scores before renormalization.
    pub fn log_mass(&self) -> f64 {
        self.max + self.mass.ln()
    }

    /// Log probabilities conditional on legality. Masked IDs have negative infinity.
    pub fn log_probabilities(&self) -> Vec<f64> {
        let log_mass = self.mass.ln();
        self.values
            .iter()
            .zip(self.legal)
            .map(
                |(&value, &allowed)| {
                    if allowed {
                        (f64::from(value) - self.max) - log_mass
                    } else {
                        f64::NEG_INFINITY
                    }
                },
            )
            .collect()
    }

    /// Draws a legal ID in ascending ID order from the normalized target distribution.
    pub fn sample(&self, unit: f64) -> Result<usize, Error> {
        if !(0.0..1.0).contains(&unit) {
            return Err(Error::Draw);
        }
        let threshold = unit * self.mass;
        let mut cumulative = 0.0;
        let mut last = self.greedy;
        for (id, weight) in weights(self.values, self.legal, self.max).enumerate() {
            if weight == 0.0 {
                continue;
            }
            last = id;
            cumulative += weight;
            if threshold < cumulative {
                return Ok(id);
            }
        }
        // A draw next to 1 can round to the mass when multiplied.
        Ok(last)
    }
}

fn weights<'a>(values: &'a [f32], legal: &'a [bool], max: f64) -> impl Iterator<Item = f64> + 'a {
    values.iter().zip(legal).map(
        move |(&value, &allowed)| {
            if allowed { (f64::from(value) - max).exp() } else { 0.0 }
        },
    )
}
