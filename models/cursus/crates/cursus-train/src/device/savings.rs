use serde::{Deserialize, Serialize};

use crate::{Error, Result, manifest::is_digest};

use super::resources::{Bytes, Pressure};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Method {
    Precision,
    Rematerialization,
    AttentionWorkspace,
    LossWorkspace,
    OptimizerCompression,
    OptimizerOffload,
    TieredStorage,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Quality {
    Parity { max_error: f64, tolerance: f64 },
    Declared { deviation: f64, bound: f64 },
}

impl Quality {
    fn valid(self) -> bool {
        let (actual, limit) = match self {
            Self::Parity { max_error, tolerance } => (max_error, tolerance),
            Self::Declared { deviation, bound } => (deviation, bound),
        };
        actual.is_finite() && limit.is_finite() && 0.0 <= actual && actual <= limit
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Measurement {
    pub control_sha256: String,
    pub same_work_sha256: String,
    pub observed_peak: Bytes,
    pub elapsed_ms: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Saving {
    pub method: Method,
    pub control: Measurement,
    pub modified: Measurement,
    pub quality: Quality,
    /// Includes scale storage, wide exceptions, replay workspaces, transfers and recovery.
    pub extra: Pressure,
    pub recovery_demonstrated: bool,
}

pub(super) fn check_savings(
    controls: &[Saving],
    enabled: &[Method],
    control_identity: &str,
    work_identity: &str,
) -> Result<(Bytes, Bytes)> {
    if controls.len() != enabled.len() {
        return Err(Error::Admission("an enabled memory policy lacks its paired control"));
    }
    let mut previous = None;
    let mut observed_floor = Bytes::default();
    let mut overhead = Bytes::default();
    for (control, method) in controls.iter().zip(enabled) {
        if previous.is_some_and(|previous| previous >= *method)
            || control.method != *method
            || [control.control.control_sha256.as_str(), &control.modified.control_sha256]
                != [control_identity, control_identity]
            || !is_digest(work_identity)
            || control.control.same_work_sha256 != work_identity
            || control.modified.same_work_sha256 != work_identity
            || !observed(&control.control)
            || !observed(&control.modified)
            || !control.quality.valid()
            || !control.recovery_demonstrated
        {
            return Err(Error::Admission("memory saving has no complete matched evidence"));
        }
        // Validate the incremental scope and accounting. The admission calculation still charges
        // the full trainer peak; an observation alone is not a demonstrated allocation bound.
        observed_floor = observed_floor
            .maximum(control.control.observed_peak)
            .maximum(control.modified.observed_peak);
        overhead = overhead.checked_add(control.extra.total()?)?;
        previous = Some(*method);
    }
    Ok((observed_floor, overhead))
}

fn observed(measurement: &Measurement) -> bool {
    measurement.elapsed_ms > 0
        && measurement.observed_peak.device > 0
        && measurement.observed_peak.host > 0
        && measurement.observed_peak.storage > 0
}
