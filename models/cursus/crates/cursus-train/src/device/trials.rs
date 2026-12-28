use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    checkpoint::LockedJournal,
    manifest::ArmId,
    state::StopReason,
};

use super::{
    Backend, DeviceAdmission, FitCheck, FitRequest, FitRoute, FitSession, authorize_device,
    reference::canonical,
};

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TrialStep {
    pub series_sha256: String,
    pub index: usize,
}

/// The independently approved manifest must match each next trial's shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ProbeShape {
    pub batch: usize,
    pub tokens: usize,
}

/// Warm-up and the measured operation are observed separately.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbePhase {
    Warmup,
    Measured,
}

/// Result of one bounded probe phase, including overall peaks and required-state spill.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeObservation {
    pub device_peak: u64,
    pub host_peak: u64,
    pub storage_peak: u64,
    pub elapsed_ms: u64,
    pub spilled: bool,
    pub stop: Option<StopReason>,
}

/// Recorded outcome of requesting the next series member.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ProbeVerdict {
    pub shape: ProbeShape,
    pub allowed: bool,
    pub warmup: Option<ProbeObservation>,
    pub measured: Option<ProbeObservation>,
    pub stop: Option<StopReason>,
}

/// One monotone probe series. Any stop closes the series, including an out-of-order request.
#[derive(Debug, Serialize)]
pub struct TrialPlan {
    route: FitRoute,
    series: Vec<ProbeShape>,
    verdicts: Vec<ProbeVerdict>,
    stopped: bool,
}

impl TrialPlan {
    /// Registers strictly increasing shapes for one probe route. Approval still occurs per probe.
    pub fn new(route: FitRoute, series: Vec<ProbeShape>) -> Result<Self> {
        if !matches!(
            route,
            FitRoute::DenseProbe | FitRoute::SparseProbe | FitRoute::DeploymentProbe
        ) || series.is_empty()
            || series.iter().any(|shape| shape.batch == 0 || shape.tokens < 2)
            || series.windows(2).any(|pair| {
                let [a, b] = [pair[0], pair[1]];
                b.batch < a.batch || b.tokens < a.tokens || a == b
            })
        {
            return Err(Error::Admission("invalid ordered probe plan"));
        }
        // Bound rehearsal, measured phase and final verdict receipts across the series.
        let rows =
            (series.len() as u64).checked_mul(3).ok_or(Error::Admission("unbounded probe plan"))?;
        LockedJournal::planned_bytes(rows, 0, 0)?;
        Ok(Self { route, series, verdicts: Vec::new(), stopped: false })
    }

    /// Ordered verdicts, including refused configurations.
    pub fn verdicts(&self) -> &[ProbeVerdict] {
        &self.verdicts
    }

    /// Attempts the next configuration after fresh independent admission. The actual probe adapter
    /// is owned by the sealed verifier and receives no training input reader or optimizer.
    pub fn probe(
        &mut self,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        arm: ArmId,
        backend: Backend,
        fit: &dyn FitCheck,
        shape: ProbeShape,
    ) -> Result<()> {
        if self.stopped {
            return Err(Error::Admission("probe series is stopped"));
        }
        let mut verdict =
            ProbeVerdict { shape, allowed: false, warmup: None, measured: None, stop: None };
        let result = if self.series.get(self.verdicts.len()) == Some(&shape) {
            let request = FitRequest {
                invocation: "ordered-fit-probe",
                device_index: 0,
                batch: shape.batch,
                tokens: shape.tokens,
                resume: false,
                purpose: Purpose::Train,
                extra_host_bytes: 0,
            };
            let trial_step = canonical(&(self.route, &self.series))
                .map(|series_sha256| TrialStep { series_sha256, index: self.verdicts.len() });
            trial_step.and_then(|trial_step| {
                Self::run(
                    DeviceAdmission {
                        plan,
                        authority,
                        arm,
                        backend,
                        request: &request,
                        fit: Some(fit),
                        route: self.route,
                        trial_step: Some(trial_step),
                        checkpoint: None,
                    },
                    &mut verdict,
                )
            })
        } else {
            Err(Error::Admission("probe is not the next approved configuration"))
        };
        verdict.allowed = result.is_ok();
        if let Err(error) = &result {
            if verdict.stop.is_none() {
                verdict.stop = Some(match error {
                    Error::Stop(reason) => *reason,
                    _ => StopReason::Admission,
                });
            }
            self.stopped = true;
        }
        self.verdicts.push(verdict);
        result
    }

    fn run(admission: DeviceAdmission<'_>, verdict: &mut ProbeVerdict) -> Result<()> {
        let plan = admission.plan;
        let authority = admission.authority;
        let fit = authorize_device(admission, |_| Ok(()))?;
        let session = fit.session.as_ref().ok_or(Error::Admission("probe verifier absent"))?;
        session.check(plan, authority, Purpose::Train)?;
        let result = (|| {
            let warmup_ms = run_phase(session, ProbePhase::Warmup, &mut verdict.warmup)?;
            session.check(plan, authority, Purpose::Train)?;
            let measured_ms = run_phase(session, ProbePhase::Measured, &mut verdict.measured)?;
            session.check(plan, authority, Purpose::Train)?;
            session.complete_probe(warmup_ms, measured_ms)
        })();
        result.inspect_err(|error| session.failed(error))
    }
}

fn run_phase(
    session: &FitSession,
    phase: ProbePhase,
    observation: &mut Option<ProbeObservation>,
) -> Result<u64> {
    let measured = session.probe(phase)?;
    *observation = Some(measured);
    if let Some(stop) = measured.stop {
        return Err(Error::Stop(stop));
    }
    session.verify_probe(measured)?;
    Ok(measured.elapsed_ms)
}
