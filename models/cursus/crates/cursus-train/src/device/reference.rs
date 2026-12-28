use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::Plan,
    manifest::{is_digest, sha256},
};

use super::{Backend, FitInvocation, FitRoute, resources::Workload, trials::TrialStep};

const VERSION: u32 = 1;
const WORK_REVISION: &str = "cursus-baseline-macs-v1";

/// Executable and numeric controls from the appointed verifier, independently of the run manifest.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Driver {
    pub executable_sha256: String,
    pub driver_sha256: String,
    pub tolerances_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Reference {
    pub version: u32,
    pub protocol_revision: String,
    pub protocol_sha256: String,
    pub code_revision: String,
    pub driver: Driver,
    pub control_sha256: String,
    pub arm_sha256: String,
    pub schedule_sha256: String,
    pub work_revision: String,
    pub seeds_sha256: String,
    pub case_sha256: String,
    pub input_sha256: String,
    pub evidence_sha256: String,
    pub receipt_sha256: String,
    pub route: FitRoute,
    pub backend: Backend,
    pub batch: usize,
    pub tokens: usize,
    pub resume: bool,
    pub workload_sha256: String,
    #[serde(deserialize_with = "trial_step")]
    pub trial_step: Option<TrialStep>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ReferenceSet {
    pub version: u32,
    pub cases: Vec<Reference>,
}

impl ReferenceSet {
    pub(super) fn verify(
        bytes: &[u8],
        preregistration: &str,
        actual: &Reference,
    ) -> Result<String> {
        if bytes.len() > 64 * 1024 || sha256(bytes) != preregistration {
            return Err(Error::Admission("independent preregistration pin differs"));
        }
        let approved: Self = serde_json::from_slice(bytes)
            .map_err(|_| Error::Admission("independent pilot reference is missing a field"))?;
        if approved.version != VERSION {
            return Err(Error::Admission("independent pilot reference version differs"));
        }
        let mut found = approved.cases.iter().filter(|candidate| *candidate == actual);
        let matching =
            found.next().ok_or(Error::Admission("independent pilot reference differs"))?;
        if found.next().is_some() {
            return Err(Error::Admission("independent pilot reference is ambiguous"));
        }
        matching.verify(actual)
    }
}

impl Reference {
    pub(super) fn actual(
        plan: &Plan,
        invocation: &FitInvocation<'_>,
        route: FitRoute,
        driver: Driver,
        workload: &Workload,
    ) -> Result<Self> {
        let run = plan.run();
        Ok(Self {
            version: VERSION,
            protocol_revision: run.protocol_revision.clone(),
            protocol_sha256: run.protocol_sha256.clone(),
            code_revision: run.code_revision.clone(),
            driver,
            control_sha256: run.control_sha256.clone(),
            arm_sha256: match &plan.selected {
                Some(selected) => canonical(&(run.arm(invocation.arm), &selected.digest))?,
                None => canonical(run.arm(invocation.arm))?,
            },
            schedule_sha256: canonical(&(
                run.schedule,
                run.accumulation,
                run.optimizer,
                run.precision,
                run.max_eval_positions,
                run.max_decode_tokens,
            ))?,
            work_revision: plan
                .selected
                .as_ref()
                .map_or(WORK_REVISION, |selected| &selected.binding.work_revision)
                .into(),
            seeds_sha256: canonical(&run.seeds)?,
            case_sha256: canonical(&run.trial)?,
            input_sha256: run.input_sha256.clone(),
            evidence_sha256: run.evidence_sha256.clone(),
            receipt_sha256: run.receipt_sha256.clone(),
            route,
            backend: invocation.backend,
            batch: invocation.request.batch,
            tokens: invocation.request.tokens,
            resume: invocation.request.resume,
            workload_sha256: canonical(workload)?,
            trial_step: invocation.trial_step.clone(),
        })
    }

    pub(super) fn verify(&self, actual: &Self) -> Result<String> {
        if self != actual
            || self.version != VERSION
            || !is_digest(&self.driver.executable_sha256)
            || !is_digest(&self.driver.driver_sha256)
            || !is_digest(&self.driver.tolerances_sha256)
        {
            return Err(Error::Admission("independent pilot reference differs"));
        }
        self.digest()
    }

    pub(super) fn digest(&self) -> Result<String> {
        canonical(self)
    }
}

fn trial_step<'de, D: serde::Deserializer<'de>>(
    decoder: D,
) -> std::result::Result<Option<TrialStep>, D::Error> {
    Option::deserialize(decoder)
}

pub(super) fn canonical<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    Ok(sha256(&serde_json::to_vec(value)?))
}
