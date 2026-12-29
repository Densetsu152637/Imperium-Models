use std::{
    fs::File,
    io::Read,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    manifest::{ArmId, Budget, is_digest},
};

use super::{
    Backend, FitInvocation, FitRoute,
    policy::{Boundary, Current, current},
    receiver::{Action, MAX_AGE_SECONDS, Receiver, wall_time},
    reference::canonical,
    schedule::ScheduleLimits,
};

#[cfg(test)]
use crate::cpu_fit_control::{Fault, active, reject};

mod host;
mod session;

pub(crate) use host::HostMeter;
use host::{HostBytes, Observation};
pub(super) use session::CpuSession;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CpuConfiguration {
    scope: Scope,
    window: HostWindow,
    limits: HostLimits,
}

#[derive(Clone, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Scope {
    manifest_sha256: String,
    executable_sha256: String,
    storage_sha256: String,
    grants_sha256: String,
    checked_input_sha256: String,
    route: FitRoute,
    backend: Backend,
    purpose: Purpose,
    arm: ArmId,
    shape: [usize; 2],
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct HostWindow {
    host_sha256: String,
    lease_sha256: String,
    generation: u64,
    starts_unix: u64,
    ends_unix: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct HostLimits {
    threads: usize,
    session_ms: u64,
    reserve: HostBytes,
    ceiling: HostBytes,
    schedule: ScheduleLimits,
}

pub(super) struct CpuPolicy {
    configuration: CpuConfiguration,
    receiver: Arc<Receiver>,
    lineage: String,
    claimed: AtomicBool,
}

#[derive(Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    invocation: String,
    lineage: String,
    scope: Scope,
    policy_sha256: String,
    window: HostWindow,
    resume: bool,
    peak: HostBytes,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Permit {
    binding: Binding,
    expires_unix: u64,
}

impl CpuPolicy {
    pub(super) fn new(configuration: CpuConfiguration, receiver: Arc<Receiver>) -> Result<Self> {
        let CpuConfiguration { scope, window, limits } = &configuration;
        if scope.backend != Backend::Cpu
            || scope.route != FitRoute::Train
            || scope.purpose != Purpose::Train
            || scope.arm != ArmId::FixedSharedMiddle
            || scope.shape.contains(&0)
            || ![
                &scope.manifest_sha256,
                &scope.executable_sha256,
                &scope.storage_sha256,
                &scope.grants_sha256,
                &scope.checked_input_sha256,
                &window.host_sha256,
                &window.lease_sha256,
            ]
            .into_iter()
            .all(|digest| is_digest(digest))
            || window.generation == 0
            || window.starts_unix >= window.ends_unix
        {
            return Err(Error::Admission("invalid dense CPU FIT scope or lease"));
        }
        limits.check()?;
        let changed_executable = scope.executable_sha256 != executable_digest()?;
        #[cfg(test)]
        let changed_executable = reject(changed_executable, Fault::Executable);
        if changed_executable {
            return Err(Error::Admission("dense CPU FIT executable differs"));
        }
        #[cfg(test)]
        let control_scope = active(Fault::GrantLineage)
            .then(|| Scope { grants_sha256: String::new(), ..(*scope).clone() });
        #[cfg(test)]
        let scope = control_scope.as_ref().unwrap_or(scope);
        let lineage = canonical(&("cpu-only-fit-v2", &receiver.selector, scope, limits))?;
        Ok(Self { configuration, receiver, lineage, claimed: AtomicBool::new(false) })
    }

    pub(super) fn admit(
        self: &Arc<Self>,
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        invocation: &FitInvocation<'_>,
    ) -> Result<CpuSession> {
        let started = Instant::now();
        if self.claimed.load(Ordering::Acquire) {
            return Err(Error::Admission("dense CPU FIT verifier was already used"));
        }
        let now = current(plan, authority, Purpose::Train)?;
        let binding = self.bind(plan, invocation, &now)?;
        self.survey(&binding, Boundary::Preflight, invocation.budget, plan, authority)?;
        if self.claimed.swap(true, Ordering::AcqRel) {
            return Err(Error::Admission("dense CPU FIT verifier was already used"));
        }
        let acquired = self.consume(&binding);
        let expires_unix = acquired.inspect_err(|_| self.failed(&binding))?;
        let session = CpuSession::new(
            Arc::clone(self),
            binding,
            invocation.budget,
            invocation.memory.save,
            started,
            expires_unix,
        );
        session
            .check_boundary(plan, authority, Purpose::Train, Boundary::Use)
            .inspect_err(|_| session.failed())?;
        Ok(session)
    }

    fn bind(&self, plan: &Plan, invocation: &FitInvocation<'_>, now: &Current) -> Result<Binding> {
        let CpuConfiguration { scope, limits, window } = &self.configuration;
        let request = invocation.request;
        if plan.selected.is_some()
            || scope.manifest_sha256 != invocation.manifest_sha256
            || invocation.storage_sha256.as_deref() != Some(scope.storage_sha256.as_str())
            || scope.grants_sha256 != now.grants
            || scope.checked_input_sha256 != now.checked_input
            || scope.arm != invocation.arm
            || scope.backend != invocation.backend
            || scope.route != invocation.route
            || scope.purpose != request.purpose
            || scope.shape != [request.batch, request.tokens]
            || request.invocation != "cpu-baseline"
            || request.device_index != 0
            || request.extra_host_bytes != 0
            || invocation.trial_step.is_some()
            || invocation.memory.device_peak != 0
            || limits.session_ms > invocation.budget.wall_ms
        {
            return Err(Error::Admission("invocation differs from dense CPU FIT scope"));
        }
        let layout = plan.require_cpu_layout();
        #[cfg(test)]
        let layout = if request.resume {
            match (&layout, crate::cpu_fit_control::selected()) {
                (
                    Err(Error::Admission("CPU FIT requires checked producer positions")),
                    Some(Fault::MissingLayoutResume),
                )
                | (
                    Err(Error::Admission("CPU FIT does not support packed documents")),
                    Some(Fault::PackedResume),
                )
                | (
                    Err(Error::Admission("CPU FIT does not support excluded targets")),
                    Some(Fault::MaskResume),
                ) => Ok(()),
                _ => layout,
            }
        } else {
            layout
        };
        layout?;
        limits.schedule.check(
            plan,
            invocation.arm,
            scope.shape,
            invocation.memory,
            invocation.budget,
        )?;
        Ok(Binding {
            invocation: invocation.fingerprint()?,
            lineage: self.lineage.clone(),
            scope: scope.clone(),
            policy_sha256: canonical(limits)?,
            window: window.clone(),
            resume: request.resume,
            peak: HostBytes {
                host: invocation.memory.host_peak,
                storage: invocation.memory.ssd_peak,
            },
        })
    }

    fn consume(&self, binding: &Binding) -> Result<u64> {
        let permit: Permit = self.receiver.call(Action::Consume, binding)?;
        let changed_binding = &permit.binding != binding;
        let beyond_window = permit.expires_unix > binding.window.ends_unix;
        #[cfg(test)]
        let changed_binding = reject(changed_binding, Fault::PermitBinding);
        #[cfg(test)]
        let beyond_window = beyond_window
            && !(permit.expires_unix.checked_sub(binding.window.ends_unix) == Some(1)
                && crate::cpu_fit_control::bypass_fixture_window_end());
        if changed_binding || beyond_window || permit.expires_unix <= wall_time()? {
            return Err(Error::Admission("dense CPU FIT permit is stale or mismatched"));
        }
        Ok(permit.expires_unix)
    }

    fn survey(
        &self,
        binding: &Binding,
        boundary: Boundary,
        budget: Budget,
        plan: &Plan,
        provider: &dyn AuthorityProvider,
    ) -> Result<HostBytes> {
        #[cfg(test)]
        let early = ((active(Fault::SurveySample) && boundary == Boundary::Sample)
            || (active(Fault::SurveyUpdate) && matches!(boundary, Boundary::Update { .. }))
            || (active(Fault::SurveyPublish) && boundary == Boundary::Publication))
            .then(|| self.receiver.call(Action::Survey, (binding, boundary)));
        let authority = current(plan, provider, Purpose::Train)?;
        // The signed lease decision follows the fallible input-authority callback.
        #[cfg(test)]
        let observation: Observation =
            early.unwrap_or_else(|| self.receiver.call(Action::Survey, (binding, boundary)))?;
        #[cfg(not(test))]
        let observation: Observation = self.receiver.call(Action::Survey, (binding, boundary))?;
        let now = wall_time()?;
        let CpuConfiguration { scope, limits, window } = &self.configuration;
        if authority.grants != scope.grants_sha256
            || authority.checked_input != scope.checked_input_sha256
            || now.abs_diff(authority.unix) > MAX_AGE_SECONDS
            || now < window.starts_unix
            || now >= window.ends_unix
        {
            return Err(Error::Admission("dense CPU FIT grant or lease changed"));
        }
        observation.check(binding, boundary, budget, limits, now)
    }

    fn failed(&self, binding: &Binding) {
        // Reporting ambiguity must leave any accepted issuer transition unresolved.
        let _reported =
            crate::operation::guarded(|| self.receiver.acknowledge(Action::Failed, binding));
    }
}

pub(super) fn executable_digest() -> Result<String> {
    // Read the opened executable in fixed-size chunks. The independent collector must also
    // identify the executing image and enforce its lease outside the process.
    #[cfg(target_os = "linux")]
    let executable = "/proc/self/exe";
    #[cfg(not(target_os = "linux"))]
    let executable = std::env::current_exe()?;
    let file = File::open(executable)?;
    let length = file.metadata()?.len();
    let mut bytes =
        file.take(length.checked_add(1).ok_or(Error::Admission("invalid executable length"))?);
    let mut buffer = [0; 16 * 1024];
    let mut digest = Sha256::new();
    let mut consumed = 0;
    loop {
        let count = bytes.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        consumed += count as u64;
        digest.update(&buffer[..count]);
    }
    if consumed != length || length == 0 {
        return Err(Error::Admission("executing image changed during FIT verification"));
    }
    Ok(hex::encode(digest.finalize()))
}
