use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use ring::{
    rand::{SecureRandom, SystemRandom},
    signature,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::{
    Error, Result,
    manifest::{is_digest, sha256},
    state::StopReason,
};

use super::{
    Backend, ProbePhase, VerifiedFit,
    cpu::{CpuConfiguration, CpuPolicy},
    legacy_session::RestoreRequest,
    policy::{Audit, Binding, Boundary, Live, Monitor, Permit, Policy, SelectedApproval, Window},
    reference::Driver,
    resources::{Bytes, Workload},
    savings::{Method, Saving},
    schedule::ScheduleLimits,
    trials::PhaseReceipt,
};

#[derive(Clone, Copy)]
enum Protocol {
    Legacy,
    CpuOnly,
}

impl Protocol {
    fn version(self) -> u32 {
        match self {
            Self::Legacy => 1,
            Self::CpuOnly => 2,
        }
    }

    fn domain(self) -> &'static [u8] {
        match self {
            Self::Legacy => b"CURSUS-FIT-REPLY-V1\0",
            Self::CpuOnly => b"CURSUS-FIT-REPLY-V2\0",
        }
    }
}
const MAX_MESSAGE_BYTES: usize = 256 * 1024;
pub(super) const MAX_AGE_SECONDS: u64 = 2;
static CUDA_POISONED: AtomicBool = AtomicBool::new(false);

/// Exact reply bytes and detached Ed25519 signature returned by the independent verifier.
pub struct FitReply {
    pub body: Vec<u8>,
    pub signature: [u8; 64],
}

/// Transport to the appointed verifier. Implementations should read at most the documented wire
/// limit and observe their own deadline. Transport success does not imply approval.
pub trait FitTransport: Send + Sync {
    /// Transports the exact UTF-8 JSON challenge to the operator, without a local fallback.
    fn exchange(&self, request: &[u8]) -> Result<FitReply>;
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Action {
    Configure,
    ConfigureSelected,
    ConfigureCpuOnly,
    Begin,
    Settle,
    Survey,
    Consume,
    Restore,
    Reconcile,
    Journal,
    Failed,
    Probe,
    CompleteProbe,
}

#[derive(Serialize)]
struct Request<'a, T> {
    version: u32,
    selector: &'a str,
    process: u32,
    operation: Action,
    challenge: &'a str,
    payload: T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply<T> {
    version: u32,
    challenge: String,
    request_sha256: String,
    issued_unix: u64,
    payload: T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ack {
    accepted: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Configuration {
    pub references: Vec<u8>,
    pub driver: Driver,
    pub workload: Workload,
    pub reserve: Bytes,
    pub ceiling: Bytes,
    pub window: Window,
    pub schedule: ScheduleLimits,
    pub savings: Vec<Saving>,
    pub enabled: Vec<Method>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SelectedConfiguration {
    pub fit: Configuration,
    pub approval: SelectedApproval,
}

impl Configuration {
    fn into_policy(self, monitor: Arc<dyn Monitor>, selected: Option<SelectedApproval>) -> Policy {
        let Self {
            references,
            driver,
            workload,
            reserve,
            ceiling,
            window,
            schedule,
            savings,
            enabled,
        } = self;
        Policy {
            references,
            driver,
            workload,
            reserve,
            ceiling,
            window,
            schedule,
            savings,
            enabled,
            monitor,
            selected,
        }
    }
}

impl VerifiedFit {
    /// Receives independently signed fit evidence for this operator-assigned selector.
    ///
    /// Trust comes from the deployment build's separately provisioned verification anchor.
    /// A build with no anchor, or an invalid one, refuses before calling the transport.
    pub fn connect(selector: &str, transport: Arc<dyn FitTransport>) -> Result<Self> {
        connect_pinned(selector, transport, deployment_anchor()?)
    }

    /// Receives a separately signed selected-run configuration. The same build-pinned anchor,
    /// reply freshness and challenge checks apply as for the direct FIT route.
    pub fn connect_selected(selector: &str, transport: Arc<dyn FitTransport>) -> Result<Self> {
        connect_selected_pinned(selector, transport, deployment_anchor()?)
    }
}

impl VerifiedFit {
    /// Receives the separate host-only FIT profile for fixed dense correctness training.
    /// The same separately provisioned verification anchor is required.
    pub fn connect_cpu_only(selector: &str, transport: Arc<dyn FitTransport>) -> Result<Self> {
        connect_cpu_only_pinned(selector, transport, deployment_anchor()?)
    }
}

fn deployment_anchor() -> Result<[u8; 32]> {
    let encoded = option_env!("CURSUS_FIT_VERIFIER_ED25519")
        .ok_or(Error::Admission("independent fit verification key is unconfigured"))?;
    let mut anchor = [0u8; 32];
    hex::decode_to_slice(encoded, &mut anchor)
        .map_err(|_| Error::Admission("independent fit verification key is invalid"))?;
    Ok(anchor)
}

pub(super) fn connect_pinned(
    selector: &str,
    transport: Arc<dyn FitTransport>,
    anchor: [u8; 32],
) -> Result<VerifiedFit> {
    let receiver = receiver(selector, transport, anchor, Protocol::Legacy)?;
    let configuration: Configuration = receiver.call(Action::Configure, ())?;
    Ok(VerifiedFit::from_policy(configuration.into_policy(receiver, None)))
}

pub(super) fn connect_selected_pinned(
    selector: &str,
    transport: Arc<dyn FitTransport>,
    anchor: [u8; 32],
) -> Result<VerifiedFit> {
    let receiver = receiver(selector, transport, anchor, Protocol::Legacy)?;
    let SelectedConfiguration { fit, approval } = receiver.call(Action::ConfigureSelected, ())?;
    approval.check_configuration(selector, &fit.references)?;
    Ok(VerifiedFit::from_policy(fit.into_policy(receiver, Some(approval))))
}

#[cfg(test)]
pub(super) fn connect_cpu_only_fixture(
    selector: &str,
    transport: Arc<dyn FitTransport>,
    anchor: [u8; 32],
) -> Result<VerifiedFit> {
    connect_cpu_only_pinned(selector, transport, anchor)
}

fn connect_cpu_only_pinned(
    selector: &str,
    transport: Arc<dyn FitTransport>,
    anchor: [u8; 32],
) -> Result<VerifiedFit> {
    let receiver = receiver(selector, transport, anchor, Protocol::CpuOnly)?;
    let configuration: CpuConfiguration = receiver.call(Action::ConfigureCpuOnly, ())?;
    CpuPolicy::new(configuration, receiver).map(VerifiedFit::cpu_only)
}

fn receiver(
    selector: &str,
    transport: Arc<dyn FitTransport>,
    anchor: [u8; 32],
    protocol: Protocol,
) -> Result<Arc<Receiver>> {
    if !is_digest(selector) {
        return Err(Error::Admission("invalid independent fit selector"));
    }
    Ok(Arc::new(Receiver {
        selector: selector.to_owned(),
        protocol,
        transport,
        anchor,
        unresolved: Mutex::new(Faults::default()),
    }))
}

pub(super) struct Receiver {
    pub(super) selector: String,
    protocol: Protocol,
    transport: Arc<dyn FitTransport>,
    anchor: [u8; 32],
    unresolved: Mutex<Faults>,
}

#[derive(Default)]
struct Faults {
    failed_shapes: BTreeSet<String>,
    reported: BTreeMap<String, bool>,
    consumed: BTreeSet<String>,
    lost: bool,
}

impl Receiver {
    pub(super) fn call<T: Serialize, R: DeserializeOwned>(
        &self,
        operation: Action,
        payload: T,
    ) -> Result<R> {
        let started = Instant::now();
        let reply = self.exchange(operation, payload)?;
        if started.elapsed() > Duration::from_secs(MAX_AGE_SECONDS) {
            return Err(Error::Admission("fit challenge timed out"));
        }
        Ok(reply)
    }

    fn exchange<T: Serialize, R: DeserializeOwned>(
        &self,
        operation: Action,
        payload: T,
    ) -> Result<R> {
        let challenge = fresh_challenge()?;
        let sent = serde_json::to_vec(&Request {
            version: self.protocol.version(),
            selector: &self.selector,
            process: std::process::id(),
            operation,
            challenge: &challenge,
            payload,
        })?;
        if sent.len() > MAX_MESSAGE_BYTES {
            return Err(Error::Admission("fit challenge exceeds its wire bound"));
        }
        let reply = self.transport.exchange(&sent)?;
        verify_reply(self.protocol, &self.anchor, &challenge, &sent, reply)
    }

    fn claim(&self, invocation: &str) -> Result<()> {
        let first = self
            .unresolved
            .lock()
            .map_err(|_| Error::Admission("fit recovery state unavailable"))?
            .consumed
            .insert(invocation.to_owned());
        if !first {
            return Err(Error::Admission("fit invocation was already consumed"));
        }
        Ok(())
    }

    pub(super) fn acknowledge<T: Serialize>(&self, operation: Action, payload: T) -> Result<()> {
        let ack: Ack = self.call(operation, payload)?;
        if !ack.accepted {
            return Err(Error::Admission("fit verifier refused the transition"));
        }
        Ok(())
    }
}

impl Monitor for Receiver {
    fn survey(&self, binding: &Binding, boundary: Boundary) -> Result<Live> {
        if binding.backend == Backend::Cuda && CUDA_POISONED.load(Ordering::Acquire) {
            return Err(Error::Stop(StopReason::DeviceLost));
        }
        {
            let state = self
                .unresolved
                .lock()
                .map_err(|_| Error::Admission("fit recovery state unavailable"))?;
            if state.lost {
                return Err(Error::Stop(StopReason::DeviceLost));
            }
            if state.failed_shapes.contains(&binding.configuration) {
                return Err(Error::Admission("failed fit configuration is withheld"));
            }
        }
        let started = Instant::now();
        let live: Live = self.exchange(Action::Survey, (binding, boundary))?;
        if live.device_lost {
            if binding.backend == Backend::Cuda {
                CUDA_POISONED.store(true, Ordering::Release);
            }
        } else if started.elapsed() > Duration::from_secs(MAX_AGE_SECONDS) {
            return Err(Error::Admission("fit challenge timed out"));
        }
        Ok(live)
    }

    fn consume(&self, binding: &Binding) -> Result<Permit> {
        self.claim(&binding.invocation)?;
        self.call(Action::Consume, binding)
    }

    fn restore(&self, state: &RestoreRequest<'_>) -> Result<()> {
        self.acknowledge(Action::Restore, state)
    }

    fn journal(&self, result: Audit) -> Result<()> {
        self.acknowledge(Action::Journal, result)
    }

    fn failed(&self, binding: &Binding, poison: bool) {
        if poison && binding.backend == Backend::Cuda {
            CUDA_POISONED.store(true, Ordering::Release);
        }
        if let Ok(mut unresolved) = self.unresolved.lock() {
            unresolved.failed_shapes.insert(binding.configuration.clone());
            unresolved.lost |= poison;
            let sent = unresolved.reported.get(&binding.invocation);
            if sent.is_some_and(|&lost| lost || !poison) {
                return;
            }
            unresolved.reported.insert(binding.invocation.clone(), poison);
        }
        // The verifier must retain the consumed grant as unresolved if this report cannot arrive.
        // Never turn a reporting error into permission, or obscure the original device error.
        let _reported = self.acknowledge(Action::Failed, (binding, poison));
    }

    fn probe(
        &self,
        binding: &Binding,
        phase: ProbePhase,
        remaining_ms: u64,
        expires_unix: u64,
    ) -> Result<PhaseReceipt> {
        let started = Instant::now();
        let expires = expires_unix.min(binding.window.ends_unix);
        let remaining = UNIX_EPOCH
            .checked_add(Duration::from_secs(expires))
            .and_then(|deadline| deadline.duration_since(SystemTime::now()).ok())
            .ok_or(Error::Stop(StopReason::Wall))?;
        let deadline = remaining.min(Duration::from_millis(remaining_ms));
        let phase_ms = u64::try_from(deadline.as_millis()).unwrap_or(u64::MAX);
        if phase_ms == 0 {
            return Err(Error::Stop(StopReason::Wall));
        }
        let observed = self.exchange(Action::Probe, (binding, phase, phase_ms, expires))?;
        Ok(PhaseReceipt {
            observed,
            sent_ms: phase_ms,
            timed_out: started.elapsed() > Duration::from_millis(phase_ms),
        })
    }

    fn complete_probe(&self, binding: &Binding) -> Result<()> {
        self.acknowledge(Action::CompleteProbe, binding)
    }

    #[cfg(test)]
    fn allocate(&self) -> Result<()> {
        Ok(())
    }
}

pub(super) fn fresh_challenge() -> Result<String> {
    let mut bytes = [0u8; 32];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| Error::Admission("secure invocation challenge unavailable"))?;
    Ok(hex::encode(bytes))
}

pub(super) fn wall_time() -> Result<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .map_err(|_| Error::Admission("invalid fit verification clock"))
}

fn verify_reply<T: DeserializeOwned>(
    protocol: Protocol,
    anchor: &[u8; 32],
    challenge: &str,
    request: &[u8],
    reply: FitReply,
) -> Result<T> {
    if reply.body.is_empty() || reply.body.len() > MAX_MESSAGE_BYTES {
        return Err(Error::Admission("fit response exceeds its wire bound"));
    }
    let signed = [protocol.domain(), reply.body.as_slice()].concat();
    signature::UnparsedPublicKey::new(&signature::ED25519, anchor)
        .verify(&signed, &reply.signature)
        .map_err(|_| Error::Admission("independent fit signature is invalid"))?;
    let parsed: Reply<T> = serde_json::from_slice(&reply.body)
        .map_err(|_| Error::Admission("fit response is malformed"))?;
    let now = wall_time()?;
    if parsed.version != protocol.version()
        || parsed.challenge != challenge
        || parsed.request_sha256 != sha256(request)
        || parsed.issued_unix > now
        || now - parsed.issued_unix > MAX_AGE_SECONDS
    {
        return Err(Error::Admission("signed fit response is stale or for a different challenge"));
    }
    Ok(parsed.payload)
}
