//! What the engine does about its device: a failed sync is a lost device, the pool stays under
//! its cap, and NaN logits fail the request.

use std::sync::Arc;

use burn::tensor::Device;
use cursus_guard::loss::{DeviceLost, panic_message};
use cursus_guard::memory::gib;
use cursus_guard::probe::{BurnProbe, DeviceProbe};

use super::{Core, EngineError, State};

/// The device checks an engine runs with; the default has no memory cap.
#[derive(Clone)]
pub struct DeviceGuard {
    pub probe: Arc<dyn DeviceProbe>,
    /// Bytes the process's pool may hold: what other programs left free at the start
    /// (`cursus_guard::start::check_start`).
    pub cap: Option<u64>,
}

impl Default for DeviceGuard {
    fn default() -> Self {
        Self { probe: Arc::new(BurnProbe), cap: None }
    }
}

impl DeviceGuard {
    pub(super) fn sync(&self, device: &Device) -> Result<(), EngineError> {
        Ok(self.probe.sync(device)?)
    }

    /// The bytes the pool holds and its cap, when it is over it.
    fn over_cap(&self, device: &Device) -> Result<Option<(u64, u64)>, EngineError> {
        let Some(cap) = self.cap else { return Ok(None) };
        self.sync(device)?;
        Ok(self.probe.reserved(device).filter(|held| *held > cap).map(|held| (held, cap)))
    }
}

/// Why an engine serves no more requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Stopped {
    /// A request panicked: the model, caches and graphs may be inconsistent.
    Panicked(String),
    /// Nothing may touch the device again.
    Lost(DeviceLost),
}

impl Stopped {
    pub(crate) fn from_panic(payload: &(dyn std::any::Any + Send)) -> Self {
        let message = panic_message(payload);
        match DeviceLost::from_message(&message) {
            Some(lost) => Self::Lost(lost),
            None => Self::Panicked(message),
        }
    }

    /// The error of the requests that were running or queued.
    pub(crate) fn error(&self) -> EngineError {
        match self {
            Self::Panicked(message) => {
                EngineError::Device(format!("generation panicked: {message}"))
            }
            Self::Lost(lost) => lost.clone().into(),
        }
    }

    /// The error of a request that came later.
    pub(crate) fn later_error(&self) -> EngineError {
        match self {
            Self::Panicked(message) => {
                EngineError::Device(format!("the engine stopped after a panic: {message}"))
            }
            Self::Lost(lost) => lost.clone().into(),
        }
    }

    pub(crate) fn message(&self) -> String {
        match self {
            Self::Panicked(message) => message.clone(),
            Self::Lost(lost) => lost.to_string(),
        }
    }

    pub(crate) fn lost(&self) -> Option<&DeviceLost> {
        match self {
            Self::Panicked(_) => None,
            Self::Lost(lost) => Some(lost),
        }
    }
}

impl Core {
    /// Waits for the queued device work; an error means that the device was lost.
    pub(crate) fn sync(&self) -> Result<(), EngineError> {
        self.guard.sync(&self.device)
    }

    /// Fails when the memory pool holds more than its cap. First it gives back what it can: the
    /// kept prompt states (`drop_kept`), which only cost a later prefill, and unused memory.
    /// Call it between requests.
    pub(crate) fn check_pool(&self, drop_kept: impl FnOnce()) -> Result<(), EngineError> {
        if self.guard.over_cap(&self.device)?.is_none() {
            return Ok(());
        }
        drop_kept();
        self.guard.sync(&self.device)?;
        self.guard.probe.release_unused(&self.device);
        match self.guard.over_cap(&self.device)? {
            None => Ok(()),
            Some((held, cap)) => Err(EngineError::PoolFull { held: gib(held), cap: gib(cap) }),
        }
    }

    /// Whether a token was picked from logits with a NaN since the last call.
    pub(crate) fn picked_from_nan(&self) -> bool {
        cursus_model::nan_picks::take(&self.device)
    }

    /// Drops the kept prompt states: to free memory, or after NaN logits, when they may hold NaN
    /// themselves.
    pub(super) fn forget_kept(&self) {
        match &mut *self.state.lock().unwrap_or_else(|p| p.into_inner()) {
            State::Tok { kept, .. } => kept.clear(),
            State::Ncm { kept, .. } => kept.clear(),
            State::Looped(looped) => looped.kept.clear(),
            State::Empty => {}
        }
        if let Some(hybrid) = &self.hybrid {
            hybrid.lock().unwrap_or_else(|p| p.into_inner()).kept.clear();
        }
    }
}
