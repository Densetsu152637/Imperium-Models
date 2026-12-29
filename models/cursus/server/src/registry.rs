//! Several models in one server: the `--add-model` specs, the device-memory budget that decides
//! whether they all fit, and the per-model entries that requests are routed to by model name.
//!
//! A model's reservation is its weights plus the key/value caches its slots need
//! ([`estimate_bytes`]); [`admit`] checks the sum of every reservation against `--vram-budget`
//! before anything is loaded, so a model that does not fit is refused up front and the server
//! never half-loads.

use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use burn::tensor::{Device, FloatDType};
use cursus_model::legacy::hybrid::HybridLm;
use cursus_model::looped::{LoopConfig, LoopError, Schedule};
use cursus_model::{Config, NcmLm, TokenLm};

use crate::api::ApiError;
use crate::cli::ArchArg;
use crate::engine::{Backend, itemsize, loop_ledger, planned_cache_bytes, planned_capacity};

/// Where an extra model's weights come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecSource {
    /// A weight file (its header holds the config, the tokenizer sits beside it).
    File(PathBuf),
    /// Randomly initialised weights of an architecture (tests and speed runs).
    Random(ArchArg),
}

/// One `--add-model ALIAS=SOURCE[,slots=N][,ctx=N][,config=PATH]`.
///
/// `SOURCE` is a weight file or `random:loop-tiny` / `random:tok` / `random:ncm`. `slots` and `ctx` default to the
/// server's `--parallel` and `--ctx-size`; `ctx` is the model's total context, divided by its
/// slots like the main model's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSpec {
    pub alias: String,
    pub source: SpecSource,
    pub slots: Option<usize>,
    pub ctx: Option<usize>,
    /// A model config TOML, for a source whose weights carry none (`random:`).
    pub config: Option<PathBuf>,
}

fn number(key: &str, value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(format!("`{key}` must be a positive number, not `{value}`")),
    }
}

impl FromStr for ModelSpec {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let (alias, rest) = text
            .split_once('=')
            .ok_or_else(|| format!("`{text}`: expected ALIAS=SOURCE[,slots=N][,ctx=N]"))?;
        if alias.is_empty() || alias.contains(',') {
            return Err(format!("`{text}`: the alias is empty or has a comma"));
        }
        let mut parts = rest.split(',');
        let source = match parts.next().unwrap_or_default() {
            "" => return Err(format!("`{text}`: no model source")),
            "random:loop-tiny" => SpecSource::Random(ArchArg::Looped),
            "random:legacy-tok" | "random:tok" => SpecSource::Random(ArchArg::Tok),
            "random:legacy-ncm" | "random:ncm" => SpecSource::Random(ArchArg::Ncm),
            path => SpecSource::File(PathBuf::from(path)),
        };
        let mut spec =
            Self { alias: alias.to_owned(), source, slots: None, ctx: None, config: None };
        for option in parts {
            match option.split_once('=') {
                Some(("slots", v)) => spec.slots = Some(number("slots", v)?),
                Some(("ctx", v)) => spec.ctx = Some(number("ctx", v)?),
                Some(("config", v)) => spec.config = Some(PathBuf::from(v)),
                _ => {
                    return Err(format!(
                        "`{text}`: unknown option `{option}` (slots=N, ctx=N, config=PATH)"
                    ));
                }
            }
        }
        Ok(spec)
    }
}

/// Device bytes a model will hold once loaded: its weights plus the caches for `slots` slots of `ctx` tokens each.
///
/// The parameter count comes from building the model on the CPU backend: Burn creates parameters
/// lazily, so only their shapes exist and nothing is allocated.
pub fn estimate_bytes(config: &Config, ctx: usize, slots: usize, dtype: FloatDType) -> usize {
    let device = Device::flex();
    let params = match config {
        Config::Tok(c) => TokenLm::new(c, &device).parts().total(),
        Config::Ncm(c) if c.hybrid.is_some() => HybridLm::new(c, &device).parts().inference(),
        Config::Ncm(c) => NcmLm::new(c, &device).parts().total(),
    };
    params * itemsize(dtype)
        + planned_cache_bytes(config, planned_capacity(config, ctx), slots, dtype)
}

/// [`estimate_bytes`] for a looped model's one slot: its unique parameters, and the K/V rows and
/// attention scratch of a run that fills `ctx` ([`WorkLedger`](cursus_model::looped::WorkLedger)).
pub fn estimate_loop_bytes(
    config: &LoopConfig,
    schedule: Schedule,
    ctx: usize,
    dtype: FloatDType,
) -> Result<usize, LoopError> {
    let ledger = loop_ledger(config, schedule, ctx, dtype)?;
    let payload = ledger.retained_kv_bytes + ledger.score_scratch_bytes + ledger.kv_scratch_bytes;
    let params = config.weights()?.unique as u128 * itemsize(dtype) as u128;
    usize::try_from(params + payload).map_err(|_| LoopError::Bounds)
}

/// A model that does not fit the budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetError {
    pub model: String,
    pub needs: usize,
    pub used: usize,
    pub budget: usize,
}

impl std::fmt::Display for BudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "model `{}` needs {} MiB but only {} MiB of the {} MiB budget is left ({} MiB taken by the models before it)",
            self.model,
            mib(self.needs),
            mib(self.budget.saturating_sub(self.used)),
            mib(self.budget),
            mib(self.used),
        )
    }
}

impl std::error::Error for BudgetError {}

fn mib(bytes: usize) -> usize {
    bytes.div_ceil(1 << 20)
}

/// Checks that every `(alias, bytes)` reservation fits `budget` together, in order. `None` is
/// unlimited. Returns the total reserved.
pub fn admit(
    reservations: &[(String, usize)],
    budget: Option<usize>,
) -> Result<usize, BudgetError> {
    let mut used = 0usize;
    for (model, needs) in reservations {
        if let Some(budget) = budget
            && used.saturating_add(*needs) > budget
        {
            return Err(BudgetError { model: model.clone(), needs: *needs, used, budget });
        }
        used = used.saturating_add(*needs);
    }
    Ok(used)
}

/// One served model: its name, slots and reservation, and the backend once it has loaded.
pub struct ModelEntry {
    pub alias: String,
    pub path: String,
    /// Concurrent requests the model is configured for (`--parallel`, or the spec's `slots`).
    pub slots: usize,
    /// Device bytes reserved against the budget; 0 when not estimated.
    pub reserved_bytes: usize,
    backend: OnceLock<Arc<dyn Backend>>,
    failure: OnceLock<String>,
    active: AtomicUsize,
    served: AtomicU64,
    #[cfg(test)]
    pub(crate) lifecycle_observations: crate::engine::lifecycle_control::HttpObservations,
}

impl ModelEntry {
    pub fn new(alias: &str, path: &str, slots: usize, reserved_bytes: usize) -> Self {
        Self {
            alias: alias.to_owned(),
            path: path.to_owned(),
            slots,
            reserved_bytes,
            backend: OnceLock::new(),
            failure: OnceLock::new(),
            active: AtomicUsize::new(0),
            served: AtomicU64::new(0),
            #[cfg(test)]
            lifecycle_observations: Default::default(),
        }
    }

    pub fn set_backend(&self, backend: Arc<dyn Backend>) {
        self.backend.set(backend).ok();
    }

    pub fn set_failure(&self, message: String) {
        self.failure.set(message).ok();
    }

    pub fn failure(&self) -> Option<&String> {
        self.failure.get()
    }

    pub fn is_loaded(&self) -> bool {
        self.backend.get().is_some()
    }

    /// The loaded backend, or the 503 a request gets while the model loads or after it failed.
    pub fn backend(&self) -> Result<&Arc<dyn Backend>, ApiError> {
        self.backend.get().ok_or_else(|| match self.failure.get() {
            Some(message) => {
                ApiError::unavailable(format!("model `{}` failed to load: {message}", self.alias))
            }
            None => ApiError::unavailable("Loading model"),
        })
    }

    /// `loading`, `ready` or `failed`.
    pub fn state_name(&self) -> &'static str {
        match (self.backend.get(), self.failure.get()) {
            (Some(_), _) => "ready",
            (None, Some(_)) => "failed",
            (None, None) => "loading",
        }
    }

    /// Marks a request running until the guard is dropped.
    pub fn begin(self: &Arc<Self>) -> ActiveGuard {
        self.active.fetch_add(1, Ordering::AcqRel);
        ActiveGuard(self.clone())
    }

    /// Requests running now.
    pub fn processing(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    /// Requests finished since launch.
    pub fn served(&self) -> u64 {
        self.served.load(Ordering::Acquire)
    }
}

/// Keeps a model's request counted as running; dropping it counts it as served.
pub struct ActiveGuard(Arc<ModelEntry>);

#[cfg(test)]
impl ActiveGuard {
    pub(crate) fn take_close_observer(
        &self,
    ) -> Option<crate::engine::lifecycle_control::CloseObserver> {
        self.0.lifecycle_observations.take_close()
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::AcqRel);
        #[cfg(test)]
        let settled = self.0.lifecycle_observations.take_retirement().map(|observer| {
            (observer.between_counts)();
            (observer.omit_served, observer.settled)
        });
        #[cfg(test)]
        let record_served = settled.as_ref().is_none_or(|(omit, _)| !omit);
        #[cfg(not(test))]
        let record_served = true;
        if record_served {
            self.0.served.fetch_add(1, Ordering::AcqRel);
        }
        #[cfg(test)]
        if let Some((_, settled)) = settled {
            settled();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_parses_source_and_options() {
        let spec: ModelSpec = "emperor=/m/e.safetensors,slots=2,ctx=8192".parse().unwrap();
        assert_eq!(spec.alias, "emperor");
        assert_eq!(spec.source, SpecSource::File("/m/e.safetensors".into()));
        assert_eq!((spec.slots, spec.ctx), (Some(2), Some(8192)));
        let random: ModelSpec = "r=random:ncm".parse().unwrap();
        assert_eq!(random.source, SpecSource::Random(ArchArg::Ncm));
    }

    #[test]
    fn spec_rejects_bad_text() {
        for bad in ["noequals", "=x", "a=", "a=b,slots=0", "a=b,slots=x", "a=b,colour=red"] {
            assert!(bad.parse::<ModelSpec>().is_err(), "{bad}");
        }
    }

    #[test]
    fn admit_refuses_the_model_that_overflows() {
        let models = vec![("a".to_owned(), 600), ("b".to_owned(), 300), ("c".to_owned(), 200)];
        assert_eq!(admit(&models, Some(1100)), Ok(1100));
        assert_eq!(admit(&models, None), Ok(1100));
        let error = admit(&models, Some(1000)).unwrap_err();
        assert_eq!((error.model.as_str(), error.used, error.needs), ("c", 900, 200));
        assert!(error.to_string().contains("MiB taken by the models before it"), "{error}");
    }
}
