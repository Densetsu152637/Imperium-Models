//! The kinds the binary can train, by name. A new kind adds its module under `kinds/` and one
//! entry to [`KINDS`]; its modes are registered by [`crate::kind::TrainKind::register_modes`].

use crate::config::RunConfig;
use crate::error::{Error, Result};
use crate::kind::TrainKind;
use crate::kinds::fallback::FallbackKind;
use crate::kinds::hybrid::HybridKind;
use crate::kinds::selfdraft::SelfDraftKind;
use crate::kinds::tok::TokKind;
use crate::mode::ModeRegistry;
use crate::schedule::Clock;
use crate::trainer::{RunOptions, Summary, Trainer};

pub struct KindEntry {
    pub name: &'static str,
    pub run: fn(&RunConfig, &RunOptions, &dyn Clock) -> Result<Summary>,
    pub modes: fn() -> Vec<&'static str>,
}

fn run_kind<K: TrainKind>(
    cfg: &RunConfig,
    opts: &RunOptions,
    clock: &dyn Clock,
) -> Result<Summary> {
    Trainer::<K>::new(cfg, opts)?.run(opts, clock)
}

fn modes_of<K: TrainKind>() -> Vec<&'static str> {
    let mut reg = ModeRegistry::<K>::default();
    K::register_modes(&mut reg);
    reg.names()
}

/// Every kind, in the order `ncm-train kinds` lists them.
pub const KINDS: &[KindEntry] = &[
    KindEntry { name: TokKind::NAME, run: run_kind::<TokKind>, modes: modes_of::<TokKind> },
    KindEntry {
        name: FallbackKind::NAME,
        run: run_kind::<FallbackKind>,
        modes: modes_of::<FallbackKind>,
    },
    KindEntry {
        name: HybridKind::NAME,
        run: run_kind::<HybridKind>,
        modes: modes_of::<HybridKind>,
    },
    KindEntry {
        name: SelfDraftKind::NAME,
        run: run_kind::<SelfDraftKind>,
        modes: modes_of::<SelfDraftKind>,
    },
];

/// Trains the kind `cfg.kind` names.
pub fn run(cfg: &RunConfig, opts: &RunOptions, clock: &dyn Clock) -> Result<Summary> {
    let entry = KINDS.iter().find(|k| k.name == cfg.kind).ok_or_else(|| {
        let names: Vec<_> = KINDS.iter().map(|k| k.name).collect();
        Error::Config(format!("unknown kind `{}` (kinds: {})", cfg.kind, names.join(", ")))
    })?;
    (entry.run)(cfg, opts, clock)
}
