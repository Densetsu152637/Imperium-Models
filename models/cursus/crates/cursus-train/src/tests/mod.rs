mod adam;
mod admission;
mod attempt;
mod contract;
pub(crate) mod fixtures;
mod ledger;
mod ledger_run;
mod life;
mod native;
mod parity;
mod scorer;

use cursus_model::looped::{LoopConfig, MiddleWeights};

fn tiny(shared: bool) -> LoopConfig {
    LoopConfig {
        vocab: 16,
        width: 8,
        heads: 2,
        kv_heads: 1,
        head_dim: 4,
        ff: 12,
        middle_passes: 2,
        middle_weights: if shared { MiddleWeights::Shared } else { MiddleWeights::Untied },
        window: Some(3),
        rope_base: 10_000_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-5,
    }
}
