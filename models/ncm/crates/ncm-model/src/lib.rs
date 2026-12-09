//! Next Concept Model (NCM) and the same-size token baseline, built on Burn.
//!
//! Burn 0.22 picks the compute backend (CUDA, CPU, wgpu) from the `Device` at run time, so
//! every type here works on whichever backends the final binary enables. Tests and CI use the
//! CPU backend; `ncm-bench` adds CUDA behind a cargo feature.
//!
//! Both models come in two attention designs, picked by the config's `attention` key: `v2`
//! (gated DeltaNet and sparse retrieval, the adopted design) and `fallback` (sliding-window
//! attention with periodic full layers). See `docs/attention.md`.
#![cfg_attr(any(test, feature = "checked-launch"), allow(unused_unsafe))]

/// Launches a CubeCL kernel by its module path: `launch_kernel!(module::kernel; client, ...)`.
///
/// Normally this is `launch_unchecked` (no bounds checks). Under `cfg(test)` or the
/// `checked-launch` feature it is the checked `launch`, so an out-of-range index in a kernel
/// reads zero or is skipped instead of faulting the GPU. The call sites keep their `unsafe`
/// blocks for the unchecked form.
#[cfg(feature = "cuda")]
macro_rules! launch_kernel {
    ($k:path; $($arg:tt)*) => {{
        use $k as __kernel;
        #[cfg(any(test, feature = "checked-launch"))]
        {
            __kernel::launch($($arg)*)
        }
        #[cfg(not(any(test, feature = "checked-launch")))]
        {
            __kernel::launch_unchecked($($arg)*)
        }
    }};
}

pub mod cache;
pub mod chat;
pub mod config;
pub mod delta;
pub mod fused;
pub(crate) mod graph;
pub mod hybrid;
#[cfg(feature = "cuda")]
pub(crate) mod inplace;
#[cfg(feature = "cuda")]
pub mod kernels;
pub mod layers;
#[cfg(feature = "cuda")]
pub mod mlp_fused;
pub mod ncm;
pub mod ordered;
pub mod quant;
pub mod retrieval;
#[cfg(feature = "cuda")]
pub mod rope_fused;
#[cfg(feature = "cuda")]
pub mod sample;
pub mod speculative;
pub mod tok;
pub mod weights;

pub use cache::{KvCache, LayerCache};
pub use config::{
    Config, ConfigError, Design, HybridConfig, NcmConfig, TokConfig, V2Config, ncm_1b, ncm_250m,
    ncm_250m_hybrid, ncm_250m_of, ncm_250m_v2, ncm_hybrid_1b, tiny_hybrid, tiny_ncm, tiny_ncm_v2,
    tiny_tok, tiny_tok_v2, tiny_v2, tok_1b, tok_250m, tok_250m_of, tok_250m_v2,
};
pub use ncm::{NcmCache, NcmLm, NcmParts, ncm_cache_bytes};
pub use speculative::{Acceptance, DraftLoss, SpecStats, Speculator, draft_loss, speculate_slots};
pub use tok::{TokParts, TokenLm, next_patch_loss, next_token_loss, tok_cache_bytes};

/// Bytes per indexer-key value in the v2 design: 8-bit keys, as in DeepSeek-V3.2, with one scale
/// per position at the run dtype (`V2Config::idx_8bit`).
pub const INDEX_KEY_BYTES: usize = 1;

/// Cache bytes of the design at `max_tokens` for either model config: indexer keys in
/// [`INDEX_KEY_BYTES`] plus a scale when the config caches them in 8 bits (the default),
/// otherwise at `itemsize` like everything else. What the cache allocates.
pub fn cache_bytes(cfg: &Config, max_tokens: usize, itemsize: usize, batch: usize) -> usize {
    let v2 = match cfg {
        Config::Tok(c) => &c.v2,
        Config::Ncm(c) => &c.v2,
    };
    let index = if v2.idx_8bit { INDEX_KEY_BYTES } else { itemsize };
    cache_bytes_with(cfg, max_tokens, itemsize, index, batch)
}

/// Cache bytes with indexer keys at `index_itemsize` per value (narrower than `itemsize`: 8-bit,
/// plus one scale per position at `itemsize`), whatever the config says.
pub fn cache_bytes_with(
    cfg: &Config,
    max_tokens: usize,
    itemsize: usize,
    index_itemsize: usize,
    batch: usize,
) -> usize {
    match cfg {
        Config::Tok(c) => tok_cache_bytes(c, max_tokens, itemsize, index_itemsize, batch),
        Config::Ncm(c) => ncm_cache_bytes(c, max_tokens, itemsize, index_itemsize, batch),
    }
}
