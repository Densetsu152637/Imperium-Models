//! The hybrid model's layers and its training forward.
//!
//! * Local encoder (the k = 4 design's, causal over tokens) and **attention pooling** of each
//!   complete block's L states into one backbone input.
//! * **Backbone** (v2, one step per block): its output after block b - 1 conditions block b
//!   (block 0 gets a learned vector).
//! * **Memory** per block ([`super::memory`]): backbone slots, recent encoder states before the
//!   block, retrieved tokens and, for the generator, the block's known prefix.
//! * **Generator**: K passes coarse to fine; level 1 is a learned query, level k > 1 the
//!   cumulative reconstruction of the coarser levels area-pooled to ℓ_k positions and projected,
//!   plus a level embedding; positions restart per level; heads tied to the codebooks. Training
//!   runs all levels in one pass with block-diagonal attention between levels.
//! * **Token decoder**: the k = 4 design's local decoder over the block (causal, input = the
//!   shifted tokens), with an extra input per position, the projected reconstruction ẑ_i (absent
//!   on the autoregressive path), cross-attention to the memory without the known prefix, and a
//!   copy head.

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear as DenseLinear, RmsNorm};
use burn::tensor::activation::{log_softmax, softmax};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};

use super::memory::{CopyHead, LayerKv, Memory, MemoryAttention};
use super::vq::BlockTokenizer;
use crate::cache::build_mask;
use crate::config::{HybridConfig, NcmConfig};
use crate::layers::{Attention, Mlp, Rope, Stack, dense_linear, init_normal, linear, rms_norm};
use crate::ncm::ncm_specs;
use crate::quant::QLinear as Linear;

/// Attention pooling of a block's states: per head, one learned query scores the block's L
/// (normed) states, and the weighted states, merged over heads, project to the backbone width.
#[derive(Module, Debug)]
pub struct AttnPool {
    norm: RmsNorm,
    query: Param<Tensor<1>>,
    out: Linear,
    heads: usize,
}

impl AttnPool {
    fn new(d: usize, d_out: usize, heads: usize, eps: f64, device: &Device) -> Self {
        assert!(d.is_multiple_of(heads), "pooling heads divide the width");
        Self {
            norm: rms_norm(d, eps, device),
            query: init_normal().init([d], device),
            out: linear(d, d_out, device),
            heads,
        }
    }

    /// `[B, nb, d_out]` from block states `[B, nb, L, d]`.
    pub fn forward(&self, states: Tensor<4>) -> Tensor<3> {
        let [b, nb, l, d] = states.dims();
        let (h, hd) = (self.heads, d / self.heads);
        let s = crate::fused::rms_norm(&self.norm, states).reshape([b, nb, l, h, hd]);
        let q = self.query.val().reshape([1, 1, 1, h, hd]);
        let scores = (s.clone() * q).sum_dim(4) / (hd as f64).sqrt(); // [B, nb, L, H, 1]
        let a = softmax(scores, 2);
        let pooled = (s * a).sum_dim(2).reshape([b, nb, d]);
        self.out.forward(pooled)
    }
}

/// A generator or token-decoder layer: self-attention within the block (or level), cross-
/// attention to the memory, SwiGLU MLP; pre-norm residual.
#[derive(Module, Debug)]
pub struct MemBlock {
    n1: RmsNorm,
    attn: Attention,
    n2: RmsNorm,
    cross: MemoryAttention,
    n3: RmsNorm,
    mlp: Mlp,
}

/// Where a pass's queries sit: self-attention tables and mask (per block), the queries'
/// absolute positions for the memory (all blocks), and the RoPE base.
pub struct PassShape<'a> {
    pub self_rope: &'a Rope,
    pub self_mask: Option<Tensor<2, Bool>>,
    pub q_pos: &'a [usize],
    pub rope_base: f64,
}

/// One block's memory as the fast decode path holds it, per layer: the token states' keys and
/// values (the recent ring, projected once when the states entered it) and the per-block
/// entries' keys and values, with additive biases shared by the layers (0 visible, -inf
/// hidden).
pub struct FastMemory<'a> {
    pub seq: Option<&'a [(Tensor<4>, Tensor<4>)]>,
    pub seq_bias: &'a Tensor<2>,
    pub extra: &'a [(Tensor<4>, Tensor<4>)],
    pub extra_bias: &'a Tensor<2>,
    /// The queries' tables (one row per query, per batch row when slots are batched).
    pub q_rope: &'a super::memory::RopeTables,
}

impl MemBlock {
    /// One block's pass of `x` `[1, q, d]` over a [`FastMemory`] (layer `layer`), with the
    /// fused norm and MLP kernels where they apply (decode-sized runs on CUDA).
    fn forward_fast(
        &self,
        x: Tensor<3>,
        self_rope: &Rope,
        self_mask: Option<Tensor<2, Bool>>,
        memory: &FastMemory,
        layer: usize,
    ) -> Tensor<3> {
        let h = crate::fused::rms_norm(&self.n1, x.clone());
        let attn = self.attn.forward_masked(h, self_rope, self_mask);
        let (x, h) = crate::fused::add_rms_norm(&self.n2, x, attn);
        let seq = memory.seq.map(|s| (&s[layer].0, &s[layer].1, memory.seq_bias));
        let (ek, ev) = &memory.extra[layer];
        let crossed = self.cross.forward_biased(h, memory.q_rope, seq, (ek, ev, memory.extra_bias));
        if let Some(x) = self.mlp.residual_step(&self.n3, &x, Some(&crossed)) {
            return x;
        }
        let (x, h) = crate::fused::add_rms_norm(&self.n3, x, crossed);
        x + self.mlp.forward(h)
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        d: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        ff: usize,
        eps: f64,
        device: &Device,
    ) -> Self {
        Self {
            n1: rms_norm(d, eps, device),
            attn: Attention::new(d, heads, kv_heads, head_dim, None, device),
            n2: rms_norm(d, eps, device),
            cross: MemoryAttention::new(d, heads, kv_heads, head_dim, device),
            n3: rms_norm(d, eps, device),
            mlp: Mlp::new(d, ff, device),
        }
    }

    /// `x` `[B, nb, q, d]`.
    fn forward(&self, x: Tensor<4>, shape: &PassShape, kv: &LayerKv, memory: &Memory) -> Tensor<4> {
        let [b, nb, q, d] = x.dims();
        let h = crate::fused::rms_norm(&self.n1, x.clone()).reshape([b * nb, q, d]);
        let attn = self.attn.forward_masked(h, shape.self_rope, shape.self_mask.clone());
        let x = x + attn.reshape([b, nb, q, d]);
        let h = crate::fused::rms_norm(&self.n2, x.clone()).reshape([b, nb * q, d]);
        let crossed = self.cross.forward(h, shape.q_pos, shape.rope_base, kv, memory);
        let x = x + crossed.reshape([b, nb, q, d]);
        x.clone() + self.mlp.forward(crate::fused::rms_norm(&self.n3, x))
    }
}

/// Parameter counts by part, in the rows of the design's budget table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridParts {
    pub embeddings: usize,
    pub encoder: usize,
    pub pooling: usize,
    pub backbone: usize,
    pub generator: usize,
    pub generator_io: usize,
    pub codebooks: usize,
    pub phi: usize,
    pub token_decoder: usize,
    pub token_decoder_io: usize,
    pub tokenizer_decoder: usize,
    pub memory: usize,
    /// The tokenizer's encoder embedding: training only, not loaded at inference.
    pub tokenizer_encoder: usize,
}

impl HybridParts {
    /// Parameters loaded at inference (all but the tokenizer's encoder).
    pub fn inference(&self) -> usize {
        self.rows().iter().map(|r| r.1).sum()
    }

    /// Parameters trained over both stages.
    pub fn trained(&self) -> usize {
        self.inference() + self.tokenizer_encoder
    }

    pub fn rows(&self) -> Vec<(&'static str, usize)> {
        vec![
            ("embeddings (tied)", self.embeddings),
            ("local encoder", self.encoder),
            ("block pooling", self.pooling),
            ("backbone", self.backbone),
            ("generator layers", self.generator),
            ("generator input, levels, head", self.generator_io),
            ("codebooks", self.codebooks),
            ("phi convolutions", self.phi),
            ("token decoder layers", self.token_decoder),
            ("token decoder z input, copy head", self.token_decoder_io),
            ("tokenizer decoder", self.tokenizer_decoder),
            ("memory slots and embeddings", self.memory),
        ]
    }
}

static STRAY_CODES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether [`TrainPlan::sample`] has seen a code outside its codebook since the last call;
/// clears the flag. The training guard turns it into an error.
pub fn take_stray_codes() -> bool {
    STRAY_CODES.swap(false, std::sync::atomic::Ordering::SeqCst)
}

/// Random draws of one training batch: per block (row-major `[B][nb]`) the known-prefix
/// length and whether the token decoder trains without ẑ, and the corrupted conditioning codes
/// `[B * nb, Σℓ]`.
pub struct TrainPlan {
    pub known: Vec<usize>,
    pub zero: Vec<bool>,
    pub cond_codes: Tensor<2, Int>,
    /// Block-subset mask (row-major `[B][nb]`, `true` selects): the token decoder, its memory
    /// attention and its head run on the selected blocks only, and the token loss counts only
    /// their positions. None: every block. Used by [`HybridLm::forward_train_hooked`]
    /// (the other forwards require None). The generator and its code loss are unaffected.
    pub select: Option<Vec<bool>>,
}

impl TrainPlan {
    /// No known prefix, ẑ everywhere, no corruption.
    pub fn exact(codes: Tensor<2, Int>) -> Self {
        let n = codes.dims()[0];
        Self { known: vec![0; n], zero: vec![false; n], cond_codes: codes, select: None }
    }

    /// This plan with the block-subset mask `select` (row-major `[B][nb]`).
    pub fn with_select(mut self, select: Vec<bool>) -> Self {
        self.select = Some(select);
        self
    }

    /// The design's draws: a known prefix of 1..L-1 tokens for `known_share` of blocks, ẑ = 0
    /// for `zero_share`, and each conditioning code of level k replaced by another code of that
    /// level with the rate going linearly from `corrupt_first` to `corrupt_last`. `uniform()`
    /// draws from [0, 1).
    pub fn sample(
        h: &HybridConfig,
        codes: Tensor<2, Int>,
        uniform: &mut dyn FnMut() -> f64,
    ) -> Self {
        let [n, per] = codes.dims();
        let device = codes.device();
        let mut values: Vec<i64> =
            codes.into_data().convert::<i64>().try_to_vec::<i64>().expect("int codes");
        let depth = h.depth();
        let entries = h.codebook as i64;
        // The codes are on the host here already, so range-checking them is free: a code outside
        // the codebook (a NaN-driven nearest-entry search) sets the process-wide flag the
        // trainer's guard reads ([`take_stray_codes`]) and is clamped so the kernels that index
        // with it stay in bounds meanwhile.
        if values.iter().any(|&c| c < 0 || c >= entries) {
            STRAY_CODES.store(true, std::sync::atomic::Ordering::SeqCst);
            for c in &mut values {
                *c = (*c).clamp(0, entries - 1);
            }
        }
        for row in 0..n {
            for k in 0..depth {
                let t = if depth > 1 { k as f64 / (depth - 1) as f64 } else { 0.0 };
                let rate = h.corrupt_first + (h.corrupt_last - h.corrupt_first) * t;
                let off = row * per + h.level_offset(k);
                for c in &mut values[off..off + h.levels[k]] {
                    if uniform() < rate && entries > 1 {
                        let shift =
                            1 + ((uniform() * (entries - 1) as f64) as i64).min(entries - 2);
                        *c = (*c + shift) % entries;
                    }
                }
            }
        }
        let known = (0..n)
            .map(|_| {
                if uniform() < h.known_share {
                    1 + ((uniform() * (h.block - 1) as f64) as usize).min(h.block - 2)
                } else {
                    0
                }
            })
            .collect();
        let zero = (0..n).map(|_| uniform() < h.zero_share).collect();
        let values: Vec<i32> = values.into_iter().map(|v| v as i32).collect();
        let cond_codes = Tensor::from_data(TensorData::new(values, [n, per]), &device);
        Self { known, zero, cond_codes, select: None }
    }
}

/// Outputs of [`HybridLm::forward_train`].
/// What [`HybridLm::forward_train_targets`] returns.
pub struct TrainTargets {
    /// Per level, the generator's code logits `[B * nb, ℓ_k, n]`.
    pub code_logits: Vec<Tensor<3>>,
    /// The token decoder's log-probability of each true token `[B, N]`.
    pub token_target_logp: Tensor<2>,
}

/// The token decoder's output in training.
enum DecoderOut {
    Full(Tensor<3>),
    Targets(Tensor<2>),
    Hooked(Box<HookedTokens>),
}

/// Hooks of [`HybridLm::forward_train_hooked`].
#[derive(Default)]
pub struct TrainHooks<'a> {
    /// Applied to the local encoder's input, the token embeddings `[B, N, d]`, giving the
    /// same shape (for example averaging each group of K consecutive embeddings). Only the
    /// encoder sees it: the token decoder's inputs are untouched.
    pub input_transform: Option<&'a dyn Fn(Tensor<3>) -> Tensor<3>>,
    /// Token ids `[B, N, K]`: also return the token decoder's final log-probabilities (the copy
    /// mixture, as in the loss) at these ids, per position.
    pub sparse_ids: Option<Tensor<3, Int>>,
    /// Also return the decoder's final normed hidden state `[B, N, d]`, for the vocabulary
    /// logits ([`HybridLm::vocab_logits_chunk`], [`HybridLm::vocab_sparse_logp`]).
    pub hidden: bool,
}

/// What [`HybridLm::forward_train_hooked`] returns. With a block-subset mask
/// ([`TrainPlan::select`]) every `[B, N, ..]` output is zero at unselected blocks.
pub struct TrainHooked {
    /// Per level, the generator's code logits `[B * nb, ℓ_k, n]` (empty in block-AR mode).
    pub code_logits: Vec<Tensor<3>>,
    /// The token decoder's log-probability of each true token `[B, N]`.
    pub token_target_logp: Tensor<2>,
    /// The decoder's log-probabilities at `sparse_ids` `[B, N, K]`.
    pub sparse_logp: Option<Tensor<3>>,
    /// The decoder's final normed hidden state `[B, N, d]`.
    pub hidden: Option<Tensor<3>>,
}

struct HookedTokens {
    target_logp: Tensor<2>,
    sparse: Option<Tensor<3>>,
    hidden: Option<Tensor<3>>,
}

pub struct TrainOut {
    /// Per level, the generator's code logits `[B * nb, ℓ_k, n]`.
    pub code_logits: Vec<Tensor<3>>,
    /// The token decoder's log-probabilities `[B, N, V]` (row t predicts token t).
    pub token_logp: Tensor<3>,
    /// The generator's memory (the token decoder's is the same without the known prefix).
    pub memory: Memory,
}

/// What [`HybridLm::forward_train_draft`] returns.
pub struct DraftTrain {
    /// The decoder's log-probability of each rollout token `[B, N]`.
    pub target_logp: Tensor<2>,
    /// 1 at the mask positions, where the draft pass drafted `[B, N]`.
    pub positions: Tensor<2>,
}

/// The two training losses.
pub struct HybridLoss {
    /// Level-weighted code cross-entropy.
    pub code: Tensor<1>,
    /// Token cross-entropy over the positions after each block's known prefix.
    pub token: Tensor<1>,
    /// Mean code cross-entropy of each level.
    pub per_level: Vec<Tensor<1>>,
}

/// The self-drafting additions of the token decoder (arm 8f): a learned mask embedding that
/// stands in for the unknown previous token, and per decoder layer a low-rank residual
/// (`down` then `up`) added at mask positions only. A pass without mask positions never reads
/// any of it, so the autoregressive and check passes are unchanged bit for bit.
#[derive(Module, Debug)]
pub struct DraftAdapter {
    mask: Param<Tensor<1>>,
    down: Vec<DenseLinear>,
    up: Vec<DenseLinear>,
}

impl DraftAdapter {
    fn new(d: usize, rank: usize, layers: usize, device: &Device) -> Self {
        Self {
            mask: init_normal().init([d], device),
            down: (0..layers).map(|_| dense_linear(d, rank, device)).collect(),
            up: (0..layers).map(|_| dense_linear(rank, d, device)).collect(),
        }
    }

    /// Layer `i`'s residual of `x` `[B, nb, L, d]` at the positions `mask` `[.., L, 1]` marks, and
    /// exactly zero elsewhere: a selection, not a product, so a non-finite value at an unmarked
    /// position never reaches the output.
    fn delta(&self, i: usize, x: Tensor<4>, mask: &Tensor<4, Bool>) -> Tensor<4> {
        let dims = x.dims();
        let residual = self.up[i].forward(self.down[i].forward(x));
        residual.mask_fill(mask.clone().bool_not().expand(dims), 0.0)
    }
}

#[derive(Module, Debug)]
pub struct HybridLm {
    emb: Embedding,
    encoder: Stack,
    pool: AttnPool,
    backbone: Stack,
    /// The condition of block 0, which has no backbone step before it.
    start_cond: Param<Tensor<1>>,
    slots: Linear,
    known_seg: Param<Tensor<1>>,
    retrieved_pos: Param<Tensor<2>>,
    pub(crate) tokenizer: BlockTokenizer,
    gen_in: Linear,
    level_emb: Param<Tensor<2>>,
    first_query: Param<Tensor<1>>,
    gen_blocks: Vec<MemBlock>,
    gen_norm: RmsNorm,
    gen_head: Linear,
    dec_blocks: Vec<MemBlock>,
    dec_norm: RmsNorm,
    dec_start: Param<Tensor<1>>,
    z_in: Linear,
    copy: CopyHead,
    /// The self-drafting mask embedding and adapter ([`HybridConfig::draft_rank`] > 0).
    draft: Option<DraftAdapter>,
    #[module(skip)]
    pub(crate) h: HybridConfig,
    pub(crate) local_dim: usize,
    pub(crate) head_dim: usize,
    pub(crate) rope_base: f64,
    pub(crate) vocab: usize,
}

impl HybridLm {
    pub fn new(cfg: &NcmConfig, device: &Device) -> Self {
        let h = cfg.hybrid.clone().expect("a hybrid config has a [hybrid] table");
        h.check();
        let (d, eps, hd) = (cfg.local_dim, cfg.norm_eps, cfg.head_dim);
        let (encoder, backbone) = ncm_specs(cfg);
        let gen_block =
            |_| MemBlock::new(d, h.gen_heads, h.gen_kv_heads, hd, h.gen_ff_dim, eps, device);
        let dec_block =
            |_| MemBlock::new(d, cfg.dec_heads, cfg.dec_kv_heads, hd, cfg.dec_ff_dim, eps, device);
        Self {
            emb: EmbeddingConfig::new(cfg.vocab_size, d)
                .with_initializer(init_normal())
                .init(device),
            encoder: Stack::new(&encoder, device),
            pool: AttnPool::new(d, cfg.bb_dim, h.pool_heads, eps, device),
            backbone: Stack::new(&backbone, device),
            start_cond: init_normal().init([cfg.bb_dim], device),
            slots: linear(cfg.bb_dim, h.slots * d, device),
            known_seg: init_normal().init([d], device),
            retrieved_pos: init_normal().init([h.block, d], device),
            tokenizer: BlockTokenizer::new(&h, cfg.vocab_size, d, eps, device),
            gen_in: linear(h.latent, d, device),
            level_emb: init_normal().init([h.depth(), d], device),
            first_query: init_normal().init([d], device),
            gen_blocks: (0..h.gen_layers).map(gen_block).collect(),
            gen_norm: rms_norm(d, eps, device),
            gen_head: linear(d, h.latent, device),
            dec_blocks: (0..cfg.dec_layers).map(dec_block).collect(),
            dec_norm: rms_norm(d, eps, device),
            dec_start: init_normal().init([d], device),
            z_in: linear(h.latent, d, device),
            copy: CopyHead::new(d, h.copy_dim, device),
            draft: (h.draft_rank > 0)
                .then(|| DraftAdapter::new(d, h.draft_rank, cfg.dec_layers, device)),
            h,
            local_dim: d,
            head_dim: hd,
            rope_base: cfg.rope_base,
            vocab: cfg.vocab_size,
        }
    }

    pub fn config(&self) -> &HybridConfig {
        &self.h
    }

    /// This model with block-AR mode on or off ([`HybridConfig::block_ar`]); same weights.
    pub fn with_block_ar(mut self, on: bool) -> Self {
        self.h.block_ar = on;
        self
    }

    pub fn tokenizer(&self) -> &BlockTokenizer {
        &self.tokenizer
    }

    /// The model with `tokenizer` (a trained, frozen one) in place of its own.
    pub fn with_tokenizer(mut self, tokenizer: BlockTokenizer) -> Self {
        self.tokenizer = tokenizer;
        self
    }

    /// The tied token embedding `[V, d]`.
    pub fn embedding(&self) -> Tensor<2> {
        self.emb.weight.val()
    }

    pub fn parts(&self) -> HybridParts {
        let tok = &self.tokenizer;
        HybridParts {
            embeddings: self.emb.num_params(),
            encoder: self.encoder.num_params(),
            pooling: self.pool.num_params(),
            backbone: self.backbone.num_params(),
            generator: self.gen_blocks.num_params() + self.gen_norm.num_params(),
            generator_io: self.gen_in.num_params()
                + self.level_emb.num_params()
                + self.first_query.num_params()
                + self.gen_head.num_params(),
            codebooks: tok.codebook_params(),
            phi: tok.phi_params(),
            token_decoder: self.dec_blocks.num_params()
                + self.dec_norm.num_params()
                + self.dec_start.num_params(),
            token_decoder_io: self.z_in.num_params() + self.copy.num_params(),
            tokenizer_decoder: tok.inference_params() - tok.codebook_params() - tok.phi_params(),
            memory: self.slots.num_params()
                + self.known_seg.num_params()
                + self.retrieved_pos.num_params()
                + self.start_cond.num_params(),
            tokenizer_encoder: tok.encoder_params(),
        }
    }

    // ------------------------------------------------------------------ shared pieces

    pub(crate) fn encoder(&self) -> &Stack {
        &self.encoder
    }

    pub(crate) fn backbone(&self) -> &Stack {
        &self.backbone
    }

    pub(crate) fn embed(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        self.emb.forward(tokens)
    }

    /// Backbone inputs `[B, nb, bb]` of complete blocks' states `[B, nb * L, d]`.
    pub(crate) fn pool_blocks(&self, states: Tensor<3>) -> Tensor<3> {
        let [b, n, d] = states.dims();
        let l = self.h.block;
        self.pool.forward(states.reshape([b, n / l, l, d]))
    }

    /// The condition of block 0 `[B, 1, bb]`.
    pub(crate) fn start_condition(&self, b: usize) -> Tensor<3> {
        let bb = self.start_cond.dims()[0];
        self.start_cond.val().reshape([1, 1, bb]).expand([b, 1, bb])
    }

    /// Indices of the earlier blocks whose token ids join block `b`'s memory: the
    /// `retrieved_blocks` best by the dot product of the block's condition with their backbone
    /// inputs, among blocks entirely before the recent window, in stream order.
    ///
    /// The design picks the block positions the last retrieval layer attended to most; this
    /// reference scores them with the condition instead (a stand-in until the retrieval layer
    /// reports its attention; TODO).
    pub fn select_retrieved(&self, cond: &[f32], pooled: &[Vec<f32>], b: usize) -> Vec<usize> {
        let (l, recent) = (self.h.block, self.h.recent);
        let count = self.h.retrieved_blocks;
        if count == 0 || b * l < recent {
            return Vec::new();
        }
        let last = (b * l - recent) / l; // blocks j with (j + 1) L <= bL - recent
        let mut scored: Vec<(f32, usize)> = (0..last.min(pooled.len()))
            .map(|j| (pooled[j].iter().zip(cond).map(|(a, c)| a * c).sum::<f32>(), j))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut picked: Vec<usize> = scored.into_iter().take(count).map(|s| s.1).collect();
        picked.sort_unstable();
        picked
    }

    /// One block's per-block memory entries for both passes. `retrieved` holds per batch row
    /// the picked blocks' token ids (L each, stream order) and the tokens following them;
    /// `known` the encoder states of the known prefix `[B, L - 1, d]` (zero-padded) and each
    /// row's prefix length. Positions: slots and retrieved tokens at `start`, the known prefix at
    /// `start + i`.
    pub fn block_entries(
        &self,
        cond: Tensor<3>,
        retrieved: &[(Vec<i32>, Vec<i32>)],
        known: Option<(Tensor<3>, &[usize])>,
        start: usize,
    ) -> Entries {
        let [b, _, _] = cond.dims();
        let device = cond.device();
        let (d, l, s) = (self.local_dim, self.h.block, self.h.slots);
        let slots = self.slots.forward(cond).reshape([b, 1, s, d]);
        let mut vectors = vec![slots];
        let mut hidden: Vec<Vec<bool>> = vec![vec![false; s]; b];
        let mut pos = vec![start; s];
        let rt = self.h.retrieved_blocks * l;
        let mut copy = None;
        if rt > 0 {
            let mut ids = Vec::with_capacity(b * rt);
            let mut next = Vec::with_capacity(b * rt);
            for (row, (tokens, following)) in retrieved.iter().enumerate() {
                let have = tokens.len().min(rt);
                ids.extend_from_slice(&tokens[..have]);
                next.extend_from_slice(&following[..have]);
                ids.extend(std::iter::repeat_n(0, rt - have));
                next.extend(std::iter::repeat_n(0, rt - have));
                hidden[row].extend((0..rt).map(|i| i >= have));
            }
            let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [b, rt]), &device);
            let blocks = self.h.retrieved_blocks;
            let pos_emb = self.retrieved_pos.val().reshape([1, 1, l, d]).expand([1, blocks, l, d]);
            let vectors_r = self.emb.forward(ids).reshape([b, 1, rt, d])
                + pos_emb.reshape([1, 1, rt, d]).expand([b, 1, rt, d]);
            vectors.push(vectors_r);
            pos.extend(std::iter::repeat_n(start, rt));
            let next = Tensor::<3, Int>::from_data(TensorData::new(next, [b, 1, rt]), &device);
            copy = Some((s, rt, next));
        }
        let shared = (vectors.len(), hidden.clone(), pos.clone());
        if let Some((states, lens)) = known {
            let seg = self.known_seg.val().reshape([1, 1, 1, d]);
            vectors.push(states.unsqueeze_dim::<4>(1) + seg);
            for (row, &j) in lens.iter().enumerate() {
                hidden[row].extend((0..l - 1).map(|i| i >= j));
            }
            pos.extend((0..l - 1).map(|i| start + i));
        }
        Entries { vectors, hidden, pos, copy, shared }
    }

    // ------------------------------------------------------------------ generator

    /// The generator's input for level `k` of one block, `[B, ℓ_k, d]`: the learned query for
    /// level 0, else the reconstruction so far `zhat` `[B, L, C]` area-pooled and projected; plus
    /// the level embedding.
    pub fn level_input(&self, k: usize, zhat: Option<Tensor<3>>) -> Tensor<3> {
        let d = self.local_dim;
        let level = self.level_emb.val().narrow(0, k, 1).reshape([1, 1, d]);
        match (k, zhat) {
            (0, _) | (_, None) => {
                let b = 1;
                (self.first_query.val().reshape([1, 1, d]) + level).expand([b, 1, d])
            }
            (_, Some(z)) => {
                let x = self.gen_in.forward(self.tokenizer.pool(k, z));
                let [b, n, _] = x.dims();
                x + level.expand([b, n, d])
            }
        }
    }

    /// The generator over inputs `[B, nb, q, d]`: its states projected to the latent width
    /// `[B, nb, q, C]`.
    pub fn run_generator(
        &self,
        x: Tensor<4>,
        shape: &PassShape,
        kvs: &[LayerKv],
        memory: &Memory,
    ) -> Tensor<4> {
        let mut x = x;
        for (blk, kv) in self.gen_blocks.iter().zip(kvs) {
            x = blk.forward(x, shape, kv, memory);
        }
        self.gen_head.forward(crate::fused::rms_norm(&self.gen_norm, x))
    }

    /// Each generator layer's keys and values of `memory`.
    pub fn generator_kv(&self, memory: &Memory) -> Vec<LayerKv> {
        self.gen_blocks.iter().map(|b| b.cross.project(memory, self.rope_base)).collect()
    }

    /// Positions of the generator's training pass, levels concatenated and each restarting at 0.
    pub fn level_positions(&self) -> Vec<usize> {
        self.h.levels.iter().flat_map(|&n| 0..n).collect()
    }

    /// The block-diagonal `[Σℓ, Σℓ]` mask between levels (`true` hides).
    pub fn level_mask(&self, device: &Device) -> Tensor<2, Bool> {
        let level: Vec<usize> = self
            .h
            .levels
            .iter()
            .enumerate()
            .flat_map(|(k, &n)| std::iter::repeat_n(k, n))
            .collect();
        let q = level.len();
        let hidden: Vec<bool> = (0..q * q).map(|i| level[i / q] != level[i % q]).collect();
        Tensor::from_data(TensorData::new(hidden, [q, q]), device)
    }

    // ------------------------------------------------------------------ token decoder

    /// Token-decoder inputs `[B, nb, L, d]` for blocks whose tokens are `tokens` `[B * nb, L]`
    /// (position i reads token i - 1, position 0 a learned start), plus the projected `zhat`
    /// `[B * nb, L, C]` times `zmask` `[B * nb]` when given (None: the autoregressive path).
    pub fn decoder_input(
        &self,
        tokens: Tensor<2, Int>,
        zhat: Option<(Tensor<3>, Tensor<1>)>,
        b: usize,
    ) -> Tensor<4> {
        let [rows, l] = tokens.dims();
        let d = self.local_dim;
        let start = self.dec_start.val().reshape([1, 1, d]).expand([rows, 1, d]);
        let shifted = self.emb.forward(tokens.narrow(1, 0, l - 1));
        let mut x = Tensor::cat(vec![start, shifted], 1);
        if let Some((z, mask)) = zhat {
            x = x + self.z_in.forward(z) * mask.reshape([rows, 1, 1]);
        }
        x.reshape([b, rows / b, l, d])
    }

    /// The token decoder over inputs `[B, nb, L, d]`: log-probabilities `[B, nb * L, V]`.
    pub fn run_decoder(
        &self,
        x: Tensor<4>,
        shape: &PassShape,
        kvs: &[LayerKv],
        memory: &Memory,
    ) -> Tensor<3> {
        let [b, nb, l, d] = x.dims();
        let mut x = x;
        for (blk, kv) in self.dec_blocks.iter().zip(kvs) {
            x = blk.forward(x, shape, kv, memory);
        }
        let h = crate::fused::rms_norm(&self.dec_norm, x).reshape([b, nb * l, d]);
        let logits = crate::fused::linear_transposed(self.emb.weight.val(), h.clone());
        self.copy.mix(h, logits, memory)
    }

    /// The token decoder's log-probabilities of `targets` `[B, nb * L]` only
    /// ([`CopyHead::target_logp`]: deterministic, nothing vocabulary-sized beyond the logits).
    pub fn run_decoder_targets(
        &self,
        x: Tensor<4>,
        shape: &PassShape,
        kvs: &[LayerKv],
        memory: &Memory,
        targets: Tensor<2, Int>,
    ) -> Tensor<2> {
        let [b, nb, l, d] = x.dims();
        let mut x = x;
        for (blk, kv) in self.dec_blocks.iter().zip(kvs) {
            x = blk.forward(x, shape, kv, memory);
        }
        let h = crate::fused::rms_norm(&self.dec_norm, x).reshape([b, nb * l, d]);
        let logits = crate::fused::linear_transposed(self.emb.weight.val(), h.clone());
        self.copy.target_logp(h, logits, memory, targets)
    }

    /// Whether the model carries the self-drafting mask embedding and adapter.
    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }

    /// The same model without the self-drafting additions (the weights shared, for comparing
    /// the paths the adapter must not touch).
    pub fn without_draft(mut self) -> Self {
        self.draft = None;
        self.h.draft_rank = 0;
        self
    }

    /// Parameters of the self-drafting additions (0 without them; not in [`Self::parts`]).
    pub fn draft_params(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.num_params())
    }

    /// Draft-pass inputs `[1, 1, L, d]` for a block of tokens `tokens` `[1, L]` whose first
    /// `known` are fixed: position i <= known reads token i - 1 as on the autoregressive path
    /// (position `known` is then the path's own next token), later positions read the mask
    /// embedding. Also the mask positions `[1, 1, L, 1]` (after `known`).
    pub fn draft_decoder_input(
        &self,
        tokens: Tensor<2, Int>,
        known: usize,
    ) -> (Tensor<4>, Tensor<4, Bool>) {
        self.draft_input_rows(tokens, &[known], 1)
    }

    /// [`Self::draft_decoder_input`] for `tokens` `[rows, L]` (`rows` a multiple of `b`), row r
    /// with `known[r]` fixed tokens: `[b, rows / b, L, d]` and the mask `[b, rows / b, L, 1]`.
    pub fn draft_input_rows(
        &self,
        tokens: Tensor<2, Int>,
        known: &[usize],
        b: usize,
    ) -> (Tensor<4>, Tensor<4, Bool>) {
        let draft = self.draft.as_ref().expect("a model with a draft adapter");
        let [rows, l] = tokens.dims();
        assert_eq!(known.len(), rows, "a known length per row");
        let d = self.local_dim;
        let device = tokens.device();
        let x = self.decoder_input(tokens, None, b);
        let flags: Vec<i32> =
            known.iter().flat_map(|&k| (0..l).map(move |i| i32::from(i > k))).collect();
        let mask =
            Tensor::<4, Int>::from_data(TensorData::new(flags, [b, rows / b, l, 1]), &device)
                .bool();
        let embedding = draft.mask.val().reshape([1, 1, 1, d]).expand(x.dims());
        let x = x.mask_where(mask.clone().expand([b, rows / b, l, d]), embedding);
        (x, mask)
    }

    /// The token decoder's final normed states `[b, nb * L, d]` with the draft adapter active at
    /// `mask` `[.., L, 1]`: after each decoder layer the adapter's residual is added there.
    pub fn draft_hidden(
        &self,
        x: Tensor<4>,
        shape: &PassShape,
        kvs: &[LayerKv],
        memory: &Memory,
        mask: &Tensor<4, Bool>,
    ) -> Tensor<3> {
        let draft = self.draft.as_ref().expect("a model with a draft adapter");
        let [b, nb, l, d] = x.dims();
        let mut x = x;
        for (i, (blk, kv)) in self.dec_blocks.iter().zip(kvs).enumerate() {
            x = blk.forward(x, shape, kv, memory);
            let delta = draft.delta(i, x.clone(), mask);
            x = x + delta;
        }
        crate::fused::rms_norm(&self.dec_norm, x).reshape([b, nb * l, d])
    }

    /// [`Self::run_decoder`] with the draft adapter active at `mask`: log-probabilities
    /// `[b, nb * L, V]`.
    pub fn run_decoder_draft(
        &self,
        x: Tensor<4>,
        shape: &PassShape,
        kvs: &[LayerKv],
        memory: &Memory,
        mask: &Tensor<4, Bool>,
    ) -> Tensor<3> {
        let h = self.draft_hidden(x, shape, kvs, memory, mask);
        let logits = crate::fused::linear_transposed(self.emb.weight.val(), h.clone());
        self.copy.mix(h, logits, memory)
    }

    /// The draft adapter's training forward (arm 8f). `tokens` `[B, N]` is the true text the
    /// memories are built from (as at decode time, every block sees the true text before it);
    /// `rollout` `[B, N]` holds in each block its greedy rollout from the autoregressive path,
    /// whose first `known[row * nb + block]` tokens are the true ones. The draft pass runs on
    /// every block as at decode time: positions up to the known length read the rollout's tokens
    /// as the autoregressive path does, later positions read the mask embedding with the adapter.
    pub fn forward_train_draft(
        &self,
        tokens: Tensor<2, Int>,
        rollout: Tensor<2, Int>,
        known: &[usize],
    ) -> DraftTrain {
        let [b, n] = tokens.dims();
        let l = self.h.block;
        assert!(n.is_multiple_of(l) && n >= l, "sequences are whole blocks of {l} tokens");
        let nb = n / l;
        let rows = b * nb;
        assert_eq!(known.len(), rows, "a known length for every block");
        assert!(known.iter().all(|&k| k < l), "a known prefix is shorter than the block");
        let device = tokens.device();
        let (states, pooled, cond) = self.encode_blocks(tokens.clone(), b, nb, None);
        let seq_next = shifted_tokens(tokens.clone());
        // Only `known` of the plan is read by the token decoder's memory (it has none).
        let plan = TrainPlan::exact(Tensor::<2, Int>::zeros([rows, 1], &device));
        let entries = self.batched_entries(&tokens, &seq_next, &states, pooled, cond, &plan);
        let (windows, copy_windows) = self.block_windows(nb);
        let mut memory =
            entries.memory(false, &states, &windows, &copy_windows, &seq_next, &device);
        memory.chunk_blocks = self.h.memory_chunk;
        let (x, mask) = self.draft_input_rows(rollout.clone().reshape([rows, l]), known, b);
        let (rope, causal) = self.decoder_self(&device);
        let q_pos: Vec<usize> = (0..n).collect();
        let shape = PassShape {
            self_rope: &rope,
            self_mask: Some(causal),
            q_pos: &q_pos,
            rope_base: self.rope_base,
        };
        let kvs = self.decoder_kv(&memory);
        let h = self.draft_hidden(x, &shape, &kvs, &memory, &mask);
        let logits = crate::fused::linear_transposed(self.emb.weight.val(), h.clone());
        let target_logp = self.copy.target_logp(h, logits, &memory, rollout);
        let flags: Vec<f32> = known
            .iter()
            .flat_map(|&k| (0..l).map(move |i| if i > k { 1.0 } else { 0.0 }))
            .collect();
        let positions = Tensor::<2>::from_data(TensorData::new(flags, [b, n]), &device);
        DraftTrain { target_logp, positions }
    }

    /// The draft loss of [`Self::forward_train_draft`]: the mean negative log-probability of
    /// the rollout's tokens over the mask positions (1 when none: the loss is then 0).
    pub fn draft_loss(&self, out: &DraftTrain) -> Tensor<1> {
        let count = out.positions.clone().sum().clamp_min(1.0);
        (out.target_logp.clone().neg() * out.positions.clone()).sum() / count
    }

    /// This model with a fresh draft adapter of rank `rank` (the config follows), for training
    /// one on a base that has none. Replaces an adapter already there.
    pub fn with_draft(mut self, rank: usize, device: &Device) -> Self {
        assert!(rank > 0, "an adapter has a positive rank");
        self.h.draft_rank = rank;
        self.draft = Some(DraftAdapter::new(self.local_dim, rank, self.dec_blocks.len(), device));
        self
    }

    /// Freezes everything but the draft adapter (no gradients reach, no optimiser step moves,
    /// any other parameter). Needs an adapter.
    pub fn train_draft_only(mut self) -> Self {
        let draft = self.draft.take().expect("a model with a draft adapter");
        let mut frozen = self.no_grad();
        frozen.draft = Some(draft);
        frozen
    }

    /// Each token-decoder layer's keys and values of `memory`.
    pub fn decoder_kv(&self, memory: &Memory) -> Vec<LayerKv> {
        self.dec_blocks.iter().map(|b| b.cross.project(memory, self.rope_base)).collect()
    }

    /// The token decoder's self-attention tables (block positions 0..L) and causal mask.
    pub fn decoder_self(&self, device: &Device) -> (Rope, Tensor<2, Bool>) {
        let l = self.h.block;
        let pos: Vec<i32> = (0..l as i32).collect();
        let rope = Rope::new(0, l, self.head_dim, self.rope_base, 1.0, device);
        (rope, build_mask(device, &pos, &pos, None))
    }

    // ------------------------------------------------------------------ fast decode path

    /// The generator layers' memory attentions.
    pub fn generator_cross(&self) -> Vec<&MemoryAttention> {
        self.gen_blocks.iter().map(|b| &b.cross).collect()
    }

    /// The token-decoder layers' memory attentions.
    pub fn decoder_cross(&self) -> Vec<&MemoryAttention> {
        self.dec_blocks.iter().map(|b| &b.cross).collect()
    }

    pub fn copy_head(&self) -> &CopyHead {
        &self.copy
    }

    /// The backbone slots `[1, S, d]` of a condition `[1, 1, bb]`.
    pub fn slot_vectors(&self, cond: Tensor<3>) -> Tensor<3> {
        let (s, d) = (self.h.slots, self.local_dim);
        let b = cond.dims()[0];
        self.slots.forward(cond).reshape([b, s, d])
    }

    /// Retrieved-token entries `[1, Rt, d]` of their ids `[1, Rt]` (block-major, L per block).
    pub fn retrieved_vectors(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let (l, d) = (self.h.block, self.local_dim);
        let rt = ids.dims()[1];
        let pos = self.retrieved_pos.val().reshape([1, 1, l, d]).expand([1, rt / l, l, d]);
        self.emb.forward(ids) + pos.reshape([1, rt, d])
    }

    /// Known-prefix entries `[1, L - 1, d]` of encoder states `[1, L - 1, d]`.
    pub fn known_vectors(&self, states: Tensor<3>) -> Tensor<3> {
        states + self.known_seg.val().reshape([1, 1, self.local_dim])
    }

    /// [`Self::level_input`] with the tokenizer's tables `r`.
    pub fn level_input_with(
        &self,
        k: usize,
        zhat: Option<Tensor<3>>,
        r: &super::vq::Resampler,
    ) -> Tensor<3> {
        let d = self.local_dim;
        let level = self.level_emb.val().narrow(0, k, 1).reshape([1, 1, d]);
        match (k, zhat) {
            (0, _) | (_, None) => self.first_query.val().reshape([1, 1, d]) + level,
            (_, Some(z)) => {
                let x = self.gen_in.forward(self.tokenizer.pool_with(k, z, r));
                let n = x.dims()[1];
                x + level.expand([1, n, d])
            }
        }
    }

    /// The generator over one level's inputs `[1, q, d]` and a [`FastMemory`]: `[1, q, C]`.
    pub fn generator_fast(&self, x: Tensor<3>, self_rope: &Rope, memory: &FastMemory) -> Tensor<3> {
        let mut x = x;
        for (l, blk) in self.gen_blocks.iter().enumerate() {
            x = blk.forward_fast(x, self_rope, None, memory, l);
        }
        self.gen_head.forward(crate::fused::rms_norm(&self.gen_norm, x))
    }

    /// The token decoder over inputs `[1, L, d]` (causal) and a [`FastMemory`], with the copy
    /// head over `copy` ([`CopyHead::mix_biased`]): log-probabilities `[1, L, V]`.
    #[allow(clippy::type_complexity)]
    pub fn decoder_fast(
        &self,
        x: Tensor<3>,
        self_rope: &Rope,
        causal: Tensor<2, Bool>,
        memory: &FastMemory,
        copy: (
            Option<(&Tensor<3>, &Tensor<2, Int>, &Tensor<2>)>,
            Option<(Tensor<3>, &Tensor<2, Int>, &Tensor<2>)>,
        ),
    ) -> Tensor<3> {
        let mut x = x;
        for (l, blk) in self.dec_blocks.iter().enumerate() {
            x = blk.forward_fast(x, self_rope, Some(causal.clone()), memory, l);
        }
        let h = crate::fused::rms_norm(&self.dec_norm, x);
        let logits = crate::fused::linear_transposed(self.emb.weight.val(), h.clone());
        self.copy.mix_biased(h, logits, copy.0, copy.1)
    }

    /// Token-decoder inputs `[1, L, d]` of block tokens `[1, L]` (position i reads token
    /// i - 1), plus the projected reconstruction `[1, L, C]` when given.
    pub fn decoder_input_fast(&self, tokens: Tensor<2, Int>, zhat: Option<Tensor<3>>) -> Tensor<3> {
        let [b, l] = tokens.dims();
        let d = self.local_dim;
        let start = self.dec_start.val().reshape([1, 1, d]).expand([b, 1, d]);
        let x = Tensor::cat(vec![start, self.emb.forward(tokens.narrow(1, 0, l - 1))], 1);
        match zhat {
            Some(z) => x + self.z_in.forward(z),
            None => x,
        }
    }

    // ------------------------------------------------------------------ training

    /// The training forward of sequences `tokens` `[B, N]` (N a multiple of L) whose blocks have
    /// codes `codes` `[B * nb, Σℓ]` (the frozen tokenizer's [`BlockTokenizer::encode`] of each
    /// block, row-major), with the batch's random draws `plan`.
    ///
    /// The causality rule holds by construction: block b's memory reads encoder states of tokens
    /// before bL (the last `recent`), the backbone output of blocks before b, retrieved blocks
    /// before the recent window, and (generator only) its own first `known` states.
    pub fn forward_train(
        &self,
        tokens: Tensor<2, Int>,
        codes: Tensor<2, Int>,
        plan: &TrainPlan,
    ) -> TrainOut {
        let (code_logits, token, memory) =
            self.forward_inner(tokens, codes, plan, &TrainHooks::default(), true);
        let DecoderOut::Full(token_logp) = token else { unreachable!("asked for the full output") };
        TrainOut { code_logits, token_logp, memory }
    }

    /// [`Self::forward_train`] as training runs it: the token decoder's log-probabilities of
    /// the true tokens only ([`CopyHead::target_logp`]: reproducible on GPU, no `[B, N, V]`
    /// mixture), and the memory attention chunked by `memory_chunk` blocks.
    pub fn forward_train_targets(
        &self,
        tokens: Tensor<2, Int>,
        codes: Tensor<2, Int>,
        plan: &TrainPlan,
    ) -> TrainTargets {
        assert!(plan.select.is_none(), "a block mask needs forward_train_hooked");
        let (code_logits, token, _) =
            self.forward_inner(tokens, codes, plan, &TrainHooks::default(), false);
        let DecoderOut::Targets(token_target_logp) = token else {
            unreachable!("asked for the targets")
        };
        TrainTargets { code_logits, token_target_logp }
    }

    /// [`Self::forward_train_targets`] with the experiment hooks: an input transform on the
    /// local encoder's input, the block-subset mask of `plan` ([`TrainPlan::select`]), and
    /// optionally the decoder's hidden state and log-probabilities at given token ids
    /// ([`TrainHooks`]). With no hooks and no mask the values equal `forward_train_targets`'.
    /// In block-AR mode ([`HybridConfig::block_ar`]) the generator is skipped.
    pub fn forward_train_hooked(
        &self,
        tokens: Tensor<2, Int>,
        codes: Tensor<2, Int>,
        plan: &TrainPlan,
        hooks: &TrainHooks,
    ) -> TrainHooked {
        let (code_logits, token, _) = self.forward_inner(tokens, codes, plan, hooks, false);
        let t = match token {
            DecoderOut::Hooked(t) => *t,
            DecoderOut::Targets(target_logp) => {
                HookedTokens { target_logp, sparse: None, hidden: None }
            }
            DecoderOut::Full(_) => unreachable!("asked for the hooked output"),
        };
        TrainHooked {
            code_logits,
            token_target_logp: t.target_logp,
            sparse_logp: t.sparse,
            hidden: t.hidden,
        }
    }

    fn forward_inner(
        &self,
        tokens: Tensor<2, Int>,
        codes: Tensor<2, Int>,
        plan: &TrainPlan,
        hooks: &TrainHooks,
        full: bool,
    ) -> (Vec<Tensor<3>>, DecoderOut, Memory) {
        let [b, n] = tokens.dims();
        let l = self.h.block;
        assert!(n.is_multiple_of(l) && n >= l, "sequences are whole blocks of {l} tokens");
        let nb = n / l;
        assert_eq!(codes.dims()[0], b * nb, "codes for every block");
        let device = tokens.device();

        // Encoder, pooling, backbone; block b is conditioned on the backbone after block b - 1.
        let (states, pooled, cond) =
            self.encode_blocks(tokens.clone(), b, nb, hooks.input_transform);

        // Memories: built on the device, batched over the blocks (no host round trip).
        let seq_next = shifted_tokens(tokens.clone());
        let entries = self.batched_entries(&tokens, &seq_next, &states, pooled, cond, plan);
        let (windows, copy_windows) = self.block_windows(nb);
        let build = |with_known: bool| {
            let mut m =
                entries.memory(with_known, &states, &windows, &copy_windows, &seq_next, &device);
            m.chunk_blocks = self.h.memory_chunk;
            m
        };
        // Block-AR mode has no generator, so no generator memory.
        let gen_memory = (!self.h.block_ar).then(|| build(true));
        let dec_memory = build(false);
        self.forward_tail(tokens, plan, gen_memory, dec_memory, hooks, full)
    }

    /// Encoder states `[B, N, d]`, backbone inputs `[B, nb, bb]` and the blocks' conditions
    /// `[B, nb, bb]`.
    fn encode_blocks(
        &self,
        tokens: Tensor<2, Int>,
        b: usize,
        nb: usize,
        transform: Option<&dyn Fn(Tensor<3>) -> Tensor<3>>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let input = self.emb.forward(tokens);
        let input = match transform {
            Some(f) => f(input),
            None => input,
        };
        let states = self.encoder.forward(input, None);
        let pooled = self.pool_blocks(states.clone());
        let h = self.backbone.forward(pooled.clone(), None);
        let cond = if nb > 1 {
            Tensor::cat(vec![self.start_condition(b), h.narrow(1, 0, nb - 1)], 1)
        } else {
            self.start_condition(b)
        };
        (states, pooled, cond)
    }

    /// Per block, the visible range of the token states and the range the copy head may point
    /// into.
    #[allow(clippy::type_complexity)]
    fn block_windows(&self, nb: usize) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let l = self.h.block;
        let windows: Vec<(usize, usize)> =
            (0..nb).map(|blk| (blk * l - (blk * l).min(self.h.recent), blk * l)).collect();
        let copy_windows =
            windows.iter().map(|&(lo, hi)| (lo, hi.saturating_sub(1).max(lo))).collect();
        (windows, copy_windows)
    }

    /// The retrieval of every block of every row at once, on the device: per (row, block) the
    /// `retrieved_blocks` earlier blocks (among those entirely before the recent window) with
    /// the largest dot product of the block's condition `cond` `[B, nb, bb]` with their
    /// backbone inputs `pooled` `[B, nb, bb]`, ties to the lower block, in stream order.
    /// Returns the picked block indices `[B, nb, R]` (0 where none) and which slots are missing
    /// `[B, nb, R]` (`true`: fewer candidates than `R`; the missing ones come last). The same
    /// choice as [`Self::select_retrieved`]. A choice of indices: no gradient flows through it.
    pub(crate) fn select_retrieved_batched(
        &self,
        cond: Tensor<3>,
        pooled: Tensor<3>,
    ) -> (Tensor<3, Int>, Tensor<3, Bool>) {
        let [b, nb, _] = cond.dims();
        let (l, recent, count) = (self.h.block, self.h.recent, self.h.retrieved_blocks);
        assert!(count > 0, "retrieval needs retrieved_blocks > 0");
        let device = cond.device();
        // Scored in f32 even for bf16 activations, so rounding makes few ties the host's f32 sums
        // would not. (Not bit-exact with the host: CUDA f32 matmuls run on TF32. Retrieval is a
        // ranking heuristic, so a near-tie may resolve either way.)
        let f32 = |x: Tensor<3>| x.detach().cast(burn::tensor::FloatDType::F32);
        let scores = f32(cond).matmul(f32(pooled).swap_dims(1, 2)); // [B, blk, j]
        let idx = Tensor::<1, Int>::arange(0..nb as i64, &device);
        // Blocks j < last(blk) are candidates: (blk * L - recent) / L, none while blk * L <
        // recent.
        let last = idx
            .clone()
            .mul_scalar(l as i64)
            .sub_scalar(recent as i64)
            .clamp_min(0)
            .div_scalar(l as i64)
            .reshape([1, nb, 1]);
        let valid = idx.clone().reshape([1, 1, nb]).lower(last).expand([b, nb, nb]); // [B, blk, j]
        // Rank of each candidate: the valid candidates that beat it (a higher score, or an
        // equal score and a lower index).
        let sj = scores.clone().reshape([b, nb, nb, 1]);
        let sk = scores.reshape([b, nb, 1, nb]);
        let k_before_j = idx
            .clone()
            .reshape([1, 1, 1, nb])
            .lower(idx.clone().reshape([1, 1, nb, 1]))
            .expand([b, nb, nb, nb]);
        let beats = sk.clone().greater(sj.clone()).bool_or(sk.equal(sj).bool_and(k_before_j));
        let valid_k = valid.clone().reshape([b, nb, 1, nb]).expand([b, nb, nb, nb]);
        let rank = beats.bool_and(valid_k).int().sum_dim(3).reshape([b, nb, nb]);
        let picked = rank.lower_elem(count as i64).bool_and(valid); // [B, blk, j]
        // Ascending order: slot `r` holds the picked block with `r` picked blocks before it.
        let order = picked.clone().int().cumsum(2).sub_scalar(1);
        let slot = Tensor::<1, Int>::arange(0..count as i64, &device).reshape([1, 1, count, 1]);
        let at = picked
            .reshape([b, nb, 1, nb])
            .expand([b, nb, count, nb])
            .bool_and(
                order
                    .reshape([b, nb, 1, nb])
                    .expand([b, nb, count, nb])
                    .equal(slot.expand([b, nb, count, nb])),
            )
            .int();
        let picks = (at.clone() * idx.reshape([1, 1, 1, nb])).sum_dim(3).reshape([b, nb, count]);
        let missing = at.sum_dim(3).reshape([b, nb, count]).equal_elem(0);
        (picks, missing)
    }

    /// Per (row, block) the picked blocks' token ids and the token following each
    /// `[B, nb, R * L]` ([`retrieved_tokens`] on the device), 0 in the missing slots.
    fn gather_retrieved(
        &self,
        tokens: &Tensor<2, Int>,
        seq_next: &Tensor<2, Int>,
        picks: Tensor<3, Int>,
        missing: Tensor<3, Bool>,
    ) -> (Tensor<3, Int>, Tensor<3, Int>) {
        let [b, nb, r] = picks.dims();
        let l = self.h.block;
        let device = tokens.device();
        let within = Tensor::<1, Int>::arange(0..l as i64, &device).reshape([1, 1, 1, l]);
        let at =
            (picks.mul_scalar(l as i64).reshape([b, nb, r, 1]) + within).reshape([b, nb * r * l]);
        let missing = missing.reshape([b, nb, r, 1]).expand([b, nb, r, l]).reshape([b, nb, r * l]);
        let ids = tokens.clone().gather(1, at.clone()).reshape([b, nb, r * l]);
        let next = seq_next.clone().gather(1, at).reshape([b, nb, r * l]);
        (ids.mask_fill(missing.clone(), 0), next.mask_fill(missing, 0))
    }

    /// All blocks' memory entries at once ([`Self::block_entries`] for every block): `tokens`
    /// `[B, N]`, `seq_next` their successors, encoder `states` `[B, N, d]`, `pooled` and `cond`
    /// `[B, nb, bb]`.
    fn batched_entries(
        &self,
        tokens: &Tensor<2, Int>,
        seq_next: &Tensor<2, Int>,
        states: &Tensor<3>,
        pooled: Tensor<3>,
        cond: Tensor<3>,
        plan: &TrainPlan,
    ) -> BatchedEntries {
        let [b, nb, _] = cond.dims();
        let device = tokens.device();
        let (d, l, s) = (self.local_dim, self.h.block, self.h.slots);
        let blocks = self.h.retrieved_blocks;
        let rt = blocks * l;
        let retrieved = (rt > 0).then(|| {
            let (picks, missing) = self.select_retrieved_batched(cond.clone(), pooled);
            let (ids, next) = self.gather_retrieved(tokens, seq_next, picks, missing.clone());
            let hidden =
                missing.reshape([b, nb, blocks, 1]).expand([b, nb, blocks, l]).reshape([b, nb, rt]);
            let pos_emb = self
                .retrieved_pos
                .val()
                .reshape([1, 1, l, d])
                .expand([1, blocks, l, d])
                .reshape([1, 1, rt, d])
                .expand([b, nb, rt, d]);
            let vectors =
                self.emb.forward(ids.reshape([b, nb * rt])).reshape([b, nb, rt, d]) + pos_emb;
            (vectors, next, hidden)
        });
        let slots = self.slots.forward(cond).reshape([b, nb, s, d]);
        let known = states.clone().reshape([b, nb, l, d]).narrow(2, 0, l - 1)
            + self.known_seg.val().reshape([1, 1, 1, d]);
        let lens: Vec<i64> = plan.known.iter().map(|&k| k as i64).collect();
        let lens = Tensor::<3, Int>::from_data(TensorData::new(lens, [b, nb, 1]), &device);
        let known_hidden = Tensor::<1, Int>::arange(0..(l - 1) as i64, &device)
            .reshape([1, 1, l - 1])
            .greater_equal(lens.expand([b, nb, l - 1]));
        BatchedEntries { slots, retrieved, known, known_hidden, block: l }
    }

    /// The generator and token decoder over the memories (the rest of the training forward).
    /// `gen_memory` is None in block-AR mode: no generator, ẑ = 0 on every block, and the
    /// returned memory is the token decoder's.
    fn forward_tail(
        &self,
        tokens: Tensor<2, Int>,
        plan: &TrainPlan,
        gen_memory: Option<Memory>,
        dec_memory: Memory,
        hooks: &TrainHooks,
        full: bool,
    ) -> (Vec<Tensor<3>>, DecoderOut, Memory) {
        let [b, n] = tokens.dims();
        let l = self.h.block;
        let nb = n / l;
        let rows = b * nb;
        let device = tokens.device();
        let d = self.local_dim;

        // Generator: all levels in one pass, block-diagonal between levels.
        let depth = self.h.depth();
        let mut code_logits = Vec::new();
        let mut zsum: Option<Tensor<3>> = None;
        if let Some(gen_memory) = &gen_memory {
            let mut contributions = Vec::with_capacity(depth);
            for k in 0..depth {
                let at = self.h.level_offset(k);
                let level_codes = plan.cond_codes.clone().narrow(1, at, self.h.levels[k]);
                contributions.push(self.tokenizer.contribution(k, level_codes));
            }
            let mut inputs = Vec::with_capacity(depth);
            for (k, c) in contributions.iter().enumerate() {
                let x = self.level_input(k, zsum.clone());
                let [_, q, _] = x.dims();
                inputs.push(x.expand([rows, q, d]));
                zsum = Some(match zsum {
                    Some(z) => z + c.clone(),
                    None => c.clone(),
                });
            }
            let gx = Tensor::cat(inputs, 1);
            let q = gx.dims()[1];
            let gx = gx.reshape([b, nb, q, d]);
            let self_rope =
                Rope::at(&self.level_positions(), self.head_dim, self.rope_base, &device);
            let q_pos: Vec<usize> =
                (0..nb).flat_map(|blk| std::iter::repeat_n(blk * l, q)).collect();
            let shape = PassShape {
                self_rope: &self_rope,
                self_mask: Some(self.level_mask(&device)),
                q_pos: &q_pos,
                rope_base: self.rope_base,
            };
            let kvs = self.generator_kv(gen_memory);
            let out =
                self.run_generator(gx, &shape, &kvs, gen_memory).reshape([rows, q, self.h.latent]);
            code_logits = (0..depth)
                .map(|k| {
                    let z = out.clone().narrow(1, self.h.level_offset(k), self.h.levels[k]);
                    self.tokenizer.code_logits(k, z)
                })
                .collect();
        }

        // Token decoder on the corrupted reconstruction (or none).
        let zhat = zsum.map(|zhat| {
            let zmask: Vec<f32> = plan.zero.iter().map(|&z| if z { 0.0 } else { 1.0 }).collect();
            (zhat, Tensor::<1>::from_data(TensorData::new(zmask, [rows]), &device))
        });
        let tokens_all = tokens.clone();
        let x = self.decoder_input(tokens.reshape([rows, l]), zhat, b);
        let token =
            if full || (plan.select.is_none() && !hooks.hidden && hooks.sparse_ids.is_none()) {
                let (dec_rope, causal) = self.decoder_self(&device);
                let q_pos: Vec<usize> = (0..n).collect();
                let shape = PassShape {
                    self_rope: &dec_rope,
                    self_mask: Some(causal),
                    q_pos: &q_pos,
                    rope_base: self.rope_base,
                };
                let kvs = self.decoder_kv(&dec_memory);
                if full {
                    assert!(plan.select.is_none(), "the full forward has no block mask");
                    DecoderOut::Full(self.run_decoder(x, &shape, &kvs, &dec_memory))
                } else {
                    DecoderOut::Targets(self.run_decoder_targets(
                        x,
                        &shape,
                        &kvs,
                        &dec_memory,
                        tokens_all,
                    ))
                }
            } else {
                DecoderOut::Hooked(Box::new(self.decode_selected(
                    x,
                    &tokens_all,
                    &dec_memory,
                    plan,
                    hooks,
                )))
            };
        (code_logits, token, gen_memory.unwrap_or(dec_memory))
    }

    /// The token decoder on the blocks `plan.select` picks (all when None) only, with the
    /// outputs `hooks` asks for, zero at the other blocks. Rows with the same selection run
    /// together; each group's memory is the batch rows' and selected blocks' part of
    /// `dec_memory`, so a block's values do not depend on which others are selected.
    fn decode_selected(
        &self,
        x: Tensor<4>,
        tokens: &Tensor<2, Int>,
        dec_memory: &Memory,
        plan: &TrainPlan,
        hooks: &TrainHooks,
    ) -> HookedTokens {
        let [b, n] = tokens.dims();
        let l = self.h.block;
        let nb = n / l;
        let d = self.local_dim;
        let device = tokens.device();
        let selected = |row: usize| -> Vec<usize> {
            (0..nb).filter(|&k| plan.select.as_ref().is_none_or(|s| s[row * nb + k])).collect()
        };
        let mut groups: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        for row in 0..b {
            let blocks = selected(row);
            if blocks.is_empty() {
                continue;
            }
            match groups.iter_mut().find(|g| g.0 == blocks) {
                Some(g) => g.1.push(row),
                None => groups.push((blocks, vec![row])),
            }
        }
        let index = |v: &[usize]| {
            let v: Vec<i64> = v.iter().map(|&i| i as i64).collect();
            let len = v.len();
            Tensor::<1, Int>::from_data(TensorData::new(v, [len]), &device)
        };
        let want_hidden = hooks.hidden;
        let k_ids = hooks.sparse_ids.as_ref().map(|ids| ids.dims()[2]);
        let (dec_rope, causal) = self.decoder_self(&device);
        let (mut logps, mut hiddens, mut sparses) = (Vec::new(), Vec::new(), Vec::new());
        for (blocks, rows) in &groups {
            let (rows_idx, blocks_idx) = (index(rows), index(blocks));
            let (g, m) = (rows.len(), blocks.len());
            let xg = x.clone().select(0, rows_idx.clone()).select(1, blocks_idx.clone());
            let mut mem = dec_memory.select(rows_idx.clone(), blocks, blocks_idx.clone());
            mem.chunk_blocks = self.h.memory_chunk;
            let q_pos: Vec<usize> = blocks.iter().flat_map(|&blk| blk * l..(blk + 1) * l).collect();
            let shape = PassShape {
                self_rope: &dec_rope,
                self_mask: Some(causal.clone()),
                q_pos: &q_pos,
                rope_base: self.rope_base,
            };
            let kvs = self.decoder_kv(&mem);
            let mut xg = xg;
            for (blk, kv) in self.dec_blocks.iter().zip(&kvs) {
                xg = blk.forward(xg, &shape, kv, &mem);
            }
            let h = crate::fused::rms_norm(&self.dec_norm, xg).reshape([g, m * l, d]);
            let logits = crate::fused::linear_transposed(self.emb.weight.val(), h.clone());
            let blockwise = |t: Tensor<3, Int>| -> Tensor<3, Int> {
                let c = t.dims()[2];
                t.reshape([b, nb, l * c])
                    .select(0, rows_idx.clone())
                    .select(1, blocks_idx.clone())
                    .reshape([g, m * l, c])
            };
            let targets = blockwise(tokens.clone().unsqueeze_dim::<3>(2)).reshape([g, m * l]);
            let logp = self.copy.target_logp(h.clone(), logits.clone(), &mem, targets);
            logps.push((rows.clone(), blocks.clone(), logp.unsqueeze_dim::<3>(2)));
            if let (Some(ids), Some(k)) = (&hooks.sparse_ids, k_ids) {
                let ids = blockwise(ids.clone());
                let cols: Vec<Tensor<3>> = (0..k)
                    .map(|c| {
                        let col = ids.clone().narrow(2, c, 1).reshape([g, m * l]);
                        self.copy
                            .target_logp(h.clone(), logits.clone(), &mem, col)
                            .unsqueeze_dim::<3>(2)
                    })
                    .collect();
                sparses.push((rows.clone(), blocks.clone(), Tensor::cat(cols, 2)));
            }
            if want_hidden {
                hiddens.push((rows.clone(), blocks.clone(), h));
            }
        }
        let place = |pieces: &[(Vec<usize>, Vec<usize>, Tensor<3>)], c: usize| {
            place_blocks(pieces, b, nb, l, c, &device)
        };
        HookedTokens {
            target_logp: place(&logps, 1).reshape([b, n]),
            sparse: k_ids.map(|k| place(&sparses, k)),
            hidden: want_hidden.then(|| place(&hiddens, d)),
        }
    }

    /// Vocabulary-head logits `[B, len, V]` of the decoder's hidden states at positions
    /// `start..start + len` of `hidden` `[B, N, d]` ([`TrainHooked::hidden`]): the training
    /// forward's logits, one chunk at a time (before the copy mixture).
    pub fn vocab_logits_chunk(&self, hidden: &Tensor<3>, start: usize, len: usize) -> Tensor<3> {
        crate::fused::linear_transposed(self.emb.weight.val(), hidden.clone().narrow(1, start, len))
    }

    /// The vocabulary-head log-probabilities `[B, N, K]` at token ids `ids` `[B, N, K]` and the
    /// normalisers `logsumexp(logits)` `[B, N]`, of `hidden` `[B, N, d]`: positions in chunks
    /// of `positions` (so only `[B, positions, V]` logits live at once), the logsumexp over
    /// the vocabulary in chunks of `vocab` ([`chunked_logsumexp`]). Equals the dense
    /// log-softmax gathered at `ids`.
    pub fn vocab_sparse_logp(
        &self,
        hidden: &Tensor<3>,
        ids: &Tensor<3, Int>,
        positions: usize,
        vocab: usize,
    ) -> (Tensor<3>, Tensor<2>) {
        let [b, n, _] = hidden.dims();
        let positions = positions.clamp(1, n);
        let (mut logps, mut norms) = (Vec::new(), Vec::new());
        for start in (0..n).step_by(positions) {
            let len = positions.min(n - start);
            let logits = self.vocab_logits_chunk(hidden, start, len);
            let lse = chunked_logsumexp(logits.clone(), vocab);
            let picked = logits.gather(2, ids.clone().narrow(1, start, len));
            logps.push(picked - lse.clone().reshape([b, len, 1]));
            norms.push(lse);
        }
        (Tensor::cat(logps, 1), Tensor::cat(norms, 1))
    }

    /// The training losses of [`Self::forward_train`]'s outputs: the code loss (true codes
    /// `codes` `[B * nb, Σℓ]`, level weights ℓ_k^-alpha over each level's positions) and the
    /// token loss over each block's positions from its known prefix on.
    pub fn loss(
        &self,
        out: &TrainOut,
        tokens: Tensor<2, Int>,
        codes: Tensor<2, Int>,
        plan: &TrainPlan,
    ) -> HybridLoss {
        let [b, n] = tokens.dims();
        let logp = out.token_logp.clone().gather(2, tokens.clone().unsqueeze_dim::<3>(2));
        self.losses(&out.code_logits, logp.reshape([b, n]), tokens, codes, plan)
    }

    /// [`Self::loss`] of [`Self::forward_train_targets`]'s outputs (the same values).
    pub fn loss_targets(
        &self,
        out: &TrainTargets,
        tokens: Tensor<2, Int>,
        codes: Tensor<2, Int>,
        plan: &TrainPlan,
    ) -> HybridLoss {
        self.losses(&out.code_logits, out.token_target_logp.clone(), tokens, codes, plan)
    }

    /// [`Self::loss`] of [`Self::forward_train_hooked`]'s outputs: the token loss averages over
    /// the selected blocks' supervised positions ([`TrainPlan::select`]).
    pub fn loss_hooked(
        &self,
        out: &TrainHooked,
        tokens: Tensor<2, Int>,
        codes: Tensor<2, Int>,
        plan: &TrainPlan,
    ) -> HybridLoss {
        self.losses(&out.code_logits, out.token_target_logp.clone(), tokens, codes, plan)
    }

    /// Both losses from the code logits and the true tokens' log-probabilities `[B, N]`.
    fn losses(
        &self,
        code_logits: &[Tensor<3>],
        token_logp: Tensor<2>,
        tokens: Tensor<2, Int>,
        codes: Tensor<2, Int>,
        plan: &TrainPlan,
    ) -> HybridLoss {
        let [b, n] = tokens.dims();
        let l = self.h.block;
        let device = tokens.device();
        let alpha = self.h.level_alpha;
        let mut per_level = Vec::new();
        let mut weighted: Option<Tensor<1>> = None;
        let mut total = 0.0;
        for (k, logits) in code_logits.iter().enumerate() {
            let n_k = self.h.levels[k];
            let target = codes.clone().narrow(1, self.h.level_offset(k), n_k).unsqueeze_dim::<3>(2);
            let ce = log_softmax(logits.clone(), 2).gather(2, target).neg().mean();
            let w = (n_k as f64).powf(-alpha) * n_k as f64;
            total += w;
            weighted = Some(match weighted {
                Some(s) => s + ce.clone() * w,
                None => ce.clone() * w,
            });
            per_level.push(ce);
        }
        let code = match weighted {
            Some(w) => w / total,
            None => Tensor::<1>::zeros([1], &device),
        };
        let nll = token_logp.neg();
        let nb = n / l;
        let mask: Vec<f32> = (0..b * n)
            .map(|i| {
                let (row, t) = (i / n, i % n);
                let picked = plan.select.as_ref().is_none_or(|s| s[row * nb + t / l]);
                if picked && t % l >= plan.known[row * nb + t / l] { 1.0 } else { 0.0 }
            })
            .collect();
        let mask = Tensor::<2>::from_data(TensorData::new(mask, [b, n]), &device);
        let token = (nll * mask.clone()).sum() / mask.sum().clamp_min(1.0);
        HybridLoss { code, token, per_level }
    }
}

/// The patch-level input of the local encoder (8e) for [`TrainHooks::input_transform`]: every
/// group of `k` consecutive embeddings `[B, N, d]` replaced by its mean (the same value at each
/// of the group's `k` positions), so the encoder keeps one position per token and the backbone
/// one per block. `N` must be a multiple of `k`; groups then never straddle a block when `k`
/// divides the block length. `k = 1` is the identity.
pub fn patch_average(x: Tensor<3>, k: usize) -> Tensor<3> {
    if k == 1 {
        return x;
    }
    let [b, n, d] = x.dims();
    assert!(n.is_multiple_of(k), "{n} positions are not groups of {k}");
    let mean = x.reshape([b, n / k, k, d]).mean_dim(2);
    mean.expand([b, n / k, k, d]).reshape([b, n, d])
}

/// `logsumexp` over the last dimension of `logits` `[B, N, V]` `[B, N]`, with the exponentials
/// taken over chunks of `chunk` vocabulary entries (the maximum, detached, is shared) so only
/// `[B, N, chunk]` temporaries exist beyond the logits.
pub fn chunked_logsumexp(logits: Tensor<3>, chunk: usize) -> Tensor<2> {
    let [b, n, v] = logits.dims();
    let chunk = chunk.clamp(1, v);
    let top = logits.clone().max_dim(2).detach();
    let mut sum: Option<Tensor<3>> = None;
    for start in (0..v).step_by(chunk) {
        let len = chunk.min(v - start);
        let part = (logits.clone().narrow(2, start, len) - top.clone()).exp().sum_dim(2);
        sum = Some(match sum {
            Some(s) => s + part,
            None => part,
        });
    }
    (sum.expect("a non-empty vocabulary").log() + top).reshape([b, n])
}

/// Per-group block outputs `(rows, blocks, [g, m * L, c])` laid out as `[B, nb * L, c]`, zero
/// where a row's block is not in its group.
fn place_blocks(
    pieces: &[(Vec<usize>, Vec<usize>, Tensor<3>)],
    b: usize,
    nb: usize,
    l: usize,
    c: usize,
    device: &Device,
) -> Tensor<3> {
    let zeros = |blocks: usize| Tensor::<3>::zeros([1, blocks * l, c], device);
    let rows = (0..b)
        .map(|row| {
            let found = pieces.iter().find_map(|(rows, blocks, t)| {
                rows.iter().position(|&r| r == row).map(|i| (blocks, t.clone().narrow(0, i, 1)))
            });
            let Some((blocks, t)) = found else { return zeros(nb) };
            let (mut parts, mut next, mut at) = (Vec::new(), 0, 0);
            while at < blocks.len() {
                let start = blocks[at];
                let mut run = 1;
                while at + run < blocks.len() && blocks[at + run] == start + run {
                    run += 1;
                }
                if start > next {
                    parts.push(zeros(start - next));
                }
                parts.push(t.clone().narrow(1, at * l, run * l));
                next = start + run;
                at += run;
            }
            if next < nb {
                parts.push(zeros(nb - next));
            }
            Tensor::cat(parts, 1)
        })
        .collect();
    Tensor::cat(rows, 0)
}

/// The tokens of the `picked` blocks of `seq` (L each) and the token following each.
pub fn retrieved_tokens(seq: &[i32], picked: &[usize], l: usize) -> (Vec<i32>, Vec<i32>) {
    let mut ids = Vec::with_capacity(picked.len() * l);
    let mut next = Vec::with_capacity(picked.len() * l);
    for &j in picked {
        for t in j * l..(j + 1) * l {
            ids.push(seq[t]);
            next.push(seq.get(t + 1).copied().unwrap_or(0));
        }
    }
    (ids, next)
}

/// The tokens following each of `tokens` `[B, N]` (0 after a row's last): the copy head's
/// targets.
fn shifted_tokens(tokens: Tensor<2, Int>) -> Tensor<2, Int> {
    let [b, n] = tokens.dims();
    let device = tokens.device();
    if n == 1 {
        return Tensor::<2, Int>::zeros([b, 1], &device);
    }
    Tensor::cat(vec![tokens.narrow(1, 1, n - 1), Tensor::<2, Int>::zeros([b, 1], &device)], 1)
}

/// Every block's memory entries of a training batch, batched over the blocks
/// ([`HybridLm::batched_entries`]): the same entries [`HybridLm::block_entries`] builds per
/// block, as tensors `[B, nb, ..]` built without leaving the device.
pub(crate) struct BatchedEntries {
    /// Backbone slots `[B, nb, S, d]`.
    slots: Tensor<4>,
    /// Retrieved-token vectors `[B, nb, Rt, d]`, the token following each `[B, nb, Rt]` and
    /// which are missing `[B, nb, Rt]`.
    retrieved: Option<(Tensor<4>, Tensor<3, Int>, Tensor<3, Bool>)>,
    /// The known prefix's encoder states `[B, nb, L - 1, d]` and which are hidden.
    known: Tensor<4>,
    known_hidden: Tensor<3, Bool>,
    block: usize,
}

impl BatchedEntries {
    /// The memory of all blocks, with the known prefix (generator) or without (token decoder),
    /// over the token states `states` `[B, N, d]` and the tokens following them `seq_next`.
    fn memory(
        &self,
        with_known: bool,
        states: &Tensor<3>,
        windows: &[(usize, usize)],
        copy_windows: &[(usize, usize)],
        seq_next: &Tensor<2, Int>,
        device: &Device,
    ) -> Memory {
        let [b, nb, s, _] = self.slots.dims();
        let l = self.block;
        let mut vectors = vec![self.slots.clone()];
        let mut hidden = vec![Tensor::<3, Int>::zeros([b, nb, s], device).bool()];
        let mut shared = s;
        let mut copy = None;
        if let Some((v, next, h)) = &self.retrieved {
            let rt = v.dims()[2];
            vectors.push(v.clone());
            hidden.push(h.clone());
            copy = Some((s, rt, next.clone()));
            shared += rt;
        }
        // Positions (static): slots and retrieved tokens at the block's start, the known
        // prefix at `start + i`.
        let mut pos = Vec::with_capacity(nb * (shared + l));
        for blk in 0..nb {
            let start = blk * l;
            pos.extend(std::iter::repeat_n(start, shared));
            if with_known {
                pos.extend((0..l - 1).map(|i| start + i));
            }
        }
        if with_known {
            vectors.push(self.known.clone());
            hidden.push(self.known_hidden.clone());
        }
        Memory {
            chunk_blocks: 0,
            nb,
            seq: Some(states.clone()),
            seq_start: 0,
            windows: windows.to_vec(),
            copy_windows: copy_windows.to_vec(),
            seq_next: Some(seq_next.clone()),
            extra: Tensor::cat(vectors, 2),
            extra_pos: pos,
            extra_hidden: Tensor::cat(hidden, 2),
            copy_extra: copy,
        }
    }
}

/// One block's per-block memory entries ([`HybridLm::block_entries`]): vectors `[B, 1, E_i,
/// d]` by segment (slots, retrieved, known prefix), per batch row the hidden flags, the
/// positions, the copy segment, and the shape of the part both passes share (segments, flags,
/// positions without the known prefix).
pub struct Entries {
    vectors: Vec<Tensor<4>>,
    hidden: Vec<Vec<bool>>,
    pos: Vec<usize>,
    copy: Option<(usize, usize, Tensor<3, Int>)>,
    shared: (usize, Vec<Vec<bool>>, Vec<usize>),
}

impl Entries {
    /// The memory of these blocks (one `Entries` per block, in order), with the known prefix
    /// (generator) or without (token decoder), over the token states `seq` at `seq_start`.
    #[allow(clippy::too_many_arguments)]
    pub fn memory(
        blocks: &[Entries],
        with_known: bool,
        seq: Option<Tensor<3>>,
        seq_start: usize,
        windows: &[(usize, usize)],
        copy_windows: &[(usize, usize)],
        seq_next: Option<Tensor<2, Int>>,
        device: &Device,
    ) -> Memory {
        let nb = blocks.len();
        let mut vectors = Vec::with_capacity(nb);
        let mut pos = Vec::new();
        let mut hidden_rows: Vec<Vec<bool>> = Vec::new();
        let mut copies = Vec::new();
        for (i, e) in blocks.iter().enumerate() {
            let (segments, hidden, p) = if with_known {
                (e.vectors.len(), e.hidden.clone(), e.pos.clone())
            } else {
                e.shared.clone()
            };
            vectors.push(Tensor::cat(e.vectors[..segments].to_vec(), 2));
            pos.extend(p);
            for (row, h) in hidden.into_iter().enumerate() {
                if i == 0 {
                    hidden_rows.push(h);
                } else {
                    hidden_rows[row].extend(h);
                }
            }
            if let Some(c) = &e.copy {
                copies.push(c.clone());
            }
        }
        let extra = Tensor::cat(vectors, 1);
        let [b, _, e, _] = extra.dims();
        let flat: Vec<bool> = hidden_rows.into_iter().flatten().collect();
        let extra_hidden = Tensor::from_data(TensorData::new(flat, [b, nb, e]), device);
        let copy_extra = (copies.len() == nb && nb > 0).then(|| {
            let (off, len) = (copies[0].0, copies[0].1);
            (off, len, Tensor::cat(copies.into_iter().map(|c| c.2).collect(), 1))
        });
        Memory {
            chunk_blocks: 0,
            nb,
            seq,
            seq_start,
            windows: windows.to_vec(),
            copy_windows: copy_windows.to_vec(),
            seq_next,
            extra,
            extra_pos: pos,
            extra_hidden,
            copy_extra,
        }
    }
}

#[cfg(test)]
mod tests {
    //! The batched, on-device training memory against the per-block host construction it
    //! replaced ([`HybridLm::select_retrieved`], [`HybridLm::block_entries`],
    //! [`Entries::memory`]).
    use super::*;
    use crate::{tiny_hybrid, tiny_v2};

    /// The tests share the CPU device's random stream (weight init), so they run one at a time.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn model() -> (HybridLm, NcmConfig, Device) {
        let device = Device::flex();
        let cfg = tiny_hybrid(tiny_v2(2, 2, 4));
        device.seed(5);
        (HybridLm::new(&cfg, &device), cfg, device)
    }

    /// The adapter's residual is selected, not multiplied: a non-finite residual at an unmarked
    /// position (0 * inf would be NaN) leaves that position at exactly zero.
    #[test]
    fn the_adapter_delta_selects_instead_of_multiplying() {
        let _s = serial();
        let device = Device::flex();
        device.seed(7);
        let mut adapter = DraftAdapter::new(8, 2, 1, &device);
        // An up projection of infinities: the residual is non-finite wherever it is computed.
        adapter.up[0].weight =
            Param::from_tensor(Tensor::<2>::full([2, 8], f32::INFINITY, &device));
        let x = Tensor::<4>::random([1, 2, 4, 8], burn::tensor::Distribution::Default, &device);
        let flags = vec![0, 0, 1, 0, 0, 1, 0, 0];
        let mask =
            Tensor::<4, Int>::from_data(TensorData::new(flags, [1, 2, 4, 1]), &device).bool();
        let delta: Vec<f32> =
            adapter.delta(0, x, &mask).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        for (i, row) in delta.chunks(8).enumerate() {
            let marked = i == 2 || i == 5;
            for v in row {
                if marked {
                    assert!(v.is_infinite() || v.is_nan(), "row {i} is the adapter's");
                } else {
                    assert!(*v == 0.0, "row {i}: an unmarked position got {v}");
                }
            }
        }
    }

    fn ints<const D: usize>(t: Tensor<D, Int>) -> Vec<i64> {
        t.into_data().convert::<i64>().try_to_vec::<i64>().expect("ints")
    }

    fn flags(t: Tensor<3, Bool>) -> Vec<bool> {
        ints(t.int()).iter().map(|&v| v != 0).collect()
    }

    /// The old host construction of both passes' memories.
    fn memories_host(
        m: &HybridLm,
        tokens: &Tensor<2, Int>,
        states: &Tensor<3>,
        pooled: Tensor<3>,
        cond: Tensor<3>,
        plan: &TrainPlan,
    ) -> (Memory, Memory) {
        let [b, n] = tokens.dims();
        let (l, d) = (m.h.block, m.local_dim);
        let nb = n / l;
        let device = tokens.device();
        let host: Vec<i32> =
            tokens.clone().into_data().convert::<i32>().try_to_vec::<i32>().unwrap();
        let rows_of = |x: Tensor<3>| -> Vec<Vec<f32>> {
            let w = x.dims()[2];
            let v: Vec<f32> = x.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
            (0..b * nb).map(|r| v[r * w..(r + 1) * w].to_vec()).collect()
        };
        let pooled_host = rows_of(pooled);
        let cond_host = rows_of(cond.clone());
        let known_states = states.clone().reshape([b, nb, l, d]).narrow(2, 0, l - 1);
        let mut per_block = Vec::with_capacity(nb);
        for blk in 0..nb {
            let retrieved: Vec<(Vec<i32>, Vec<i32>)> = (0..b)
                .map(|row| {
                    let seq = &host[row * n..(row + 1) * n];
                    let pooled = &pooled_host[row * nb..(row + 1) * nb];
                    let picked = m.select_retrieved(&cond_host[row * nb + blk], pooled, blk);
                    retrieved_tokens(seq, &picked, l)
                })
                .collect();
            let lens: Vec<usize> = (0..b).map(|row| plan.known[row * nb + blk]).collect();
            let known = known_states.clone().narrow(1, blk, 1).reshape([b, l - 1, d]);
            let c = cond.clone().narrow(1, blk, 1);
            per_block.push(m.block_entries(c, &retrieved, Some((known, &lens)), blk * l));
        }
        let (windows, copy_windows) = m.block_windows(nb);
        let next: Vec<i32> =
            (0..b * n).map(|i| if (i + 1) % n == 0 { 0 } else { host[i + 1] }).collect();
        let seq_next = Tensor::<2, Int>::from_data(TensorData::new(next, [b, n]), &device);
        let build = |with_known| {
            let mut mem = Entries::memory(
                &per_block,
                with_known,
                Some(states.clone()),
                0,
                &windows,
                &copy_windows,
                Some(seq_next.clone()),
                &device,
            );
            mem.chunk_blocks = m.h.memory_chunk;
            mem
        };
        (build(true), build(false))
    }

    fn batch(cfg: &NcmConfig, device: &Device, b: usize, nb: usize, seed: u64) -> Tensor<2, Int> {
        let l = cfg.hybrid.as_ref().unwrap().block;
        let mut state = seed;
        let toks: Vec<i32> = (0..b * nb * l)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 33) as usize % cfg.vocab_size) as i32
            })
            .collect();
        Tensor::<2, Int>::from_data(TensorData::new(toks, [b, nb * l]), device)
    }

    fn plan_for(m: &HybridLm, codes: Tensor<2, Int>) -> TrainPlan {
        let mut state = 0.37f64;
        let mut uniform = || {
            state = (state * 991.0 + 0.13).fract();
            state
        };
        TrainPlan::sample(&m.h, codes, &mut uniform)
    }

    /// Exact ties (repeated blocks) and blocks with fewer candidates than `retrieved_blocks`:
    /// the device selection is `select_retrieved` per row and block.
    #[test]
    fn batched_selection_matches_select_retrieved() {
        let _serial = serial();
        let (m, cfg, device) = model();
        let (b, nb, bb) = (3, 14, cfg.bb_dim);
        let mut state = 17u64;
        let mut small = |modulo: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % modulo) as f32
        };
        // Integer values from a tiny set so scores tie exactly; every second block repeats
        // its predecessor.
        let mut pooled = vec![0f32; b * nb * bb];
        for row in 0..b {
            for blk in 0..nb {
                for k in 0..bb {
                    pooled[(row * nb + blk) * bb + k] =
                        if blk % 2 == 1 { pooled[(row * nb + blk - 1) * bb + k] } else { small(2) };
                }
            }
        }
        let cond: Vec<f32> = (0..b * nb * bb).map(|_| small(3)).collect();
        let pooled_t =
            Tensor::<3>::from_data(TensorData::new(pooled.clone(), [b, nb, bb]), &device);
        let cond_t = Tensor::<3>::from_data(TensorData::new(cond.clone(), [b, nb, bb]), &device);
        let (picks, missing) = m.select_retrieved_batched(cond_t, pooled_t);
        let (picks, missing) = (ints(picks), flags(missing));
        let r = m.h.retrieved_blocks;
        let (mut few, mut ties) = (0, 0);
        for row in 0..b {
            let rows: Vec<Vec<f32>> = (0..nb)
                .map(|j| pooled[(row * nb + j) * bb..(row * nb + j + 1) * bb].to_vec())
                .collect();
            for blk in 0..nb {
                let c = &cond[(row * nb + blk) * bb..(row * nb + blk + 1) * bb];
                let want = m.select_retrieved(c, &rows, blk);
                few += (want.len() < r) as usize;
                // Blocks 2k and 2k + 1 are equal, so their scores tie exactly.
                ties += want.iter().any(|j| j % 2 == 0 && want.contains(&(j + 1))) as usize;
                let at = (row * nb + blk) * r;
                let got: Vec<usize> =
                    (0..r).filter(|&i| !missing[at + i]).map(|i| picks[at + i] as usize).collect();
                assert_eq!(got, want, "row {row} block {blk}");
                for i in want.len()..r {
                    assert!(
                        missing[at + i] && picks[at + i] == 0,
                        "row {row} block {blk} slot {i}"
                    );
                }
            }
        }
        assert!(few > 0, "some blocks have fewer candidates than retrieved_blocks");
        assert!(ties > 0, "some selections involve tied scores");
    }

    /// The batched memories equal the per-block host ones, and the training loss with them
    /// equals the loss with the host construction.
    #[test]
    fn batched_memory_and_loss_match_the_host_construction() {
        let _serial = serial();
        let (m, cfg, device) = model();
        let (b, nb) = (2, 9);
        let l = m.h.block;
        let tokens = batch(&cfg, &device, b, nb, 3);
        let codes = m.tokenizer().encode(tokens.clone().reshape([b * nb, l]));
        let plan = plan_for(&m, codes.clone());
        assert!(plan.known.iter().any(|&k| k > 0), "some known prefixes");

        let (states, pooled, cond) = m.encode_blocks(tokens.clone(), b, nb, None);
        let seq_next = shifted_tokens(tokens.clone());
        let entries =
            m.batched_entries(&tokens, &seq_next, &states, pooled.clone(), cond.clone(), &plan);
        let (windows, copy_windows) = m.block_windows(nb);
        let (host_gen, host_dec) = memories_host(&m, &tokens, &states, pooled, cond, &plan);
        for (with_known, host) in [(true, host_gen), (false, host_dec)] {
            let got =
                entries.memory(with_known, &states, &windows, &copy_windows, &seq_next, &device);
            assert_eq!(got.extra_pos, host.extra_pos);
            assert_eq!(flags(got.extra_hidden.clone()), flags(host.extra_hidden.clone()));
            let diff: f32 = (got.extra.clone() - host.extra.clone()).abs().max().into_scalar();
            assert!(diff == 0.0, "entries differ by {diff}");
            let (go, gl, gn) = got.copy_extra.clone().expect("copy");
            let (ho, hl, hn) = host.copy_extra.clone().expect("copy");
            assert_eq!((go, gl), (ho, hl));
            assert_eq!(ints(gn), ints(hn));
            assert_eq!(ints(got.seq_next.clone().unwrap()), ints(host.seq_next.clone().unwrap()));
        }

        // The whole loss.
        let (states, pooled, cond) = m.encode_blocks(tokens.clone(), b, nb, None);
        let (host_gen, host_dec) = memories_host(&m, &tokens, &states, pooled, cond, &plan);
        let (code_logits, token, _) = m.forward_tail(
            tokens.clone(),
            &plan,
            Some(host_gen),
            host_dec,
            &TrainHooks::default(),
            false,
        );
        let DecoderOut::Targets(logp) = token else { unreachable!() };
        let loss = m.losses(&code_logits, logp, tokens.clone(), codes.clone(), &plan);
        let host: f32 = (loss.code + loss.token).into_scalar();
        let out = m.forward_train_targets(tokens.clone(), codes.clone(), &plan);
        let new = m.loss_targets(&out, tokens.clone(), codes.clone(), &plan);
        let new: f32 = (new.code + new.token).into_scalar();
        assert!(((new - host) / host.abs().max(1e-6)).abs() < 1e-4, "batched {new} host {host}");
    }
}
