# Attention designs

Both models (the NCM and the token baseline) come in two attention designs, picked by the config's `attention` key:

| `attention` | Design | Configs |
|---|---|---|
| `"v2"` | Gated DeltaNet alternating with sparse retrieval attention (adopted 2026-11-25) | `configs/legacy/ncm-250m-v2.toml`, `configs/legacy/tok-250m-v2.toml` |
| `"fallback"` (default) | Sliding-window attention with a full-attention layer every fourth (the stage 1 design) | `configs/legacy/ncm-250m.toml`, `configs/legacy/tok-250m.toml` |

The design itself is settled in Imperium-Research (`docs/next-concept-modelling/architecture.md`). This page records how `cursus-model` implements v2 and the choices made where the design leaves details open. The layers are written as **reference** code: plain Burn tensor ops, written for correctness, and the only path on the CPU and in CI. On CUDA, decode runs fused CubeCL kernels and replays CUDA graphs instead ([Fast decode on CUDA](#fast-decode-on-cuda-srckernels-srcfusedrs), local test plan step 3), tested against the reference.

v2 settings live in the `[v2]` table of a config (`V2Config`); fallback models ignore them. A weight file's header carries the whole config, so `cursus-server` loads either design from the weights alone.

## Layer layout

| Model | Stack | Layers |
|---|---|---|
| NCM | Local encoder, d = 512 | sliding window (512 tokens), gated DeltaNet, sliding window |
| NCM | Global backbone, d = 1024, over concepts | 16: DeltaNet, retrieval, DeltaNet, retrieval, ... (8 + 8) |
| NCM | Local decoder, d = 512 | unchanged from the fallback: 4 layers, self-attention over the concept, cross-attention to the last 512 encoder states |
| NCM | Draft head, d = 512 | 1 layer (`draft_layers`): the whole next concept in one pass, for self-speculative decoding ([Local decoder and speculative decoding](#local-decoder-and-speculative-decoding-srclegacyspeculativers)) |
| Token baseline | d = 1024, over tokens | 20: DeltaNet and retrieval alternating (10 + 10) |

Every layer is pre-norm (RMSNorm) with a residual mixer and a residual SwiGLU MLP. The backbone alternates starting with DeltaNet, so the first retrieval layer already sees order from the convolution and recurrence. In v2 the encoder's sliding-window layers also get the output gate and QK-norm.

## Gated DeltaNet (`src/delta.rs`)

Follows Gated DeltaNet (Yang et al., 2024) as Qwen3-Next and Qwen3.5 use it.

- **Heads:** layer width / `dn_head_dim` (128): 8 heads in the backbone, 4 in the encoder. Keys and values are both 128 wide per head, so the state is 128 × 128 per head. Qwen3-Next groups two value heads per key head; equal heads keep the reference simple and cost about 1M parameters more per layer.
- **Input path:** one projection gives q, k, v, the output gate and the per-head logits `a` and `b`. q, k and v pass a causal depthwise convolution of width 4 (`dn_conv`) and SiLU, as in Qwen3-Next. q and k are L2-normalised per head (DeltaNet's form of QK-norm) and q is scaled by 1/sqrt(128).
- **Gates:** write strength `beta = sigmoid(b)`; log decay `g = -exp(A_log) * softplus(a + dt_bias)` (Mamba-2 parameterisation, as in Qwen3-Next). `A_log` starts at ln(1..16) and `dt_bias` at the inverse softplus of time steps 0.001..0.1, spread across heads deterministically.
- **Output:** per-head RMSNorm of the read-out, times a **sigmoid** gate of the input, then the output projection. The architecture doc asks for a sigmoid output gate on every DeltaNet output; Qwen3-Next itself uses SiLU on this gate. Switching is one line if the learning check (step 4) prefers it.
- **Recurrent form** (`delta_rule_step`): one token, used for decode. The cache holds the state `[B, H, 128, 128]` and the last 3 convolution inputs.
- **Chunked form** (`delta_rule_chunked`): training and prefill, chunks of 64 (`dn_chunk`). Inside a chunk the corrected values solve a unit lower-triangular system `(I + A) u = ...`. Because `A` is strictly lower triangular, `(I + A)^-1 = (I - A)(I + A^2)(I + A^4)...` is exact after log2(64) = 6 squarings, so no row-by-row substitution loop is needed. Chunks are processed in order, carrying the state. A ragged tail is padded with inert positions (zero key, zero write strength, zero log decay).
- No position encoding: the convolution and the recurrence carry order.

## Sparse retrieval attention (`src/retrieval.rs`)

Follows DeepSeek-V2 multi-head latent attention for the cache and DeepSeek-V3.2 sparse attention for the indexer, with the doc's block selection.

- **Heads:** 8 query heads, each with a 128-dimensional part without position and a 64-dimensional RoPE part; values 128 wide (DeepSeek's per-head sizes at half the head count, for d = 1024). Queries are not compressed (as in DeepSeek-V2-Lite).
- **MLA cache:** per position, a 512-value latent plus one 64-value RoPE key shared by all heads: 576 values, 1,152 bytes in bf16. Keys without position and values are up-projections of the latent. With a cache (every prefill chunk and decode step) the key up-projection is **absorbed** into the queries and the value up-projection is applied after the weighted sum, so attention runs on the latent directly. The training forward expands per-head keys and values instead; the two are algebraically equal and the incremental-decode tests check it.
- **QK-norm:** RMSNorm on each query head, on the latent (MLA's own `kv_norm`) and on the RoPE key. Per-head key norms after the up-projection would break absorption, so the latent norm stands in for them.
- **Partial RoPE:** only the 64-dimensional decoupled key and the matching query part rotate, with base 1,000,000 (`rope_base_full`). **YaRN** (`ret_yarn_factor`, `ret_yarn_original` in `[v2]`; `layers::Yarn`) extends it: frequencies that turn at least 32 times in the original context keep their rate, those turning less than once are slowed by the factor, with a linear ramp between, and both tables are scaled by the temperature `0.1 ln(factor) + 1`. Off (factor 1, exactly plain RoPE) for pretraining at 4k tokens; the 1M long-context stage sets 256 (1M / 4k) with the original context in the stack's positions (1,024 concepts for the NCM, 4,096 tokens for the baseline).
- **Indexer:** 4 heads (`idx_heads`) with 128-dimensional queries and one shared 128-dimensional key per position (RMSNorm on the key), scored as in DeepSeek-V3.2: `I(t, s) = sum_j w_j(t) relu(q_j(t) . k(s))`, with learned per-head weights `w`. No RoPE in the indexer: block retrieval is meant to be content based. A block's score is the **maximum** of its positions' scores.
- **Selection:** a query at position `p` always sees its last 1,024 positions (`ret_local`). Blocks of 64 positions (`ret_block`) that start before that window are candidates; the query attends to the top 32 (`ret_topk`) by block score, restricted to positions older than the window (positions inside the window are already visible). When a query has 32 candidates or fewer it sees its whole causal context. Selection is per query and shared by all heads (MLA keys are shared).
- **Dense mode:** `ret_dense = true` makes every query attend to its whole causal context: the training warm-up, and the reference the sparse path is tested against.
- **Output gate:** elementwise sigmoid gate on the attention output (heads × 128), from the layer input, as in Qwen3-Next's gated attention. The same gate is on the encoder's sliding-window layers.
- **Indexer keys** are cached as 8-bit codes (`idx_8bit = true`, the default; DeepSeek-V3.2 keeps them in FP8): per position, 128 symmetric int8 codes (`round(k / s)`, `s = max |k| / 127`) and the scale `s` at the run dtype, 130 bytes in bf16. Scores take the dot products with the codes and apply the scale after the ReLU (`relu(s q.c) = s relu(q.c)`), so the codes are never rounded back to bf16. Without a cache (training) the keys go through the same rounding, straight-through for gradients, so a forward pass selects as cached decoding does. `idx_8bit = false` keeps them at the run dtype (the parity option); `cache_bytes` follows the config and `cache_bytes_with` takes any key width.

Execution paths:

| Call | Path |
|---|---|
| One-token decode | Indexer scan over all cached positions, block max, top-k, gather the selected blocks and the local window from the cache, absorbed attention over about 3,072 positions (on CUDA: the fused kernels, which select on the device and index the selected blocks in place instead of gathering them) |
| Prefill chunk (on CUDA) | Indexer dot products of the chunk's queries against the candidate prefix as one matmul (in query groups of at most 64M scores), then per query on the device: block maxima, top-k and block-sparse absorbed attention over its picked blocks and its window only (`ret_select_kernel`, `ret_prefill_attend_kernel`). The same selection and result as the reference |
| Prefill chunk (reference) or training forward | Indexer scores for every query, selection as a `[T, S]` mask, masked attention over all `S` positions. Exact, but as costly as dense attention |

## Parameters

| Part | NCM v2 | Token baseline v2 |
|---|---|---|
| Embeddings (tied) | 16.4M | 32.8M |
| Local encoder | 10.5M | |
| Backbone / layers | 200.1M | 216.9M |
| Local decoder | 15.7M | |
| Draft head | 3.7M (3,674,112) | |
| Projections | 2.6M | |
| **Total** | **249.0M** (248,973,320) | **249.7M** (249,662,624) |

Per layer at d = 1024: a DeltaNet mixer is 5.27M, a retrieval mixer 5.97M (of which the indexer 0.66M). MLP widths fill the budget: `bb_ff_dim = 2240` for the NCM backbone (6.88M per MLP), `ff_dim = 1700` for the token baseline (5.22M). The encoder is 10.5M against the doc's ~9M because the DeltaNet layer comes with its own MLP and the sliding layers gained gates.

## Cache at 1M tokens (bf16, batch 1)

| Model | Retrieval (MLA) | Indexer keys, 8-bit (+ bf16 scale) | DeltaNet states | Encoder and decoder | Design total | With `idx_8bit = false` (bf16 keys) |
|---|---|---|---|---|---|---|
| NCM v2 | 8 × 262,144 × 1,152 B = 2.25 GiB | 0.254 GiB | 2.3 MiB | 3.0 MiB | **2.509 GiB** | 2.755 GiB |
| Token v2 | 10 × 1,048,576 × 1,152 B = 11.25 GiB | 1.27 GiB | 2.7 MiB | | **12.52 GiB** | 13.753 GiB |

DeltaNet states are kept at the run dtype in the reference; Qwen keeps them in f32, which would double that column (still under 10 MiB).

## Tests

`tests/attention.rs` (CPU, tiny configs): the chunked DeltaNet equals the recurrent one (ragged tails, chunk 1, chunk longer than the run); incremental decode equals a full forward pass for both v2 models, sparse and dense, across chunk, block and local-window boundaries; sparse retrieval with every block selected equals dense attention, and top-2 differs from it; NCM causality and conditioning; full-config parameter counts; cache bytes at 1M within 5% of the architecture doc; cache bytes equal the allocation (8-bit and run-dtype keys); 8-bit keys round-trip within half a step; YaRN with factor 1 gives exactly the plain RoPE tables, and a factor keeps the fast frequencies and stretches the slow ones. `tests/weights.rs` round-trips v2 weights. `cursus-server` has a v2 engine test.

## Fast decode on CUDA (`src/kernels`, `src/fused.rs`)

Batch-1 decode with the reference code is bound by the host issuing small tensor ops (about 10 µs each), not by the GPU: the reference v2 NCM issued 825 kernel launches per decoded token at 2k context. Three layers of work make v2 decode fast on CUDA, each behind the same model API and each with a switch; the CPU and CI run only the reference.

### Fused kernels

| Kernel | Replaces | Launches per layer and step |
|---|---|---|
| `delta_step_kernel` | Gated DeltaNet with a cache over up to `dn_chunk` tokens: short convolution, SiLU, L2 norms, gates, delta-rule update and read-out, per-head RMSNorm, output gate. One cube per (batch, head) with four units per state column (512 for 128-wide heads): each unit keeps a quarter of its column's rows in registers for the whole call and the quarters meet by plane shuffles, so the state is read and written once per call rather than twice per token; the first unit of a column owns its convolution channels and outputs. The tokens of a run go one by one inside the kernel, so the NCM encoder's 4-token call per concept is one launch too. Updates the cache's (packed) state and convolution history in place. About 21 to 8 us per backbone layer step at 2k | 1 (+ the 2 projections) |
| `ret_prep_kernel` | Retrieval QK-norms, partial RoPE, the absorbed query `q_nope W_uk^T` (softmax scale folded in; 16 cubes per head, one plane per latent column reading `W_uk` rows coalesced) and the new cache entry (latent, RoPE key, indexer key as is or as 8-bit codes and scale; one cube each) written in place | 1 |
| `ret_index_kernel`, `ret_topk_kernel` | Indexer scores of every candidate block (block maximum; one plane per position, lanes splitting the key), then the top `ret_topk` blocks by rank counting (one unit per candidate, scores staged in shared memory, 64 candidates per cube), on the device: no host round trip. Both do nothing on dense steps | 2 |
| `ret_attend_kernel`, `ret_combine_kernel` | Absorbed attention over the selected blocks and the local window (or the whole context) split over cubes of 32-position tiles: short steps put 4 query heads in a cube, steps of 64 tiles or more (long contexts) all 8 heads with two tiles per cube and a running softmax across them, which halves the partials (`RetrievalDims::grids`). Each plane scores 4 positions with its lanes splitting the 576-wide row, partial dot products in registers. Then one 512-unit cube per (head, 16 value columns) merges the chunks (every plane finds the max and normaliser itself, so no cube-wide reduction) and applies those columns of `W_uv` and the gate. Per layer step: combine about 4 us at 2k and 5 us at 16k, attention about 4.5 and 13 us; the five retrieval kernels about 18 us at 2k (175 us before this design) and 33 us at 16k (198 us) | 2 |
| `gemv_vec_kernel` (+ `gemv_sum_kernel`), `gemv_cols_kernel`, `gemv_rows_kernel` | Dense linear layers on at most four rows (`fused::linear`, called by every dense `quant::QLinear`: MLPs, attention, DeltaNet and retrieval projections, NCM pool and condition projection; `fused::linear_transposed`: the tied-embedding logits). Bandwidth-bound matrix-vector products. Row-major weights take `gemv_vec_kernel`: each unit loads 16 bytes of consecutive columns (8 or 4 when the width needs it), eight units stride `K` per column vector and sum in shared memory, and `K` is split over about four cubes per SM (`GEMV_WAVES`, measured best of 1, 2, 4, 12 and 32) with an f32 partial sum, added by `gemv_sum_kernel` (folding that sum into the last cube of each column tile was measured slower); 600 to 860 GB/s at the 250M shapes on an RTX 5080, against 240 to 340 GB/s for the scalar `gemv_cols_kernel` it replaces (kept for widths no vector divides). Transposed weights (the logits) take `gemv_rows_kernel`, one warp per output, at about 850 GB/s | 1 or 2 |
| `qgemv_vec_kernel`, `qgemv_kernel`, `dequant_kernel` | Quantised (q8, q4) linear layers (`kernels::qmatmul`, called by quantised `quant::QLinear`s): a dequantise-and-multiply GEMV for up to eight rows, else the weight decoded for Burn's matmul; see `docs/quantisation.md` | 1 |
| `rms_norm_kernel` | RMSNorm in one launch (`fused::rms_norm`; `fused::add_rms_norm` adds the pending residual first): every block norm of the stacks and the local decoder, the final norms and QK-norm. Burn's `RmsNorm` is about six launches. The arithmetic mirrors it at the run dtype (`rms` rounded to the run dtype, then `F(F(s / rms) * gamma)`); only the order of the f32 sum differs. Each block hands its MLP output to the next block's first norm, which adds it to the residual stream in the same launch | 1 |
| `delta_scan_kernel` (prefill) | The chunk-to-chunk recurrence of the chunked DeltaNet (`fresh = values - w S`, `out = qg S + qk fresh`, `S = carry S + k_out^T fresh`), formerly about seven host-issued ops per chunk. One cube per (batch, head, 8 state columns), state in shared memory in f32. On this path the chunk algebra around it (decays, the triangular inverse by squaring) runs in f32 too: in bf16 the inverse lost most of its accuracy (prefill outputs 20-45% off the recurrence at large gates, now about 1-2%) | 1 per layer and chunk call |
| `ret_select_kernel`, `ret_prefill_attend_kernel` (prefill) | Sparse retrieval prefill: per query, block maxima of the indexer scores (one plane per block), top-k by repeated cube argmax, then online-softmax attention over the picked blocks and the window in tiles of 32 positions, each plane taking 4 positions with the per-head partial dot products in registers. Writes the normalised latent sums; `W_uv` and the gate stay matmuls | 2 (+1 per query group) |
| `argmax_kernel` | The greedy pick (`fused::argmax_last`): Burn's reduction took about 0.4 ms per token over the 32k vocabulary | 1 |
| `attend_decode_kernel` (`kernels/attend.rs`) | Attention of a decode step with at most 16 query rows per key/value head over at most 2,048 cached positions, with or without a mask (`layers::attend` on CUDA): the NCM decoder's cross-attention over its 512-position ring and its per-concept self-attention, eager and graphed. One cube per query row: scores one unit per key, softmax through plane reductions, the weighted sum one unit per column and key group. Replaces Burn's matmul, two softmax reductions and the second matmul, about 17 us per call before | 1 |
| `sample_kernel` | Temperature, top-k and top-p sampling on the device (`sample::sample`, cursus-server's `graphed-sampled` path, inside the same decode graphs): the host sampler's kept set found by bisection over order-preserving logit keys (over the candidates of the narrowest of 16 bands holding `top_k` logits, gathered in shared memory, when there is a top-k cut), then a Gumbel-max draw from a counter-based hash of the request's seed; settings and draw counter in device buffers, so one capture serves every request | 1 |
| `assign_kernel`, `assign_at_kernel` | In-place writes into a buffer whoever else holds it (KV-cache rows, graph inputs), at an offset given as a launch argument or held in a device buffer (`kernels::assign_into_at`: graphed attention-cache writes); see below | 1 |

The retrieval kernels take the position from a device buffer (`LatentCache`'s `position`) and size their grids for the largest step of the cache: the candidate count, whether a step is sparse and which slots are visible are decided on the device, so every position issues the same launches.

### CUDA graphs

Burn 0.22 exposes CUDA graph capture (`Backend::graph_prepare`, `graph_start_capture`, `graph_stop_capture`, `graph_replay`, on cubecl's CUDA runtime). A graph replays the recorded launches against the exact buffers and scalar arguments of the capture, so a step is graphable only when its launches do not change from step to step:

- `ncm::GraphedStep`: a whole NCM concept step in one graph: `append_tokens` of the concept just written (encoder over its k tokens, the decoder layers' cross-attention keys, concept pooling, the backbone step, the condition) and then the greedy decoder pass of the next concept (k tokens through four layers, logits, argmax). No host work or sync inside a step; the written tokens are copied into a fixed buffer before each replay, so feeding the returned tokens back costs one device copy. Captured once the cross-attention ring is full; until then, or if the capture fails, `append_tokens` and `GraphedDecoder` run instead. Both designs. `cursus-bench` decodes the first concept from the prompt eagerly and every later one through it.
- `ncm::GraphedAppend`: the same graph without the decoder pass (written concept to condition), which self-speculative decoding uses between its draft and verify passes.
- `tok::GraphedTok`: the token baseline's greedy step (embedding, stack step, logits, argmax) in one graph, both designs, so `cursus-bench` compares like with like.
- `ncm::GraphedDecoder`: the NCM's local decoder alone, the eager fallback of `GraphedStep`. The per-concept self cache restarts at slot 0; the condition and the RoPE tables of the concept's positions are copied into fixed buffers before each replay.
- `speculative::Speculator`: the draft pass and the verify pass of self-speculative decoding, one graph each, captured once the ring is full ([below](#local-decoder-and-speculative-decoding-srclegacyspeculativers)). Both designs.
- `layers::GraphedStack`: one-token steps of a stack (`NcmLm::append_tokens`' backbone step when the whole step is not graphed), both designs.

The stack steps inside these graphs are `layers::StackStep`s: the RoPE tables of the step's positions in fixed buffers, DeltaNet and retrieval layers as above, and attention layers through **cursors** (`graph.rs`). A cursor holds `[slot, position]` on the device for a group of attention caches that move together; the step writes its keys and values at `slot` (`assign_at_kernel`) and derives its mask from `position` with a few device ops instead of the eager path's host-built mask. One-token steps (backbones, the token baseline) attend over the whole cache buffer and hide the slots past the position (a ring that wrapped hides none); the NCM encoder's four-token runs over its full sliding-window rings attend over the ring before the write and their own keys, exactly as the eager `KvCache::append`, with the window mask `(position - 1 - slot) mod window >= window - 1 - i` for query i. Warm-up steps are undone before the capture (DeltaNet states restored, attention rings copied back, positions rewound).

Every per-step input is staged (`graph::Staging`): before a replay the host writes the RoPE tables, cursor positions and retrieval positions into one float and one int vector and uploads each in one copy, and the graph begins by copying the staged values into the buffers the layers read. A replay costs the host two uploads, one token copy and the launch (about 50 us for the token baseline), whatever the depth of the model; after it the caches' host positions advance.

What Burn's graph API requires, and how it is met here:

- **Fixed buffers.** A graph holds every buffer it touched, so Burn sees them as shared (`can_mut` false) and its `slice_assign` would copy a cache or input to a new buffer, leaving the graph reading the stale one. Cache rows, graph inputs and DeltaNet states are therefore written with `assign_kernel` and the in-place DeltaNet kernel, which write the buffer itself. The caller answers for other holders.
- **Fixed scalars and shapes.** Anything that varies per step must live in device memory: positions (device buffers), RoPE tables (copied in), selection and slot counts (computed on the device), grid sizes (the largest step).
- **No host-to-device copies inside a capture.** Uploads (the staged positions and RoPE tables) are issued before each replay; `fused::capturing` tells the layers to leave out their own while recording. Masks a captured pass needs are built before the capture (the verify pass's causal mask) or on the device from a cursor.
- **One thread.** cubecl gives every thread its own stream, and a capture that reads a buffer last written on another thread's stream is invalidated (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`). The cached RoPE rotation matrix is therefore cached per thread. Capture and replay on the thread that built the model and its caches.
- **Not graphable as written:** prefill (multi-concept runs, retrieval over more than one token), the NCM encoder before its ring fills, and caches that cannot take device cursors (multi-token runs over growing caches). They run the fused kernels eagerly.

`fused::set_fused_kernels(false)` (`cursus-bench --reference-kernels`) turns the kernels and graphs off on CUDA; `fused::set_cuda_graphs(false)` (`cursus-bench --no-cuda-graphs`) keeps the kernels but runs them eagerly. Burn's fusion backend (`burn/fusion`) was measured and not adopted: it slowed the fallback NCM from 171 to 127 tok/s at 2k, and left the reference v2 at 84.

### Numerics and tests

- f32 inside every kernel. The DeltaNet state and the caches stay at the run dtype, as in the reference.
- `tests/kernels_f32.rs` and `tests/kernels_bf16.rs` (`cargo test --release -p cursus-model --features cuda --test kernels_f32 --test kernels_bf16`, a GPU and the CUDA toolkit needed) run each layer three ways from equal caches: fused on CUDA, reference on CUDA, and reference on the CPU in f32 with the same weights and inputs. The fused output must be within the tolerance of the f32 CPU result at every step, as a share of its largest magnitude: **5e-3 in f32 and 4e-2 in bf16** (the CUDA reference itself is off by up to about 2e-3 and 2.5e-2 away from selection near ties). Cases: DeltaNet at head widths 128, 32 and 16 with 1-, 3- and 4-token runs after a chunked prefill; retrieval with the models' head shapes and small blocks (dense steps, then sparse ones, crossing block and window boundaries), the tiny configs' shapes, dense mode, and the 250M selection (blocks of 64, top 32, window 1,024) past 3,150 positions. Batch 2 throughout. At a near tie for the last selected block, the CUDA paths (keys from the same GPU projection) may pick another block than the CPU; such a step passes when the fused output matches the CUDA reference instead, and at most one step in ten may. The 250M selection case runs in f32 only: with bf16 keys most of its steps are near ties. The sparse retrieval cases run again with 8-bit indexer keys (f32 only: the fused key normalisation is f32 and the reference's bf16, so a few codes differ by one and move near ties).

Prefill parity: the chunked delta rule with the fused scan against the same chunked form on the reference path and the token-by-token recurrence on the CPU (lengths 200, 128 and 37, chunks 64 and 4, head widths 128, 32 and 16; outputs and final state), and a DeltaNet layer prefilled in 150-, 70- and 300-token calls between short steps: the fused error may be at most the tolerance or 1.5 times the CUDA reference's own (the chunk algebra rounds on the device either way; in bf16 the fused path is 10-20 times closer to the recurrence than the reference). Retrieval prefill: every sparse case (and its 8-bit variant) fed in uneven chunks of 37, 300 and 512 positions; each output row must match the f32 CPU result or the CUDA reference within the tolerance, and at most 2% of rows may match neither (none did).
- The GEMV kernels against an f32 CPU matmul (one to four rows, split and unsplit K, row-major weights at 16-, 8- and 4-byte vectors and transposed ones: about 1e-6 of scale in f32, 3e-3 in bf16); the norm kernel, plain and after a residual add, against Burn's `RmsNorm` on the CPU in f32 (the models' widths, QK-norm's per-head rows, a strided input), within the layer tolerances; a `GraphedStep` kept across `NcmCache::reset` keeps serving (the reset writes into the buffers it recorded) and decodes the same tokens; the argmax kernel against Burn's `argmax` (ties to the first index); graphed decode against the same kernels run eagerly, token for token, for 12 concepts of both tiny NCM designs (the v2 one turning sparse within the run): the decoder graph with the backbone graph, the whole concept step (dense and quantised, 8-bit indexer keys as configured by default, and a v2 variant with YaRN on the retrieval key; the fallback backbone's sliding rings wrap and its full layers grow inside the graph), the append graph's conditions (equal to the eager ones), and the token baseline's graphed step for 40 tokens of both tiny designs and the YaRN variant (dense and quantised). Graphed steps stage the retrieval key's YaRN tables like any other RoPE table.

### Effect

RTX 5080, bf16, batch 1, short `cursus-bench` runs (128 new tokens) on a busy CPU; decode tok/s of the NCM v2:

| Step | 2k | 16k | Host share (2k) |
|---|---|---|---|
| Reference | 89.0 (825 launches per token) | 12.3 | 100% |
| Fused DeltaNet and retrieval kernels | 213.6 (507 launches per token) | 155.2 | 100% |
| + decoder graph, argmax kernel | 305.4 | 206.8 | 97% |
| + v2 backbone graph | 331.1 (194.3 with `--no-cuda-graphs`) | | 90% |
| + GEMV kernels | **453.3** | **375.9** | 93% |

The fallback NCM, which shares the decoder, the GEMV kernels and the argmax, made 251.4 tok/s at 2k in the last run.

**Whole-step graphs.** Short dev runs (2k context, 256 new tokens, 3 repeats, bf16, random weights; indicative, not the gate): NCM v2 605 tok/s (479 in the last gate with the decoder and backbone graphs only; 198 with `--no-cuda-graphs`), fallback NCM 711 (408); token baseline v2 240 (77.7 ungraphed in the last gate; 147 with `--no-cuda-graphs` now that its logits take the GEMV kernel like the NCM's), fallback 259 (111.8). The capture (two warm-up steps and the recording) fell inside the timed decode of these runs. Decode is now bound by the GPU, not the host: Nsight Systems puts most of a step in the GEMV kernels (about a third) and the retrieval kernels (`ret_attend` about 85 us and `ret_combine` about 47 us per layer step at 2k).

**Vectorised GEMV and fused norms.** `cursus-bench` now captures the decode graphs before the clock starts (`prepare`) and times the steps after it, so the figures below exclude the capture. Same dev runs (2k, 256 new tokens, 3 repeats, two rounds, bf16), before (the kernels above) and after:

| Model | Before | After |
|---|---|---|
| NCM v2 | 652 | 962 |
| NCM v2, q4-g64 | 920 | 1123 |
| Token baseline v2 | 227 | 312 |
| NCM fallback | | 1303 |
| Token baseline fallback | | 380 |

NCM/token at 2k: 3.08x in v2, 3.43x in the fallback design. GPU time of a whole run (prefill included), after: NCM v2 retrieval kernels 29%, GEMV 27%, prefill matmuls 14%, norms 5.5%, DeltaNet 4.6%; token v2 retrieval 55%, GEMV 22%, DeltaNet 6%, norms 3%. The retrieval attention (`ret_attend`, `ret_combine`, together about 135 us per layer step at 2k) is now the largest share.

**Retrieval, DeltaNet and decoder-attention kernels** (the rows above). Same session, idle GPU, bf16 and q4-g64 with the head quantised, 512 new tokens (128k: 256), 3 repeats (128k: 2), decode tok/s of the NCM v2 before and after the DeltaNet step, decode attention, combine and `GEMV_WAVES` changes (the retrieval attention rewrite before them already in both):

| Run | 2k | 16k | 128k |
|---|---|---|---|
| bf16 before | 1351 | 1285 | 1248 |
| bf16 after | 1415 (+4.7%) | 1388 (+8.0%) | 1351 (+8.3%) |
| q4 before | 1724 | 1623 | 1563 |
| q4 after | 1882 (+9.1%) | 1791 (+10.4%) | 1718 (+9.9%) |

Runs of the same build differ by up to about 5% between sessions. What remains per concept step at 2k (bf16, last profile): the dense GEMVs near their memory bandwidth, about 86 RMSNorm launches of 2.5 to 3 us (folding them into the GEMV input would save most), about 180 split-K sums of 1 us and about 300 small elementwise, slice and copy ops.

## Local decoder and speculative decoding (`src/legacy/speculative.rs`)

The local decoder writes a concept token by token: k = 4 passes of its four layers, each waiting for the token before. Self-speculative decoding replaces them with two parallel passes per concept:

1. **Draft pass.** The draft head (`DraftHead`, `draft_layers` blocks at the decoder width) proposes all k tokens at once. Its input at slot j is the concept's condition plus a learned position query for slot j (`slots`, `[k, d]`). Each block has self-attention between the k slots (bidirectional: no slot holds a token), cross-attention over the encoder states and a SwiGLU MLP; then its own RMSNorm and the tied embedding. Block i has its own queries and output projection (`layers::CrossQuery`) but reads the keys and values of decoder layer i's cross-attention cache, so it needs no cache or key-value projection of its own (`draft_layers <= dec_layers`). 3.67M parameters for one block at d = 512; `draft_layers = 0` builds no head (configs written before it).
2. **Verify pass.** The decoder runs once over the drafted concept, teacher-forced and causal within the concept (`NcmLm::verify_concept`), exactly as the training forward does: row j is the decoder's distribution for token j given the drafted tokens before it. The decoder's caches are only read.
3. **Accept.** The longest prefix where the draft equals the decoder's argmax is kept; the first mismatch is replaced by the decoder's argmax. If positions remain, the repaired guess goes through another verify pass. Every pass settles at least one token, so a concept takes 1 to k verify passes (one plus one per rejected slot before the last).

Greedy output equals plain greedy decoding: a token is kept only where its whole prefix is settled and it is the decoder's argmax. The parallel pass rounds differently from the step-by-step one, so at an exact near tie of the two best logits the two may differ; the GPU tests find no difference in f32 and count differences in bf16. For sampling, `Speculator::decode_sampled` applies standard speculative acceptance: a drafted token x is kept with probability min(1, p(x)/q(x)), a rejected one is redrawn from the normalised max(0, p - q), with p and q the decoder's and the draft head's distributions after the caller's transform (temperature, top-p, ...). Because the draft head's slots do not depend on earlier tokens, the drafted tokens after a correction remain valid proposals. `cursus-server` does not use speculation yet.

**Training hook.** `NcmLm::forward_with_draft` returns the decoder's logits and the draft head's logits over the same positions, sharing the encoder and backbone; `speculative::draft_loss` is the cross-entropy of the draft logits, overall and per slot. The training crate adds it (weighted) to the decoder loss. Its gradient reaches the decoder layers' cross-attention key-value projections, which the head shares.

**Execution.** One device-to-host transfer per verify pass (the first also brings the draft). On CUDA with the fused kernels and graphs on, the draft and verify passes are captured once the cross-attention ring is full and replayed per concept: the condition and RoPE tables are copied in before the draft replay and the guess before each verify replay. Without CUDA, or before the ring fills, the same passes run eagerly. Under real verification the last verify pass's output buffer is the concept, so no upload follows. Appending each written concept replays `ncm::GraphedAppend` (encoder, cross-attention keys, pooling and backbone step in one graph).

**Tests.** `tests/speculative.rs` (CPU, tiny models of both designs): speculative greedy equals plain greedy over 10 concepts for 6 seeds, and with forced drafts that are right everywhere, right up to slot 2 or 1, or wrong everywhere (also checking the verify-pass count); assumed acceptance gives the rate and pass count it should; speculative sampling with one-hot distributions equals greedy, and accept-or-resample draws reproduce the target distribution (200,000 draws); the verify and draft passes equal the training forward's logits; `draft_loss` against a hand computation; the head is optional. On the GPU (`kernels_f32.rs`, `kernels_bf16.rs`): the graphed draft and verify passes give the same tokens and pass counts as the same kernels run eagerly, under real verification and an assumed rate of 0.5, and in f32 the same tokens as plain greedy decoding through the decoder graph.

**Benchmark.** `cursus-bench --speculate on` adds, per context, a speculative run with real verification and one per `--assume-accept` rate. An assumed rate keeps that share of drafted tokens whatever the decoder says (decision n keeps when frac(n (sqrt 5 - 1)/2) is below the rate), so it times the passes and transfers a trained model with that acceptance would run; its tokens are not the model's output and the report labels it SYNTHETIC. Random weights accept few drafts (2 to 18% at 250M), so the real run measures little more than the worst case. RTX 5080, bf16, v2 NCM, 256 new tokens (2k: median of 3; 16k: one run):

| Run | 2k tok/s | 16k tok/s |
|---|---|---|
| Plain (decoder graph) | 499.8 | 474.8 |
| Speculative, real verification (random weights: 3.5% and 18% kept, 3.9 and 3.5 passes per concept) | 462.4 (0.93x) | 463.4 (0.98x) |
| Speculative, assumed acceptance 1.0 (1 pass per concept) | 585.9 (1.17x) | 585.1 (1.23x) |
| Speculative, assumed acceptance 0.75 (1.7 passes) | 540.3 (1.08x) | 553.0 (1.16x) |
| Speculative, assumed acceptance 0.5 (2.5 passes) | 511.4 (1.02x) | 502.8 (1.06x) |

The fallback NCM at 2k: 430.0 plain, 486.8 (1.13x) at acceptance 1.0, 458.0 at 0.75, 407.9 at 0.5. The gain is bounded because greedy decode is host-bound outside the decoder (95% host share): the plain decoder already replays as one graph whose GPU time overlaps the host issuing the next concept's encoder and backbone work, which speculation does not touch, while each verify pass adds a host sync. Runtimes that sample on the host save more: plain decoding syncs once per token there, speculation once per verify pass.

## Known slow paths

- **Prefill** (CUDA, bf16, batch 1, random weights, RTX 5080, warm): the v2 NCM prefills 16k tokens in 0.31 s and 128k in about 3.0 s (before the prefill kernels: 1.05 s and 10.2-10.9 s; a cold first call also compiles the kernels, which took about 26 s more). `NcmLm::prefill` feeds the backbone 8,192-token chunks (`cursus-bench --prefill-chunk`, the v2 default) and the encoder 1,024-token pieces (`ncm::ENCODER_CHUNK`), whose sliding layers attend over window plus piece. At 128k the GPU is busy about 2.6 s, half of it in `ret_prefill_attend_kernel` (CUDA cores; the window part could move to tensor-core matmuls) and 0.2 s in the DeltaNet scan. The reference prefill (CPU, kernels off) still builds `[T, S]` masks and attends densely.
- **Training forward:** the selection is still a `[T, S]` mask with dense masked attention.
- **Reference decode** (CPU, and CUDA with the kernels off): about a dozen small ops per DeltaNet step, the indexer scan as a matmul plus pad, block max, top-k and a gather, and the absorbed projections rebuilt from the weights on every call.

## Not yet implemented

- The indexer's training objective (DeepSeek-V3.2 matches the indexer to the dense attention distribution with a KL loss). Top-k selection passes no gradient to the indexer, so the dense warm-up must add that loss in the training crate.
