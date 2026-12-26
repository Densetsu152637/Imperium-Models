# Feedback-free depth mixing on the dense reference

This opt-in comparison uses the fixed-depth N-LOOP [attention protocol](../princeps-loop/README.md).
Both arms use the same backbone, weights, depth, readout and input and target IDs. The Rust
driver is `looped::depth_mix::comparison::compare_initialized`. Its
[fixture](pair-v1.json) uses the five N-LOOP positions with four prefill tokens in two chunks,
then one decode token. The fixture backbone has three untied middle passes, width 8, two
query heads, one K/V head, head size 4, SwiGLU width 12, a vocabulary of 17 and window 3.

## Tensor sources

At position `t`, number block inputs from zero at the lead through the tail. Immediately before
block `j`, capture its raw residual input `x[j,t]`. The highest available source index is
`j`. The lead uses only its embedding. For subsequent blocks, the mean control interpolates
between `x[j-1,t]` and `x[j,t]` with equal weights. The gated arm uses
`w[j,t] = sigmoid(mean_features(x[j,t] - x[j-1,t]))`, the weight of the current input.
The gate is a differentiable scalar at each position with no learned parameters. It reads
only the two available residuals of that position. The disabled and identity arms use the
current block input alone.

Blend the raw inputs before the current block's K/V normalization and projection. The query,
residual connection and MLP keep the ordinary block computation. During training, every
position at depth `j` runs in parallel with the ordinary causal window. A key at position
`s <= t` uses inputs captured at `s` and is rotated at its own absolute position.
At decode, retain those projected rows by position and depth. The oldest retained row past
the current query's window is masked, as on the ordinary reference. Layer mixing never reads
a prior position's raw residual or a later block input.

`forward_padded` runs only the valid prefix of one right-padded lane. Only the prefix IDs
are validated. Suffix placeholders may be any value. Logits, activations, K/V, gates and
the reported work and payload counts have the valid input extent.
`prefill` checks every token and available capacity before committing a chunk. A snapshot
restores K/V after rollover only in its original arm and request lineage. A reset invalidates
earlier snapshots even if callers reuse the request label.

## Costs and measurements

The active mixer carries at most one preceding raw input between blocks. The reference
computes a second full QKV projection and query/key rotation for each block after the lead.
It uses the first projection's query and the second projection's key and value. The ledger
charges both passes, including their discarded portions. The mixer reports its added linear
and rotation MACs, scalar blend arithmetic, gate reduction and sigmoid counts separately.
The parallel training ledger estimates the extra backward matrix MACs for derivatives of
the second QKV projection and rotation. It excludes any replay recomputation, elementwise
backward work, optimizer arithmetic and the memory retained by autodiff.

The driver bounds the payload of the single carried source before running either arm. In
the fixture it is at most 160 bytes in parallel and 32 bytes per streamed token. Mixed input
and gate trace payloads have separate fields. The logical training retention estimate assumes
a hypothetical save-and-recompute policy. The forward pass would save a feature delta and
gate for each active layer and position. Replay would reuse those tensors and the ordinary
saved block inputs to recompute the mixed input and its projection.
With three middle passes this needs four 160-byte deltas and four 20-byte gate vectors.
With one middle pass it needs two deltas and two gate vectors. The saved gate vectors are also
reported as gate trace payload, so count each only once. The fixed mean can be replayed from the
ordinary inputs alone. These estimates exclude allocator overhead, physical graph storage,
ordinary saved activations and transient projection and rotation buffers. The streaming state
retains zero raw source bytes. Its K/V payload is measured from the retained row shapes and
dtype. The driver reports training, prefill and decode work separately, with persistent cache
payload and initialized target NLL in separate fields. Elapsed time,
device peak memory and trained quality are unmeasured. The initialized NLL checks scoring and
execution parity. It supplies no evidence of a quality improvement.

Hosted NCM workspace CI runs `cargo test --workspace --locked` from `models/ncm`.
The `depth_mix` integration target uses separate explicit Q/K/V projections and checks
autodiff replay, including a detached-gate control beyond the gradient parity tolerance.
It exercises source poisoning, right padding and shared-middle cached replay on a short
window. It checks both arms' initialized NLL with an independent f64 scorer and tests
rejections for malformed or mismatched pairs.

## Full WhiteMatter decision

Full intertoken depth refinement is deferred. This pilot admits only the available-input
arm described above, informed by WhiteMatter v2 section 5. Reopen the full design only
after an independently measured benefit and a credible resource fit, through a separately
approved comparison. That comparison must restrict deeper cross-position features to
earlier tokens, charge every training and prefill iteration, check convergence, and establish
serial equivalence. The loop's logical middle passes do not count as refinement iterations.
