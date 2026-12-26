# Delayed feedback and a single correction

The two opt-in CPU reference arms in `ncm_model::looped::feedback` borrow one full-depth
untied `LoopLm`. Each token executes the lead block once to produce the stem residual `x`.
The suffix `S` is the configured sequence of middle blocks followed by the tail. Its output
is the residual before final RMS normalization and the tied vocabulary head. Both arms use a
bias-free compression `P` of shape `[d, b]` and expansion `U` of shape `[b, d]`, where `d` is
the backbone width and `0 < b < d`. Each injection is `clip(z U, -1, 1)` elementwise.

## Delay across positions

At the beginning of absolute position `t`, the reference checks that any summary comes from
exactly `t - 1` in the committed request. An empty request has zero carry. It skips the
expansion at that position. The stem reads its ordinary causal prefix. The suffix uses the
stem plus the expanded carry and computes `y = S(x + clip(z[t - 1] U, -1, 1))`. Once the
layers have finished, the reference stages `z[t] = y P` and the final K/V rows. A successful
commit publishes the rows and summary together, then yields the single next-token logit
vector. With `L` logical blocks, the arm executes exactly `L` block applications per token.

## One correction within a position

The first suffix computes `h = S(x)`. The reference compresses that residual, expands and
clips it, then evaluates `y = S(x + clip((h P) U, -1, 1))` exactly once. Both suffix evaluations
start with the same immutable prefix of earlier final rows. The provisional pass has no
vocabulary readout. Its residual is the only provisional tensor that enters the correction
map. For each application, the current row comes from its own projection. The final pass stages
and commits the lead and final suffix rows and performs the sole vocabulary readout. For
`L` logical blocks and one stem block, this is `2L - 1` block applications and one vocabulary
readout. The provisional rows and residual handles are released before the final suffix in the
forward reference. Autodiff can retain graph intermediates for backward.

## Attention and transactions

At every block, attention reads the ordered same-depth rows of retained earlier tokens and
the newly projected current row. The ordinary streaming mask enforces causality and the
configured window. It can mask the oldest retained row on a rollover while that row still
occupies a score slot. Neither arm chooses a route using future tokens. Correction uses
fixed layers, one fixed tap and one injection point. The cache candidate carries its pass
provenance separate from the ordinary request, position and depth tag. A provisional
candidate and its final replacement share a tag, but only a final candidate can supply a
committed suffix row.

For position `t`, all historical sources are committed final rows from positions below `t`.
Delay adds exactly one incoming dependency from position `t - 1`. Correction adds one edge
from the end of the provisional suffix to the beginning of the final suffix at position `t`.
There is no edge back into the provisional pass. These orders give prefix isolation by
induction on position and bound execution without a stopping criterion. Every token has the
same admitted maximum depth. The results describe dependency legality and work. They do
not measure whether feedback improves factual correctness.

Create state with `Feedback::new_state`. `step` commits a single token. `prefill` processes
a chunk sequentially and replaces the caller's branch only on success. `stage` borrows the
branch and returns an opaque token. Passing it to `commit` yields final output. Dropping the
stage cancels publication. Restore requires a complete snapshot from the same feedback
reference and request lineage. Forks copy the committed prefix and carry, with independent
revisions. A stage from before a restore, reset or competing commit cannot be committed on
the new revision. Reset changes the segment lineage even when it reuses the caller's label.
Keep one state per active slot and per speculative branch. Interleaving requests of different
lengths consumes only real tokens and leaves the other requests' state untouched.

## Finite inputs and gradients

The reference assumes finite backbone weights and finite ordinary decoder activations.
Admission validates the shape, device, dtype and finiteness of the feedback matrices.
Every compression and expansion checks the result for finiteness before it can be staged.
Expansion checks the unclipped product so overflow is rejected. Each check synchronously
reads one reduced Boolean. The two matrix checks at arm creation are separate from
the per-token `validation_readbacks`. The reduction inspects a tensor clone. The original
projection remains connected to the autodiff graph. Failure leaves the previous committed
prefix and sidecar in place.

The ordered differentiable path keeps the attention rows and delayed summaries attached
across commits and prefill chunks within a segment. The delayed loss can reach earlier
tokens through the carry even at attention window one. Reset discards those dependencies
for subsequent positions by beginning a fresh segment. A restored or forked prefix retains
the graph of its selected history. The correction path accumulates parameter gradients
from the provisional and final suffixes into the same backbone blocks. The CPU oracle
explicitly unrolls the two middle blocks for three tokens and selects legal historical rows
directly. It uses independently initialized copies of the two correction passes to check
the sum of their gradients against the gradient of the reused parameters. The scalar check
uses gain one quarter and weight two. The two-position delayed output is one with derivative
one. The corrected output is three with derivative two. The CPU tests also compare real
feedback projection gradients, final logits and cache rows. The tests perform no optimizer step.

Detaching a summary or provisional residual during training would change the gradient
objective. This reference performs neither approximation. Use ordinary CPU tensors for
inference. The backbone and projection operands stay fixed while streaming. The state
contains only the request's K/V rows and the delayed arm's most recent compact summary.

## Paired CPU drivers

[pair-v1.json](pair-v1.json) fixes the two-middle-block backbone, width eight, bottleneck six,
window three, input and target IDs, prompt chunks and work tolerances. The first three input
positions are prefill, in chunks of two and one. The remaining two use fixed-ID decode.
The drivers expose separate `matched_weight_driver` and `matched_work_driver` tests in
the `feedback` integration target. Each uses the same input IDs, target IDs, prompt chunks,
fixed decode IDs, and vocabulary and attention dimensions for both arms. The weight
control has the same total number of unique parameters, with wider SwiGLU layers.
Both work controls have independently selected middle depth and SwiGLU width. Each uses
ordinary untied attention. The work tolerances come from the discrete comparison widths and
depths in this fixture and are frozen independently of the synthetic target scores.

| Initialized arm | Unique parameters | Executed block tokens | Forward matrix MACs | Estimated backward matrix MACs | Retained K/V bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Delayed | 2,224 | 20 | 12,568 | 24,080 | 384 |
| Single correction | 2,224 | 35 | 21,208 | 40,736 | 384 |
| Weight-matched ordinary | 2,224 | 20 | 12,616 | 24,272 | 384 |
| Work-matched ordinary for delay | 2,144 | 25 | 12,600 | 24,000 | 480 |
| Work-matched ordinary for correction | 3,784 | 35 | 21,568 | 41,456 | 672 |

For delay the paired absolute work bounds are 32 forward and 80 backward MACs. For
correction the bounds are 360 forward and 720 backward MACs. The counts match one
multiply-accumulate as one unit. The forward ledger uses executed block and projection
counts and includes score slots occupied by the mask. The backward estimate counts both
input derivatives for tracked matrix products and one for the fixed rotation. It excludes
the final delayed compression because no subsequent loss consumes it in this fixture.
Matrix work excludes the scalar finite checks, elementwise operations, optimizer work and
parameter gradient accumulation. Each driver prints per-token prompt and decode work,
ordered training forward work and estimated backward work, initialized target NLL and
separate delay-edge and correction-replay counts for prompt and decode.

The five delayed tokens spend 432 feedback MACs in five compressions and four expansions.
They read 96 bytes of carry and write 120, retaining 24 bytes at the end. The five corrections
spend 480 feedback MACs in ten projections. Each correction materializes 96 bytes of
provisional K/V and 96 bytes of provisional residuals, plus a 24-byte compact projection
and a 32-byte injection. Each attachment uses f32 fixture shapes. Both arms write 640
bytes of final K/V across the five decisions. Delay supplies 1,152 bytes of historical K/V
to attention, and correction supplies 2,016 bytes. Replaying a block charges the historical
row traffic again. A delayed training or prompt stream must finish the preceding token
before consuming its carry. A correction must finish its provisional suffix before it can
begin the final suffix. The drivers leave allocator use, framework overhead, backward
activation retention, device traffic, timing, peak memory and trained quality unmeasured.
Stored depth and these synthetic scores establish no timing or quality gain.

The existing hosted NCM job runs `cargo test --workspace --locked` from `models/ncm`.
For focused hosted runs use `cargo test --locked -p ncm-model --lib looped::feedback`
for the failure and gradient fixtures and `cargo test --locked -p ncm-model --test feedback`
for stream replay and both comparison drivers. Append `-- --nocapture` to export the
driver records.
