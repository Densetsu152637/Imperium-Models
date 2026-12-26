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
fixed layers, one fixed tap and one injection point. Each suffix application records one
immutable trace and a receipt binding its identity to the pass. The validated final trace
supplies both the staged cache row and the returned block trace. Receipt checks compare
host identities and preserve the tracked tensors. The fault test substitutes only a key
or value from the provisional application, while retaining the same final pass marker,
request, position and depth. Both middle and tail substitutions are rejected.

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
directly. It tracks identical copies of the compression and expansion matrices as independent
leaves at each position. It then sums their gradients and checks for at least two contributions
to each projection sum above the comparison tolerance. The first delayed expansion has no
input, and the final delayed compression executes without a downstream loss. The oracle
checks that neither receives a gradient. The correction oracle also tracks independent
provisional and final backbone weights and compares their summed gradients against the
shared-weight implementation. Every gradient comparison uses an absolute tolerance of
two parts in one hundred thousand plus two parts in one thousand of the expected magnitude.
The scalar check
uses gain one quarter and weight two. The two-position delayed output is one with derivative
one. The corrected output is three with derivative two. The CPU tests also compare real
feedback projection gradients, final logits and cache rows. The tests perform no optimizer step.

Detaching a summary or provisional residual during training would change the gradient
objective. This reference performs neither approximation. Use ordinary CPU tensors for
inference. The backbone and projection operands stay fixed while streaming. The state
contains only the request's K/V rows and the delayed arm's most recent compact summary.

## Paired CPU drivers

[pair-v1.json](pair-v1.json) fixes the two-middle-block backbone, width eight, window
three, input and target IDs, prompt chunks and work tolerances. The first three input
positions are prefill, in chunks of two and one. The remaining two use fixed-ID decode.
The feedback and baseline runs share these input positions and scoring targets.
Baseline runs call the ordinary `LoopLm` streaming entry points directly and check
streamed losses against the uncached path. Untied controls store an independent block
at each middle depth. The shared-loop controls call a single stored middle block
repeatedly at their fixed depth.

The `matched_weight_driver` uses a six-wide bottleneck for the exact ordinary parameter
contrast and a five-wide bottleneck for the exact shared-loop parameter contrast.
The shared-loop weight control fixes two middle applications and SwiGLU width 20.
Both weight matches count active stored parameters. The `matched_work_driver` fixes the
feedback bottleneck at six. Both control types use three middle applications and SwiGLU
width eight for the delayed comparison, or five applications and SwiGLU width 13 for the
correction comparison. Within each work comparison the two controls run the same logical
depth and shapes. They differ in middle weight storage. The weight and matrix-work
budgets are fixed independently of the synthetic scores.

| Initialized arm | Bottleneck | Unique weights | Block tokens | Forward matrix MACs | Estimated backward matrix MACs | Retained K/V bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Delayed for ordinary weight and work pairs | 6 | 2,224 | 20 | 12,568 | 24,080 | 384 |
| Correction for ordinary weight and work pairs | 6 | 2,224 | 35 | 21,208 | 40,736 | 384 |
| Weight-matched ordinary | — | 2,224 | 20 | 12,616 | 24,272 | 384 |
| Delayed for shared-loop weight pair | 5 | 2,208 | 20 | 12,496 | 23,952 | 384 |
| Correction for shared-loop weight pair | 5 | 2,208 | 35 | 21,128 | 40,576 | 384 |
| Weight-matched shared loop | — | 2,208 | 20 | 15,976 | 30,992 | 384 |
| Ordinary work control for delay | — | 2,144 | 25 | 12,600 | 24,000 | 480 |
| Shared-loop work control for delay | — | 1,344 | 25 | 12,600 | 24,000 | 480 |
| Ordinary work control for correction | — | 3,784 | 35 | 21,568 | 41,456 | 672 |
| Shared-loop work control for correction | — | 1,704 | 35 | 21,568 | 41,456 | 672 |

For delay the absolute work tolerances are 32 forward and 80 backward MACs. For correction
the tolerances are 360 forward and 720 backward MACs. These bounds apply to both types of
work control. One multiply-accumulate is one unit. The forward ledger uses executed block
and projection counts and includes masked score slots. The backward estimate counts both
input derivatives for tracked matrix products and one for the fixed rotation. It excludes
the final delayed compression because no subsequent loss consumes it. The report counts
one estimated scalar addition for each additional dense middle gradient contribution to
a stored middle parameter. For the shared-loop runs these estimates are 6,192 for the
weight control, 5,600 for the delayed work control and 12,480 for the correction work
control. This accumulation count stays separate from matrix work.

Each driver prints per-token prefill and decode work, ordered training forward work,
estimated backward matrix work, initialized target NLL and per-target differences for each
pair. Delay edges and correction replays are counted by prefill and decode phase.
Matrix work excludes the scalar finite checks, elementwise operations and optimizer work.

At bottleneck six, the five delayed tokens spend 432 feedback MACs in five compressions
and four expansions. They read 96 bytes of carry and write 120, retaining 24 bytes at
the end. The five corrections spend 480 feedback MACs in ten projections. Each
correction materializes 96 bytes of provisional K/V and 96 bytes of provisional
residuals, plus a 24-byte compact projection and a 32-byte injection. At bottleneck
five, the corresponding feedback MAC counts are 360 and 400. One compact projection
has 20 bytes in either arm. Both arms write 640 bytes of final K/V across the five
decisions. Delay supplies 1,152 bytes of historical K/V to attention. Correction supplies
2,016 bytes because the repeated suffix reads historical rows again. The shared-loop
weight control reads 1,152 historical K/V bytes and retains 384. The delayed and corrected
shared-loop work controls read 1,440 and 2,016, retaining 480 and 672, respectively.

A delayed stream must finish the preceding token before consuming its carry. A correction
must finish its provisional suffix before it can begin the final suffix. The drivers
leave allocator use, framework overhead, backward activation retention, device traffic,
timing, peak memory and trained quality unmeasured. The fixture tests architecture and
budget controls using initialized synthetic examples.

The existing hosted NCM job runs `cargo test --workspace --locked` from `models/ncm`.
For focused hosted runs use `cargo test --locked -p ncm-model --lib looped::feedback`
for the failure and gradient fixtures and `cargo test --locked -p ncm-model --test feedback`
for stream replay and both comparison drivers. Append `-- --nocapture` to export the
driver records.
