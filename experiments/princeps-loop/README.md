# Dense causal middle-loop reference

The opt-in `ncm_model::looped` decoder applies distinct input and output blocks around a
configurable middle. `MiddleWeights::Shared` stores one middle block. Each application reads
the same weights and writes its own K/V row at that depth. `MiddleWeights::Untied` stores one
middle block per application. Both use dense grouped-query attention, RoPE, RMSNorm, SwiGLU
and a tied embedding and vocabulary head. Each input position produces one next-token logit
vector.

## Streaming and replay

`LoopLm::forward` runs a batch-one sequence through all configured passes. It returns residual
activations, projected rows, final hidden states and logits. `step` and `prefill` use request
state. Chunked prefill processes its inputs in token order. It uses the same depth schedule for
each token in the supplied chunk.

For fixed-depth experiments, call `stage(&state, token, 1)` on a shared decoder. Call
`advance(&staged, 3)` to extend a branch. Call `finish(staged, 1)` to get a branch with shallow
readout. Finishing the extended branch at depth 1 commits all three executed middle rows and
runs its tail on the first middle activation. Finishing it at depth 3 feeds the third activation
to the tail. The original prefix remains available for further branches. The caller supplies all
depth selections. An untied decoder requires full-depth execution and readout at commit.

At position `t`, a middle query at pass `j` reads each earlier token's row from the smaller of
`j` and the number of passes that earlier token executed. The row was rotated at its own absolute
position. Lead queries read earlier lead rows, and tail queries read earlier tail rows with their
original readout tags. A sliding window retains its most recent tokens. Attention masks the
oldest retained row when the current token pushes it out of view. The trace exposes the actual
ordered sources, the visibility of each score slot and the grouped score shape.

Use `LoopState::snapshot` to capture complete retained rows. Restore into a branch created from the
same request, including after the window has rolled over. Restore validates lineage, positions,
row counts, tags, shapes, devices and dtypes before replacing the branch contents. Snapshots expose
captured tensors as read-only rows. A middle-depth marker can be edited to exercise restore
validation. A fresh or reset request has a new lineage even if the caller reuses its label.
Start a fresh state after changing
model weights. `LoopLm::save_weights` and `LoopLm::restore_weights` handle a separate versioned
weight descriptor and safetensors payload. The descriptor includes the schedule and attention
configuration used to construct the fresh decoder.

## Paired synthetic comparison

[pair-v1.json](pair-v1.json) freezes five input IDs, five next-token targets, chunk sizes,
dimensions, and comparison bounds. The CPU fixture uses width 8, two query heads, one K/V head,
head size 4, SwiGLU width 12, a vocabulary of 17 and window 3. Float comparisons use
`2e-4 + 1e-3 × abs(reference)`. Gradient and optimizer comparisons use
`1e-5 + 1e-3 × abs(reference)`. All arms see the same input and target positions. The weight
control matches the unique weight count exactly. The work control matches the forward and
backward matrix work exactly for the same tensor layout.

| Initialized arm | Unique weights | Logical depth | Block-token applications | Visible pairs | Uncached score slots | Streaming score slots | Uncached forward MACs | Uncached backward MACs | Retained K/V bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared middle | 1,632 | 5 | 25 | 120 | 250 | 140 | 15,880 | 30,560 | 480 |
| Weight-matched untied | 1,632 | 3 | 15 | 72 | 150 | 84 | 9,800 | 18,880 | 288 |
| Work-matched untied | 2,624 | 5 | 25 | 120 | 250 | 140 | 15,880 | 30,560 | 480 |

Every block has 496 weights. Each arm counts 136 weights for its tied embedding and head.
In the shared arm the blocks apply 12,400 parameter scalars across the five decisions. The final
norm applies 40, embedding lookups read 40 and the vocabulary head applies 680. The streamed
score and concatenated K/V scratch payloads peak at 32 and 128 bytes per application in all arms.
The work-matched control stores 992 more f32 weights, or 3,968 weight bytes. The weight-matched
control executes ten fewer block-token applications and retains 192 fewer K/V bytes.
Summing three pass gradients for the shared middle implies 992 scalar additions, beyond the
matrix work matched by the untied work control. Both layouts spend 1,200 rotation MACs for the
shared and work-matched arms and 720 for the weight-matched arm. Total streaming forward work
is 15,000 and 9,272 matrix MACs, respectively.

`LoopConfig::work` counts multiply-accumulates for projection, RoPE rotation, attention and
readout as executed by the CPU reference. The calculation includes masked slots in the matrix
shapes. Uncached backward counts two derivatives for matrix products with two tracked operands
and one input derivative for the fixed rotation. The reported total applies to the reference path.
Fused implementations can have different arithmetic. The ledger reports the scalar additions
implied by shared middle gradient accumulation separately. Memory figures are tensor payload counts.
Other elementwise arithmetic, optimizer work, activation retention, allocator overhead, elapsed
time and peak memory are outside the ledger. Timing and peak memory are unmeasured. The fixture's
record type is initialized and the driver rejects trained records. The optimizer test makes one
synthetic update to check the sum of gradients. The fixture supplies no trained comparison.

### 250M analytical anchor

The existing dense token baseline has 20 blocks, width 1,024, 16 query heads, four K/V heads,
head size 64, SwiGLU width 2,688 and vocabulary 32,000. Its exact inventory is 32,768,000
tied embedding weights, 10,881,024 weights in each block and 1,024 in the final norm.
The total is **250,389,504**. The anchor uses the existing token baseline for the inventory
cross-check. Five example tokens fit inside every layer's attention window.

| Five-token full-depth anchor | Count |
| --- | ---: |
| Block-token applications | 100 |
| Block parameter applications | 1,088,102,400 |
| Final norm applications | 5,120 |
| Embedding lookup values | 5,120 |
| Tied head parameter applications | 163,840,000 |
| Visible query-head/key pairs | 4,800 |
| Uncached score slots including the mask | 8,000 |
| Uncached projection MACs | 1,087,897,600 |
| Reference rotation MACs per direction | 8,192,000 |
| Uncached attention MACs | 1,024,000 |
| Uncached vocabulary head MACs | 163,840,000 |
| Uncached total forward MACs | 1,260,953,600 |
| Uncached total backward MACs | 2,513,715,200 |
| Streaming total forward MACs | 1,260,544,000 |

### Illustrative shared model

The same counting path gives a near-250M shared example with width 2,304, 36 query heads,
nine K/V heads, head size 64, SwiGLU width 6,592 and vocabulary 32,000. The three-middle-pass
example stores one middle block and separate lead and tail blocks. It has 73,728,000 tied
embedding weights, 58,839,552 weights per unique block, and 2,304 final norm weights. These
are illustrative dimensions for accounting. The calculation constructs zero models.

| Five-token illustrative arm | Unique weights | Logical depth | Block-token applications | Visible pairs | Uncached score slots | Uncached forward MACs | Uncached backward MACs | Streaming K/V bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared middle | 250,248,960 | 5 | 25 | 2,700 | 4,500 | 1,844,697,600 | 3,684,787,200 | 115,200 |
| Weight-matched untied | 250,248,960 | 3 | 15 | 1,620 | 2,700 | 1,254,274,560 | 2,505,784,320 | 69,120 |
| Work-matched untied | 367,928,064 | 5 | 25 | 2,700 | 4,500 | 1,844,697,600 | 3,684,787,200 | 115,200 |

The shared and work-matched arms apply 1,470,988,800 block-parameter scalars. The weight-matched
arm applies 882,593,280. All three arms use five input positions, 11,520 embedding lookup
values and 368,640,000 vocabulary head parameter applications. The shared gradient sum implies
117,679,104 scalar additions. The reference rotation adds 4,608,000 MACs in each applicable
direction for the shared and work-matched arms and 2,764,800 for the weight-matched arm.
Their streaming forward totals are 1,844,467,200 and 1,254,136,320 matrix MACs, respectively.
Timing and peak memory are unmeasured for each illustrative arm.

## Hosted checks

The existing NCM hosted job runs `cargo test --workspace --locked` from `models/ncm`.
The `looped` integration target covers the paired comparison, single-pass token-baseline
parity, independent tied and untied middle unrolls, real Flex autodiff, synthetic SGD, complete
weights restore, and growing and wrapped state replay. The narrow hosted invocation is
`cargo test --locked -p ncm-model --test looped`.
