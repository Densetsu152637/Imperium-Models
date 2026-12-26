# Adaptive stopping on the dense loop

The opt-in `ncm_model::halting::HaltingArm` runs the ordinary dense shared-middle
decoder with a frozen stopping rule. The arm takes a model and creates independent,
bounded request states. `HaltingMode::Disabled` uses the full schedule. A fixed
control can select any shared middle depth. Untied weights support the full fixed
schedule.

## Execution and cache rules

Depths count middle passes from one, between the lead and tail. Admit
`1 <= d <= fallback <= H <= model.middle_passes` before accepting a request.
The scorer runs once at `d` when `d < H`. It reads a copy of the current token's
residual row after pass `d`, as f32 values. Frozen affine projections use f64
arithmetic. The scorer receives no token IDs, labels, future or unexecuted states,
realized cost, request labels, or workflow inputs. If `d = H`, the arm skips the gate.

The decision continues through `H` only when

```text
predicted_current_gain + state_weight × predicted_later_gain > price_per_pass × (H - d)
```

Current gain is a signed change in next-token correctness. The direct scorer uses
tanh. The event scorer uses the probability of repair minus the probability of
damage from one repair, damage and unchanged softmax. Later gain is the change in
mean target-token probability over a fixed teacher-forced suffix horizon. Its head
uses tanh. State weight and price are finite and nonnegative. A tie stops. Any
invalid score takes the fixed fallback. Extension resumes the original fork and
continues through the admitted depth, so fallback never reruns the probe.

A request commits one token before reading the next. Each executed middle pass
projects and retains its own K/V row. A query at middle pass `j` uses the row from
`min(j, executed_depth)` for each prior visible token. It uses the source token's
absolute position for RoPE. Lead and tail queries read the earlier lead and tail
rows, and a tail row carries its original readout tag. Skipped passes write zero
K/V rows. A design that projects replacement rows for every skipped pass has
different state and compute costs. This reference uses ordinary attention with
cross-depth mixing and feedback disabled.

`step`, `prefill` and ragged `prefill_batch` replay this order. An empty batch
lane does no token work. In mixed-depth training replay, the same window mask
and chosen row apply to each query. The hard decision is outside autodiff. The
selected Burn path, including legal earlier K/V, retains its gradient. A chunk or
batch commits after its inputs and all lanes succeed. Snapshots hold the full
retained window. Another arm, request lineage, reset, partial snapshot or
invalid row marker causes restore to fail before mutation.

## Training objective and paired controls

The pilot can collect detached probe features on a labelled selection split. For
each candidate position, start both controls at the same staged prefix. The
next-token target labels whether the two branches repair an error, cause damage
or leave correctness unchanged. Fit the event logits by categorical
cross-entropy. Fit the direct signed gain by squared error to +1 for repair,
-1 for damage and 0 for unchanged. Fit the later head by squared error to the
paired mean target-probability difference over the fixed suffix horizon.
Use separate terms for each head. Backbone replay uses next-token
cross-entropy on the selected logits. The frozen gate and discrete routing have
no backbone gradient. The pilots select and freeze the learned gate, fixed
comparator, price, suffix horizon and state weight before confirmation.

The CPU evaluator runs three branches from a single depth-`d` fork.

| Source readout | Source execution | Purpose |
| --- | --- | --- |
| d | d | Baseline early exit |
| d | H | Isolate effects of keeping the deeper source rows |
| H | H | Full continuation with deeper readout |

All three branches use the same forced suffix IDs and query schedules on their
own committed state. A separate greedy fixture forks those states and keeps
generated IDs out of labelled scoring. The first two
branches must agree on shallow source rows, source logits and all-shallow suffix
outputs. With a forced delayed deep query, the test checks the actual source row
and its payload after the source changes and after rollback. Suffix quality from
the retained-depth contrast is reported separately from the full-continuation
contrast. Labels are applied after rollout. Repair and damage estimates and
observations share the denominator of all candidate pairs. The CPU fixture
compares direct and event-decomposed gain both with and without predicted later
benefit. It fixes the three-token horizon, state weights 0 and 0.5, and prices
0.125 and 0.5 per additional pass. For each labelled pair an independent
target-relative softmax checks both signed suffix contrasts. The fixture
checks the continuation mask and net benefit of each price and state arm
against the same four positions, including the positions that stop.

A separate two-request fixture uses hand-set weights and fixed next-token
targets. It weights the two observed case records by 11 and 15 for both
matrix MACs and correct answers. The adaptive arm charges 276 and 172
matrix MACs per case, including its gate projections. Fixed depth 2
charges 216 per case, so both arms total 5,616 matrix MACs under these
multiplicities. Omitting the gate breaks the equality. Fixed depth 3
matches the adaptive accuracy of 11 correct out of 26 weighted cases
and activates more matrix work. These are exact counts for the initialized
fixture.

## Accounting and hosted checks

The per-token trace records the route, selected depth, actual applied blocks,
skipped middle slots, visible pairs, and all scored entries, including masked
entries. It records the gate's f32 input bytes and four affine MACs per feature
when scored. Bias and nonlinear operations are outside the gate MAC count.
The K/V ledger separates bytes written at the position, the retained lane cache,
and the largest single application score and concatenated K/V payload.
The window-three fixture checks that a query still scores four slots per
block at rollover, with three slots visible. At positions 3 and 4, its
heterogeneous three-token window holds 176 K/V bytes. Single-application
score and K/V scratch payloads are 16 and 64 bytes respectively. Both
outer blocks contribute to the written and retained bytes.
The trace's activation payload includes every executed pass. A branch with
shallow readout that executes through `H` pays for those passes and their
retained tensors. Masking output after a full-depth computation leaves the
full-depth projection and activation charges in place.

The CPU workspace runs the `halting` integration tests. The narrow hosted
invocation from `models/ncm` is `cargo test --locked -p ncm-model --test halting`.
The reference records no wall time, peak allocator memory, trained quality,
or training stability. Trace payload counts omit aliased storage,
temporary kernel buffers, host synchronization and autodiff retention.
