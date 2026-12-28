# Serial target verification

The opt-in `cursus_model::verification` module checks draft IDs by running the real
serial Cursus target. It supports the fixed streaming decoder, halting arm, feedback
arm and depth-mix arm. Use `Slot::serial` from the same slot configuration as the
undrafted baseline. The slot borrows its selected arm, including its weights, model
configuration, schedule or policy. It creates and owns that arm’s request state.

## Proposal interface

Create a `Slot` with an explicit `Control`, a nonempty prompt, and a bounded `Request`.
The control supplies the legal ID set, optional EOS and optional absolute boundary.
A control can override the legal set at a particular absolute generation position.
Greedy comparison takes the maximum legal score and breaks ties by lowest vocabulary
ID. `prefix` borrows the live raw logits, native pre-head hidden row, selected
schedule, halting route, legal set and terminal status. `pending` exposes the same
read-only view of an isolated branch, for a native proposal head or a continuation
comparison.

Begin on the live revision, then pass a draft to `verify`. Each proposal is checked
against the next-token row on the accepted prefix. The first mismatch emits the
serial corrective ID, if a target step is allowed, and ends the batch. An in-vocabulary
but masked proposal is a mismatch. An out-of-vocabulary ID at a reached position
refuses the transaction. IDs beyond the first rejection, exhausted budget, hard
boundary or EOS are never checked or fed to the decoder. EOS is fed once before
ending generation. A bonus requires a nonempty fully accepted draft, remaining
budget and a target position with legal support. Empty greedy drafts emit nothing.
Call `serial` for a single serial decision. For sampled requests `verify` also
stages at most one serial decision and ignores the proposed IDs after bounding draft
length.

A `Batch` reports the emitted IDs in target order, accepted prefix length, correction
and bonus flags, and end condition. Each ID in a successful batch corresponds to one
serial target step. Publish with `commit`, which installs all staged state and
returns the batches together. Until then the batch is provisional. An error while
verifying drops the affected branch. `cancel` abandons it without consuming live
positions or draws. A child can only begin on a verified parent, and can publish only
into that parent. Child publication retires the old parent and child handles. Parent
publication discards any unmerged child. Reset also retires all old branch handles,
including on reuse of the same request label. A failed prime leaves live state intact.

Each slot holds one live frame and at most one candidate and one nested child. Each
frame holds at most one configured K/V window, or the request limit for unwindowed
attention, plus one readout and the arm's actual sidecar. Forks share immutable
tensor storage. The stream operation can additionally hold the target's transient
attention and trace storage. Per-position mask overrides are stored once, bounded by
the request’s available positions and target vocabulary. Each branch checks at most
the configured draft limit, capped at 64 IDs, plus one target step. No rejected IDs
or evicted rows are replayed. Resident memory and elapsed time are unmeasured.

## Score and sampler contract

`Scores` validates shape, all finite entries, and a nonempty legal set. Declared
normalized input must meet an absolute log-mass error of 0.005 over the full row
before masking. Logits have no unit-mass declaration. Optional normalization
subtracts the largest legal score before exponentiating in f64. A masked ID has
zero probability. A greedy winner alone carries no confidence guarantee.

CPU serial sampling uses inverse-CDF categorical draws at unit temperature over
all legal IDs, in ascending vocabulary order. The request seed and wrapping u32 draw
counter determine each draw. The live counter advances once per committed sampled ID.
Greedy verification consumes no draws. The device sampler has separate settings,
kernels and random draws. Speculative sampling and accelerated verification are
disabled. The frequency fixture freezes seed 481 and 16,384 draws from legal logits
0 and 1. The allowed absolute frequency error is 0.02 per legal ID, relative to
probabilities 1/(1+e) and e/(1+e). The masked high-logit ID must have zero hits.
Exact interval fixtures check both sides of the unequal cutoff and tied boundaries.
A fixed draw through the real decoder must also select an eligible non-greedy ID. Sampled equivalence concerns the specified target
distribution.

## CPU fixtures

| Target witness | Check |
| --- | --- |
| Cursus loop | Shared, weight-matched and work-matched depth shapes. Rollover, every first rejection, full acceptance, bonus, exact K/V values, retained readout depth, and continuation. |
| Halting | Both real adaptive routes and a mixed window where a deep query reads a shallow row, with exact schedules, cached projections and subsequent decisions. |
| Feedback | Disabled, delayed and single-correction targets, including bottlenecks 5 and 6 for both active modes and the actual delayed source tag and payload. The fixed serial cases also cover the published matched control shapes. |
| Depth mix | The matched depth shape, including every mix mode, retained K/V and future attention sources. |
| N-PAIR | The actual `causal.SpanState` and signed table in the CPU witness from `princeps-pair`. Start at 30 or 31 text IDs, cross both completed spans on a rejected branch, restore the cursor and order IDs, and compare features, logits and serial continuation through 65. The logical cursor also counts interleaved framing IDs. Each prefix retains one owned, single-use rewind handle, and forks start without a handle. |

The Rust fixtures run with the Cursus workspace checks. The N-PAIR witness is
discovered by the existing `experiments/princeps-pair` NumPy unittest job. The Python
fixture exercises the order sidecar in its own causal model. It is independent of the
Rust decoder arms. These are initialized CPU checks. Deployment-size parity and
the frequency of natural rejection remain unmeasured.

## Historical negative results

The historical Research notes `verified-text.md` and `copy.md` report 36 differing
restore and replay comparisons per size despite matching tokens, 480 matching
checks after retaining projected rings at 33.52 MiB extra per snapshot, and 144 of
256 raw BF16 rows beyond the 0.005 log-mass tolerance. Those observations remain
unverified here. The `cache29.py` and `normalize30.py` records refer to legacy captured
binary outputs outside this repository’s CI inputs. The independent Rust fixtures
plant stale or corrupt retained state and a finite BF16 row with a matching greedy
winner that fails the normalized log-probability contract.
