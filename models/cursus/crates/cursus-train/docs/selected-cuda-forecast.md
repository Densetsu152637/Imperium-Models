# Selected CUDA training forecast

`CheckedSelectedCase::prepare` checks the exact selected arm manifest, recipe, positions, run mask,
input grants and signed dense CPU FIT references, including a Resume reference when the schedule
contains one. The existing selected trainer supplies the padded lanes and positions. Supply an already
verified selected FIT configuration and current input authority. `forecast_selected_cuda` then
uses this checked case and the explicit capacity scenario to return a versioned byte report.
The report carries no launch authority. CUDA training for selected arms remains closed.

The calculation takes the maximum of the startup, backward, optimizer update, evaluation,
publication and restore phases on each axis. Enabled draft training also checks frozen target
construction, one document replay and head backward separately. It retains dense gradients across
parameter masks, prior accumulators on later microbatches, saved K/V operands and their adjoints,
separate QKV and rotated QK parents, and the full applied loop depth. Cosine and sine tables
use the full head width, with separate allocations per streamed table pair or document and
separate host source and bounce copies. The rotation matrix has its own reserve. Depth mixing
sums each document's pitched graph within the worst signed lane and keeps the padded shared
loss. Cutoffs and matched controls keep their conservative matched forward allowances. Disconnected side optimizers contribute no
moment or update scratch. Capacity uses F32 tensors, I32 indices, U8 masks, host conversion and
readback copies, and CUDA row pitch with 512-byte allocation rounding.

The scenario supplies known available bytes, an explicit ceiling, pressure by class and concurrent
worker, an operating reserve on every axis, and an independent backend floor and residual bound.
The residual covers allocator pages, kernel and driver workspaces, pinned pools, and queued
transfers and repacks, including work retained after a failure. It requires positive device and
host bounds. The calculation uses the stricter signed and scenario limits and the larger
signed and scenario reserve on each axis. Missing pressure, unknown residency, required spill,
invalid configuration and arithmetic overflow refuse the forecast. The deployment card's decimal
limit is specific to deployment. Wall, work, spend, effective physical writes and update authority
still require runtime validation.

## Storage and resume convention

The forecast accepts a fresh schedule or a separately resolved `SelectedAttemptLog` of the same
selection. Read that log under fresh existing authority before forecasting a remaining Resume.
Drop the previous trainer and its stage leases before reopening. Storage residency includes two
frame allowances, three bounded journal copies, the lock marker, and one frame allowance per
retained export. Host residency includes staged input, selected metadata, journal bytes and two
decoded histories, plus snapshots, retained captures and transfer buffers in the corresponding phases.

The one-MiB journal capacity includes all signed operation slots and one transient prepared Step.
An adaptive Step reserves its per-position exit metadata at the padded shape. The bounded
schedule replays the signed sample order and requires a supervised target in every
microbatch. A successful Step advances the cursor. Failed attempts and resumes use the
same committed sampler boundary. A scheduled architecture export must also fit the
existing selected JSON header cap independently of the available storage. Cumulative writes
charge each unused slot at its normal write reservation and replace each used slot with its settled
write debit. A failed attempt consumes a slot and its debit. After one failure, at least two signed
failure slots are needed to reserve the next attempt. Remaining successful-step capacity is limited
by the signed Step count, journal capacity and cumulative write budget. The report also gives the
settled operation counts and resolved frame identity so a downstream reader can apply the same
capacity convention.

## Synthetic byte matrix

Each row uses F32, two lanes padded to eight positions, one accumulation and the full dense
update mask. The model has vocabulary 16, width 8, two query heads, one KV head, head width 4,
feed-forward width 12, a three-position attention window and two middle passes. Halting and draft use shared middle weights.
The other arms use independently stored middle weights. Feedback and correction use bottleneck
2. Enabled draft uses head width 2 and horizon 4.

The schedule has one Start, Step, Resume, Evaluate, Capture and Export, two Stage slots
for the training and development partitions, and zero failed attempt slots. The signed and scenario peak caps are 12,000,000 bytes on each axis, with
96,000,000 bytes for cumulative writes. The synthetic scenario adds 1,048,576 backend bytes
each on device and host, 1,024 bytes per pressure class on each axis, zero concurrent workers,
and 65,536 bytes of operating reserve per axis. Host values add `M = 4096 + 16 × (bytes of the
arm manifest, recipe, preregistration and positions combined)` for the exact signed metadata.

| Arm and control | Device bytes | Host bytes | Storage peak bytes | Cumulative writes | Journal bytes | Forecast |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Adaptive halting, fixed shared middle, work-matched fixed depth | 2,606,592 | 7,525,116 + M | 4,062,480 | 25,729,440 | 31,401 | Fits |
| Delayed feedback, norm-matched shallow | 2,727,424 | 7,559,164 + M | 4,088,016 | 25,746,464 | 23,209 | Fits |
| Delayed feedback, zero injection or compute-and-discard | 2,723,328 | 7,559,164 + M | 4,088,016 | 25,746,464 | 23,209 | Fits |
| One correction, norm-matched shallow | 3,710,464 | 7,559,164 + M | 4,088,016 | 25,746,464 | 23,209 | Fits |
| One correction, zero injection or compute-and-discard | 3,706,368 | 7,559,164 + M | 4,088,016 | 25,746,464 | 23,209 | Fits |
| Depth mixing | 1,405,952 | 7,553,084 + M | 4,083,456 | 25,743,424 | 23,209 | Fits |
| Depth mixing, identity, earlier input or compute-and-discard | 1,402,880 | 7,553,084 + M | 4,083,456 | 25,743,424 | 23,209 | Fits |
| Draft enabled | 1,356,800 | 7,587,395 + M | 4,089,171 | 25,747,234 | 23,209 | Fits |
| Draft loss off | 1,332,224 | 7,525,116 + M | 4,062,480 | 25,729,440 | 23,209 | Fits |

The reduced signed draft-enabled case with only Start, Stage, Step and Resume has a 290,577-byte
frame allowance, a 14,889-byte journal bound and 12,873,617 reserved write bytes. It leaves
10,643,200 device bytes, 5,284,336 − M host bytes, 8,201,406 storage bytes and 83,126,383
cumulative write bytes of headroom. The test commits one CPU update with draft-head activity,
then reopens that exact frame under fresh authority. Separate checks set each of the four byte
limits to equality and to one byte short. The adaptive retry schedule with two lanes, two failed
attempt slots, two stages and one Resume fits the journal at 499 positions (1,046,569 bytes)
and exceeds it at 500 (1,048,617 bytes). A separate signed draft retry uses two accumulations,
two successful steps and two failure slots with only `norm.gamma` in the dense update mask.
It reserves 26,276,676 write bytes initially and 26,276,677 after the first failure and prior
terminal debit. The remaining Step can then restage and retry from the committed sample boundary.

The configured 250M shared model uses vocabulary 32,000, width 1,536, 24 query heads, eight
KV heads, head width 64, feed-forward width 13,056 and four middle passes with full attention.
At one lane and 512 positions, the full F32 mask has a 17,893,675,008-byte optimizer-phase
allowance. It includes ten full trainable-sized scratch copies as a conservative policy
reserve. The Adam implementation updates one tensor at a time, and the reserve does not
represent measured simultaneous allocations. With the same synthetic pressure as the matrix,
a 16 GiB training ceiling refuses this forecast. Using just `norm.gamma` on the same geometry
fits the synthetic scenario with a 3,976,458,240-byte update allowance, 64 GiB host and storage
ceilings, and a 96 GiB cumulative-write limit. The smaller signed CPU restart still applies
only to its own geometry, mask and schedule.

The hosted Cursus checks discover `selected_cuda_` tests in `cursus-train`. The matrix uses
independent byte vectors, the 250M case uses parameter shapes without allocation, and the
restart and retry cases use the existing synthetic CPU trainer and journal.
