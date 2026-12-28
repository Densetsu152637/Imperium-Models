
# Cursus baseline trainer

The trainer runs the ordinary dense decoder, the fixed shared middle and both untied controls.
Hosted tests use Flex CPU, fictional inputs and the workspace's Cursus check script.

## Manifest and clearance

The run pins each manifest, both identities of the N-EVIDENCE receipt, its checker revision, the
exact exclusion and input lineage digests, grants, masks, seeds and ceilings. The external
authority provider resolves independent pins and grants afresh at each read, update, restore
and publication boundary. The ordinary checker receipt has neither model-text clearance
field. The scoped receipt requires both the independent open-text grant and tokenizer-binding
pins and a distinct open model-written origin. Its producer is N-3b. The ordinary synthetic test
runs the actual collision checker. The separate scoped fixture checks the wire contract.

Token shards are ordered little-endian u32 objects with individual causal ranges. The trainer
opens a bounded content-addressed reader after admission, streams the entire object to verify
its digest, and retains only the exact approved range. No manifest path is opened. Development
evaluation, tuning, training and tokenizer use have separate grants. Confirmation and final
partitions stay sealed. Synthetic grants only open this crate's hosted fixtures.

## Admission and optimizer state

The CPU and CUDA paths use one independent, consume-once fit hook on a fresh invocation. The hook
binds the run, backend, use, shape, budget and written peak ledger. N-FIT-CHECK supplies the
production fit policy. CPU charges tensor residency to host memory. CUDA additionally requires
the Cursus start and training guards, with exit code 88 for a lost device. A terminal attempt
disarms its watchdog and seals the stopped session against updates, export and device reads.

Each optimizer step accumulates summed observed next-token gradients across padded lanes and
normalizes once by the observed count. Stable named parameter masks control the Adam updates.
The independent hosted oracle checks the weights, moments and steps for both decoder layouts.

## Checkpoint storage and recovery

The trainer uses one full-frame replacement at every accepted optimizer step. A 250-million
parameter f32 arm whose entire inventory is trainable writes roughly 3 GB per step for the
weights and two Adam moments, before header and journal bytes. Every invocation must approve
both an `ssd_bytes` peak-residency ceiling and an `ssd_write_bytes` cumulative write ceiling. The
trainer charges a conservative upper bound for each staged frame and both journal replacements.
Actual write bytes from the observer occupy a separate counter. The upper bound can exceed the
bytes written by an interrupted attempt.

The journal holds up to 1 MiB and the frame reserves up to 256 KiB for its directory and state.
The peak ledger reserves the old and staged checkpoint and both journal copies. Exceeding either
write budget, a full journal or an I/O failure stops the operation. Use a separately approved
checkpoint path for an independent trial. This module introduces no alternate cadence.

The path lock protects the exact prior frame, its payload checksum and the sampling shape.
The journal records an in-flight attempt before work. After writing the tensor payload, the
trainer checks final observed charges, seals the candidate and atomically records its digest
before replacing the old frame. On restart, a prepared digest matching the frame settles
success. A prepared digest with the old frame intact settles rollback and charges the attempt.
Failure before the first frame also leaves chargeable records. An interrupted attempt without
a final charge observation requires external recovery. If the directory sync fails after the
replace, the trainer retains the committed state, exposes the durability status and stops.

## Evaluation and evidence

Evaluation has explicit prompt-plus-answer, work and wall limits and request-local decoder
state. Training weights, Adam state, data cursor and RNG remain intact. The next
optimizer attempt includes accumulated evaluation charges. When a run ends after
evaluation, record the pending evaluation receipt in the independent metering log. Native CPU replay
requires an exact N-SOURCE clearance, eligible development bytes and the same fit hook. The
production 32k reference is pinned by N-SOURCE. A hosted synthetic test uses a separately
pinned 32k fixture with the same bytes. Unavailable native controls have an explicit outcome.

The existing trajectory and literal-copy scorers take independently pinned policy and
observation files through `scripts/score-records.py`. The observation carries committed token
IDs. The pinned adapter derives rendered text, ordered actions, synthetic final receipts and
the seven raw probe observations from those IDs. The scorer runs after decoding.

The ledger reconciles an independently assigned cell inventory against complete pinned attempt
journals. Credit mappings bind the source, tokenizer and committed ranges so retries and
structural tokens accrue no extra source-byte credit. Resource fixtures are initialized and
unmeasured. Seeded timing pairs record both trial sides, and each side requires allocation,
RNG, cache and state reset evidence. The dense 250M-class work figures are analytical.
