# Cursus trainer

The trainer supports fixed shared middle and the two ordinary untied controls. The workspace
Cursus check uses Flex CPU and fictional fixtures. The analytical controls use the released
32,000-token vocabulary and RoPE base 10,000,000. The six-depth f32 KV payload for
1,000,000 prompt positions plus 32,768 answer positions is 25,381,306,368 bytes. The payload
figure excludes allocator and cache-management overhead, which belongs to N-FIT-CHECK.

## Manifest and clearance

`Plan::parse` accepts the exact run, input and N-EVIDENCE receipt bytes. The run includes the
preregistered task, source pack, length ceiling, repeat and sampling seed. The independent
authority separately supplies the run, input and receipt pins, checker and exclusion pins,
grants, and `ManifestPins.checked_input_sha256`. Scope and time come from one current snapshot.

Produce the independent checked-input pin after reconciling the exact collision request's
sources, parent links, rights, provenance and record edges with the checked builder output
and its tokenizer, vocabulary, ordered merges, ranges and token objects. Hash an object
with `evidence_sha256` set to the checker's canonical `receipt` field and `input` set to the
complete parsed InputManifest v1. Encode compact JSON in ASCII with keys sorted recursively
and array order intact. This is the encoding of Python `json.dumps(value, sort_keys=True,
separators=(",", ":"), ensure_ascii=True)`. In a record shard, `record_ids[i]` belongs to
`source_ids[i]`. Issue this binding independently of the presented run envelope. Refreshing
the envelope requires that this separate pin still match the approved binding.

The ordinary receipt has neither scoped field. A scoped receipt has both independently
approved N-EVIDENCE grant and tokenizer-binding digests, including for human-only inputs.
Openly licensed model-written text requires the scoped receipt and separate trusted consent.
Teacher material, concealed or missing ancestry, and unknown origins are refused. The
synthetic tests call the released checker for ordinary, scoped human and scoped model-text
receipts. The Python and Rust wire cases include array order and escaped Unicode.

Each token object is a sequence of little-endian u32 IDs. `Trainer::stage` opens a bounded,
content-addressed reader after fit and authority approval, streams the whole object to
verify its digest, and retains the exact approved range. Retained bytes can only be released
inside a live trainer operation. The public `Plan::sample` shortcut has been withdrawn.
Drop a staged handle to release its
partition's slot before staging a replacement. The operation charges bytes read and retained
even when a later error prevents delivery. Training, tuning, tokenizer and development
evaluation each need explicit grants. Confirmation and final partitions remain sealed.

## Fit, lifecycle and optimizer

Start or resume supplies the checkpoint path in `RunIo` and a fresh `VerifiedFit`
created through the independently signed receiver. The fit invocation binds the run, canonical
checkpoint path, backend, use, shape, budget and analytical peak ledger. CPU counts tensor
memory as host residency. CUDA also uses the Cursus start and training guards. Live authority,
resource limits and the exclusive window are checked before restoration and input use, before
approving the optimizer update and at publication. Device loss drops the live runtime, retains
exit code 88 and prevents further CUDA use in the process. Restart requires externally
verified recovery and a fresh grant.

See [Princeps fit admission](../../../../../experiments/princeps-fit/README.md) for the
receiver, scope of synthetic replay and independent operational evidence.

Each optimizer step sums observed next-token gradients across padded lanes and normalizes
once by the observed count. Stable named parameter masks control the Adam updates. The
hosted oracle compares weights and moments for both decoder layouts. The next step call uses
the same checkpoint path already bound to the session.

Explicit selected CPU sessions use `VerifiedFit::connect_selected` and
`Trainer::start_selected_cpu` or `Trainer::resume_selected_cpu`. Follow the
[arm contract](../src/arms/README.md) for the versioned input, policy and frame
bindings. A signed selected configuration identifies the original run and
checked positions, the arm and control, the work accounting revision, the
exact allowed grant digests and the separately pinned FIT reference bytes.

Use the [selected CUDA forecast](selected-cuda-forecast.md) for conditional per-arm resource sizing.

### Dense CPU correctness FIT

Attach the exact producer preregistration and positions bytes to a parsed plan with
`Plan::with_cpu_layout`. Use `VerifiedFit::connect_cpu_only` with the operator's
selector and transport, then pass the prepared plan and verifier to
`Trainer::start_cpu` or `Trainer::resume_cpu`. This profile covers
the ordinary fixed shared-middle dense arm, training input and bounded read-only
snapshots. Use a dedicated checkpoint path. The supported scope excludes selected
extensions, evaluation, export, probes and accelerator use. Evidence from this
profile supports correctness only.

The run and independent issuer pin the producer preregistration, which pins the
checked input, grant IDs and exact positions. The trainer checks the complete
ordered training inventory against the approved input and receipt. Each lane
uses one whole token object containing a single document, with every shifted
target observed. Packed objects, partial ranges and excluded targets are
refused before a CPU survey, one-use permit, ledger write, token read or model
allocation, even on resume. Metadata verification uses a bounded parser and the
fixed arm's host budget. The plan retains only the compatibility result.

The operator provisions the existing build-pinned verification anchor and an
independent issuer with a host-only collector. The issuer enforces exclusive CPU
access and the worker, RAM, storage and duration limits outside the training
process. It verifies the running image, current grant and resolved storage scope.
A fixture signature is evidence for the synthetic replay only.

CPU FIT uses version 2 for every request and reply, with the detached signature over
the exact reply body prefixed by `CURSUS-FIT-REPLY-V2` and a NUL byte. Requests and
replies retain the selector, process, fresh challenge, exact request digest and
freshness checks of FIT. The ordinary and selected version 1 exchanges retain their
own wire contracts, including the device clocks and reserve checks.

- A `configure_cpu_only` reply supplies `scope`, `window` and `limits`. Scope pins
  the manifest, running executable, checkpoint path, checked input and exact grant
  set by digest, along with CPU, train, the fixed arm and the batch/token shape.
  The host window identifies the host and lease, generation and validity period.
  Limits specify the enforced thread limit, session duration in milliseconds,
  positive RAM and storage reserves and ceilings, and allowed operations.
- A `survey` reply attests the lease and timestamp, enforced and active thread
  counts, exclusivity and monitoring, observed and available RAM and storage,
  simultaneous pressure and applicable stop or update decisions. The operation's
  live and terminal peaks must fit the lesser of the observed capacity and signed
  limits after simultaneous pressure and reserves. After the issuer acknowledges
  the exact settlement, the trainer clears that operation's peaks. Later surveys
  still check fresh observations and the bound residency forecast. Each dense
  batch charges its incremental work above the larger of measured and accounted
  work before starting.
  The final issuer check follows local input and telemetry callbacks. External lease
  enforcement must remain active through each effect after that sampled decision.
  A `consume` reply returns one permit for the complete binding, including the
  nonce-derived invocation fingerprint, lineage, policy digest, host window, restore flag,
  and forecast peak. Obtain a fresh verifier for every start or resume. The issuer
  keeps permit consumption across reconnects.
- `begin` and `restore` request a transition for the same binding, operation and
  next sequence under the checkpoint lock. An issuer must compare the exact latest
  settled history, frame digest, step, cumulative costs and lineage against its
  own durable state. It accepts a new start only on a fresh lineage and marks each
  accepted transition open until settlement. Restore verifies the reread frame
  before model allocation and requires a fresh permit and fresh staging.
- `settle` reports the operation, sequence and complete settled history commitment
  for the binding that opened the transition. The durable journal records that prior
  invocation, operation and sequence in `cpu_settlement`. The issuer audits the exact
  transition, persists the resulting commitment and debits the transition once
  before acknowledging. The hash covers the bounded compact journal JSON after
  applying the final footer to its row. An unconfirmed terminal observation, write or
  issuer receipt stops the trainer. The issuer retains open transitions across lost
  requests, lost replies, withdrawal, shutdown and reconnect.
- A fresh resume permit requests `reconcile` with the new binding and the exact sealed
  local history before requesting `restore`. A fresh permit provides only the right
  to request this check when a prior transition is outstanding. The issuer confirms
  the prior invocation, operation, sequence, frame and full history against its own
  durable outcome. It reuses an existing debit when the earlier request applied, and
  withholds affirmation for an open transition unless independently reconciled.
  A different binding, rollback, mismatched history or failed acknowledgement
  cannot admit restore. A CPU FIT staged handle stays confined to the session that
  staged it, including at ordinary trainer entry points.

The CPU FIT journal uses version 4 and carries a lineage commitment to the
profile, selector, signed scope and limits. Version 3 journals retain their
existing readers and writers. The version 4 journal uses the ordinary dense
checkpoint payload. Review its exact history with the issuer before reuse.

## Checkpoint storage and recovery

The checkpoint path, lock marker and checksummed attempt history form one run. Give each
independently assigned trial its own path in an approved directory. The journal holds up to
1 MiB and reserves the maximum sample inventory before starting an optimizer attempt.
Admission verifies the full tensor directory with the largest possible checkpoint counters.
Opening a bound history checks all settled write debits plus every remaining reservation
before a device is constructed. A successful step replaces the full checkpoint, including a header of up to 256 KiB.
A fully trainable 250-million-parameter f32 model writes roughly 3 GB per update for weights
and Adam moments, before header and journal bytes.

The storage budget has both a peak residency limit and a cumulative write limit. The
operation reserves for its payload and up to three journal replacements against the
previously settled cumulative write debit. Each operation debits the larger of its
reservation or the independently observed physical writes plus the bounded writes after
that observation. Physical observations, initial reservations, and settled debits are
tracked separately. A late write also checks remaining headroom before it begins.

The journal records an intent before production work. Supply operation-local observations
through `Observe`, including a final receipt even when work fails. A zero-valued final
receipt explicitly observes zero external charge. An absent or failed receipt leaves the
operation unresolved. Reopening requires the complete journal and verified checkpoint
payload, plus the frame's original state and counters. In-flight cost reconciliation needs
external evidence before further work can proceed. Keep that evidence in the independent
operator's durable metering system.

For an optimizer update, the prepared journal binds the old frame, candidate and
the checkpoint's cost anchor. The monotonic deadline is checked after the last external
authority callback and before replacing the frame or publishing a new export destination.
A deadline crossed before publication preserves the old frame. Settlement records wall
time through the operation's output publication and staging and syncing its receipt body.
If the deadline passes after frame publication, the complete optimizer step and its cost
anchor remain committed. The trainer returns a wall stop, disarms the session, and records
the timeout and full settlement charge in the attempt history. That charge prevents another
operation under the exhausted wall budget.
The final 41-byte checksummed footer, sync and journal replacement are administrative
settlement. This bounded tail has a write debit and no further device work. CPU FIT
requests its issuer acknowledgement after durable local settlement.
Wall time is sampled before that footer. Failed footer or journal replacement leaves no
usable settlement. Recovery requires a verified frame and a matching settled journal;
a prepared but unsettled frame requires external reconciliation, even if it was published.
The checksum detects damage. Recovery assumes the approved directory supplies the current
sidecar. An older internally consistent copy requires external freshness evidence.
A directory sync failure after frame replacement stops the live trainer. Export publishes
trained cursus-loop-v1 bytes, or a selected arm extension of those bytes, to a new destination under the same run's write budget.

## Evaluation and evidence

Evaluation uses a development range and a request-local decode cache. It checks the prompt
and answer lengths, keeps weights, optimizer, cursor and RNG intact, and checks live limits
across tokens and at the terminal boundary. Its costs persist in the run journal, including
when it is the last operation. Native CPU replay holds a separate metered invocation,
requires exact N-SOURCE clearance and compares the same development bytes with the pinned
32k reference. Native history reports absent, incompatible and completed controls, with
origin and actual input and prefill extents where applicable. Read it through
`AttemptLog::read_native` under development authority. It has no training trial credit.

The existing trajectory and literal-copy scorers use the pinned policy and observation files
in `scripts/score-records.py`. The adapter joins actual committed IDs with explicitly assigned
raw D1–D7 roles, prompt variants, sample identities and scripted challenge evidence. D1
requires a common prompt and D5 requires the later checkpoint to continue the committed
initial turn. The scorecard identifies the synthetic greedy decoder explicitly and makes
no sampling or independently trained validator claims.

The ledger requires one row per independently assigned run and cell, verifies complete
attempt fingerprints, retains outcomes and exclusion reasons, and measures delivered
microbatches and prefill where present. The independently assigned completion event is the
last successfully settled optimizer step at the scheduled target or the exact development
shard and answer length after the successful optimizer target. A committed step that times
out contributes its work and costs to the totals and appears as timed out. It earns zero
completion, useful target or source-byte credit. Reopen, capture and other administrative
operations contribute costs without creating a completion. Credit maps attribute literal source ranges once.
Fixture records are initialized and unmeasured. Seeded timing pairs retain chronological
outcomes and use explicit allocation, RNG, cache and state reset receipts.
