# Cursus baseline trainer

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
verify its digest, and retains the exact approved range. Drop a staged handle to release its
partition's slot before staging a replacement. The operation charges bytes read and retained
even when a later error prevents delivery. Training, tuning, tokenizer and development
evaluation each need explicit grants. Confirmation and final partitions remain sealed.

## Fit, lifecycle and optimizer

Start or resume supplies the checkpoint path in `RunIo` and a fresh independent fit check.
The hook receives the run, backend, use, shape, budget and analytical peak ledger. CPU counts
tensor memory as host residency. CUDA also uses the Cursus start and training guards. The
trainer checks fresh authority after the initialization lock, before restoration, before
sample release and a model update, and after external callbacks before publication.
Device loss stops the session and retains exit code 88.

Each optimizer step sums observed next-token gradients across padded lanes and normalizes
once by the observed count. Stable named parameter masks control the Adam updates. The
hosted oracle compares weights and moments for both decoder layouts. The next step call uses
the same checkpoint path already bound to the session.

## Checkpoint storage and recovery

The checkpoint path, lock marker and checksummed attempt history form one run. Give each
independently assigned trial its own path in an approved directory. The journal holds up to
1 MiB and reserves the maximum sample inventory before starting an optimizer attempt.
A successful step replaces the full checkpoint, including a header of up to 256 KiB.
A fully trainable 250-million-parameter f32 model writes roughly 3 GB per update for weights
and Adam moments, before header and journal bytes.

The storage budget has both a peak residency limit and a cumulative write limit. The
operation reserves for its payload and up to three journal replacements against the
larger of previously reserved and observed cumulative writes. A late write also checks
remaining space against current telemetry. These reservations are conservative write
charges. The independently observed physical bytes have a separate counter.

The journal records an intent before production work. Supply operation-local observations
through `Observe`, including a final receipt even when work fails. A zero-valued final
receipt explicitly observes zero external charge. An absent or failed receipt leaves the
operation unresolved. Reopening requires the complete journal and verified checkpoint
payload, plus the frame's original state and counters. In-flight cost reconciliation needs
external evidence before further work can proceed. Keep that evidence in the independent
operator's durable metering system.

For an optimizer update, the prepared journal binds the old frame and the exact candidate
after payload flush and terminal metering. Recovery accepts the candidate if it is the
published frame and charges rollback if the old frame remains. A directory sync failure
after replacement stops the live trainer with the committed boundary retained. Export
uses separately approved new destinations and publishes trained cursus-loop-v1 bytes
without clobbering any existing file. It uses the same run's cumulative write budget.

## Evaluation and evidence

Evaluation uses a development range and a request-local decode cache. It checks the prompt
and answer lengths, keeps weights, optimizer, cursor and RNG intact, and checks live limits
across tokens and at the terminal boundary. Its costs persist in the run journal, including
when it is the last operation. Native CPU replay holds a separate metered invocation,
requires exact N-SOURCE clearance and compares the same development bytes with the pinned
32k reference. A missing compatible native source is recorded as unavailable.

The existing trajectory and literal-copy scorers use the pinned policy and observation files
in `scripts/score-records.py`. The adapter joins actual committed IDs with explicitly assigned
raw D1–D7 roles, prompt variants, sample identities and scripted challenge evidence. Synthetic
greedy witnesses exercise this wire contract. They provide no sampling benchmark or
independently trained validator.

The ledger requires one row per independently assigned run and cell, verifies complete
attempt fingerprints, retains outcomes and exclusion reasons, and measures delivered
microbatches and prefill where present. Credit maps attribute literal source ranges once.
Fixture records are initialized and unmeasured. Seeded timing pairs retain chronological
outcomes and use explicit allocation, RNG, cache and state reset receipts.
