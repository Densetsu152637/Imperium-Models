# Princeps pilot data manifest

The [cursus-sft pilot API](../../crates/cursus-sft/src/pilot/mod.rs) produces the
trainer's InputManifest v1 and a scoped N-EVIDENCE receipt. It is separate from
the legacy SFT conversion command. A reviewed input can contribute literal
corpus bytes. Teacher demonstrations, predictions, hidden states, distillation
targets, and Ratio material are ineligible. Upstream quality filtering does not
establish the origin or licence of an example.

## Separately issued approvals

An independent owner first reviews the exact source identities, rights,
transformation graph, family assignments, and exclusion policy. The requester
supplies no default source paths or grants. The owner independently pins the
long-context source/tokenizer grants, the checker and builder revisions, the
complete opaque exclusion seal, and a pilot permit. The exclusion custodian
supplies a separately pinned reviewed inventory. The permit has version 1,
the API's `intent_sha256`, operation `build` or `resume`, a UTC
`expires_unix`, and `independently_disjoint`. For resume, it also requires
`checkpoint_sha256` from the original approved checkpoint metadata.

The permit binds the N-SOURCE control digest, pilot stages, physical source
and tokenizer declarations, exact pack order, reviewed byte and token limits,
and all independent builder/checker pins, including the custodian inventory pin. It does not depend on a receipt for
a build it has yet to authorize. A source whose independence from legacy or
reserved material cannot be established is refused. The permit is limited to
the declared operation and confers no training or tokenizer-fitting grant.
There is no provisioned live permit here.

The builder checks all declarations and grants before its source reader is
called. It checks the exact tokenizer bytes against the reference BPE
identity, validates UTF-8 and round trips, and clears the exact evidence with
N-EVIDENCE. Development and training are separately granted and family
disjoint. The exclusion inventory contains hashes for confirmation, final,
and reserved Ratio families and workflow derivatives. Those partitions are
sealed and cannot be packed. A collision miss never supplies missing
provenance. The builder requires the exact reviewed seal and matches each
entry against the separately pinned inventory before source I/O. The
`princeps-pilot-exclusion-inventory/1` format has `version`,
`seal_sha256`, and nonempty `confirmation`, `final` and `reserved`
arrays of SHA-256 pins of exact seal entries in compact, canonical
ASCII-escaped JSON. Membership must match the seal exactly with no
duplicates across partitions. The custodian establishes coverage and
classification from its original inventory.

The earliest expiry among the operation, applicable material grants, and
tokenizer grant governs both build and resume. The producer checks it
immediately before each reader call and before returning the verified output.

## Output and replay

The trainer wire carries ordered JSONL object hashes, record-to-material
pairs, open licence and origin, immutable content and provenance digests,
direct parents, split digests, and whole half-open LE u32 token object
ranges. The private checkpoint retains the exact JSONL, resolved lineage,
source byte and packed token counts, and tokenizer binding. Keep it in
approved private storage. A material ID denotes an exact checked declaration,
including transformations of an upstream source. Array order is part of the
binding. All declared shard weights must be one because the trainer wire
does not encode weights.

The scoped receipt must include separately granted provenance for openly
licensed model-written corpus text. The producer preserves this as
`open_model_written`, including eligible plain-text derivatives. Rights, lineage, and
immutable source identity come from the exact approved declarations and
checker request. Synthetic fixture origins are restricted to hosted tests.
Production also requires the pinned 32,000-ID tokenizer. The vocabulary hash
covers the compact UTF-8 JSON token/ID pairs in increasing ID order. The
merge hash covers the original ordered merge array in compact UTF-8 JSON.

The checker/producer evidence pin is the SHA-256 of compact Python-compatible
ASCII-escaped JSON with object keys sorted recursively. Its object contains
`evidence_sha256` (the receipt's canonical digest) and `input` (the complete
parsed InputManifest v1). This differs from hashing raw input or receipt
bytes. An independent issuer must obtain this pin from verified evidence
through the trusted review path. The trainer compares it alongside the
independent exact run identity and grants. A candidate's own pin or a newly
hashed run cannot approve a changed association or origin.

Each `CheckedPilot` also supplies exact `princeps-pilot-positions/1`
bytes and their SHA-256. The sidecar ties the raw input, independently checked
input and N-EVIDENCE receipt to ordered training object indices, digests and
ranges. Its segment starts come from the verified packed document offsets.
The observed-target mask excludes every cross-document successor. Build and
resume both derive this evidence before the last permit check.
`verify_positions_bytes` compares a presentation with the same verified
producer output.

The `princeps-pilot-input-preregistration/1` record carries the checked
input SHA-256, exact positions SHA-256 and approved grant IDs as data pins.
The consumer receives independently signed references and the original
sidecar bytes for its authority checks. FIT references and execution approval
are issued separately.

Resume checks the separately granted operation before rereading. It rebuilds
everything under current grants and re-verifies the saved evidence and token
objects against the fresh result. Changed source metadata, physical bytes,
tokenizer, checkpoint, or checker evidence require fresh review. No reviewed
live inputs, production corpus, or training authorization are included here.

## Hosted verification

The `pilot_manifest_accepted_by_trainer` test builds scoped and ordinary
synthetic checker evidence, verifies Rust/Python wire digests, resumes
synthetic producer output, and passes exact metadata through the trainer
reader. Its companion tests cover denial before source I/O and direct or
transformed held-out overlap. Run these through Models CI (`cargo test -p
cursus-sft --locked`). The dependency build of the trainer deliberately
refuses execution authorization for the synthetic fixtures. The [hosted bundle](synthetic-bundle.md)
provides the exact bytes and authenticated positions for a later trainer unit fixture.
