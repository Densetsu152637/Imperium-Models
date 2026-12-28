# Princeps checkpoint source screen

No screened checkpoint qualifies as a compatible pretrained control. The 250M dense pilot arms
are planned from initialization under the recorded owner decision. Keep the existing run holds
including N-PILOT-GO. The initialized pilot has no pretrained baseline. A future pretrained
comparison requires a newly approved source and a frozen native control for each architecture.
Keep selective-versus-broader adaptation held until there is an approved common checkpoint.

[Candidate ledger](candidates.md) records pinned metadata and outstanding compatibility evidence.
Candidate
eligibility, compatibility checks, successful native load, causal replay and target adaptation
are distinct observations. Keep upstream teacher and benchmark exposure unknown where the
upstream record cannot establish it. Known logit distillation excludes a checkpoint. The
permission to use separately identified, verified openly licensed model-written text in the
pilot corpus does not establish checkpoint provenance. The project's March 2023 data cut-off
applies to its own data selection. Exposure in upstream weights remains disclosed separately.

## Before opening local inputs

The offline entry point is `cursus_data::princeps_source::check_local_source`. The caller supplies
the expected SHA-256 of the exact manifest bytes from an independent owner-controlled source and
the stage it is executing. Keep that approval and both local paths outside repository candidate data.
The function checks the approval and scope before invoking a caller-supplied local reader once.
It hashes and validates the buffers that it actually consumes. The reader owns path selection and
must provide approved local inputs. There is no downloader or training entry point.

A version 1 manifest includes these fields.

| Fields | Record |
| --- | --- |
| `version`, `source`, `revision`, `kind`, `stage` | Version `1`, source identity, full 40- or 64-digit lowercase hex revision, `pretrained` or `initialized_fixture`, and `correctness` or `pretrained_control`. An initialized fixture only qualifies for correctness. |
| `license`, `local_use_permitted`, `redistribution` | Applicable license, reviewed local-use decision, and `permitted`, `restricted` or `denied` redistribution record. Admission requires local-use permission and conveys no redistribution permission. |
| `provenance`, `teacher_exposure`, `claims_teacher_free`, `benchmark_exposure`, `known_limits` | Recorded training or initialization details and limits. Teacher exposure is `initialized`, `no_known_distillation`, `unknown` or `known_distilled`. Benchmark exposure is `initialized`, `unknown` or `documented`. Refuse known distillation and unsupported teacher-free claims. |
| `checkpoint_sha256`, `tokenizer_sha256` | Full lower-case SHA-256 of the original checkpoint file and native tokenizer. |
| `config`, `position_encoding`, `cache_layout`, `tied_input_output` | Complete Cursus loop descriptor. Current accepted invariants are `cursus_rope_absolute_v1`, `cursus_kv_per_logical_depth_v1` and input/output tying. RoPE base, scaling, attention window and logical pass schedule come from the exact descriptor. |
| `tokenizer`, `tensors` | Every special token spelling and ID, native pad ID, and the complete name to shape/dtype inventory. The pinned inventory and safetensors ranges must match the payload exactly. The native decoder layout independently determines every stored name and shape, including the shared embedding/readout weight. |

The checked artifact retains the original tokenizer and checkpoint bytes. Use
`LoopLm::restore_weights` for native restoration and record its observed result separately.
The native file must declare the same added token IDs, spellings and roles that resolve after
loading. Replay and 32k comparison share literal encoding. It requires deterministic BPE
without normalization or truncation and a ByteLevel decoder configuration. To prove exact
encoding, it reconstructs each ordinary ID's bytes from the byte-level alphabet and compares
them directly with the input. Added-token IDs are excluded. A marker written as text stays
literal. Call `control_token` to place an explicit structural marker in an active sequence.
The encoder limits declared and rounded right padding to 1,048,576 positions and supplies only
the active prefix to Cursus. It allocates no storage for padding.
Keep the unmodified artifact and tokenizer as the control. The tiny fixture checks exact restored
F32 logits against the original initialized model. It then compares the final cached step with
full-prefix logits and all projected keys and values at that position for both padded and
unpadded inputs.

## Before changing the vocabulary

`compare_reference_32k` accepts only the pinned target from
[the tokenizer comparison](../../../../experiments/princeps-text/pin.json). It compares both
tokenizers on the exact same UTF-8 sample and requires byte round trips. It records input digests,
both ID sequences, the proposed input and tied output mapping for each target ID, and which new
rows the sample actually used. Row matches use token spelling and whether the token is special.
Ordinary target rows cannot reuse native added-token IDs.
That is a proposal for copying rows. Behavior of copied rows still depends on their upstream
training and surrounding segmentation.

The report counts native and target vocabulary parameters and readout multiply-accumulates on
those bytes, along with the copied and newly initialized scalar counts. For real conversion, keep
native and adapted tokenization, checkpoints, row initialization, exposure by source, measured
conversion time and training cost in the evidence, with matched backbone, confirmation bytes,
and unchanged architecture. Attribute inherited pretraining and vocabulary changes independently
from loop, feedback and MoE comparisons. Use the matched-control guidance in
[N-TEXT](../../../../experiments/princeps-text/README.md).

The hosted test uses a 32,000-row synthetic tokenizer to exercise these checks and verifies that
the production reference pin rejects it. There is no measured timing, conversion, pretraining
exposure, or production token overlap result. Correctness fixtures do not substitute for an
unavailable pretrained control.

## Hosted validation

The Cursus job in [Checks](../../../../.github/workflows/checks.yml) dispatches
[`scripts/check.sh`](../../scripts/check.sh). Under `models/cursus` it runs
`cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`,
and `cargo test --workspace --locked` before its existing server and benchmark checks.
The new tests are under `cursus_data::princeps_source::tests`. They exercise the admitted
synthetic pair, its native replay, the same-byte comparison, and denials for unapproved,
unavailable, substituted, incompatible, license-denied and known-distilled inputs. The unknown
lineage test preserves an explicitly unknown exposure classification. Hosted results are pending.
