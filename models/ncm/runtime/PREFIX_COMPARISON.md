# Comparing NCM prefix packing

## Cache hits

In the NCM CI job, open **Project checks** and search for
`packing | cache hits | requests`. After the workspace tests, the
[check script](../scripts/check.sh) reruns just this fixture with
`--show-output` so a successful run prints its table.

To reproduce the capture from the repository root, use the following commands.
The capture procedure is unverified until the test runs.

```sh
git rev-parse HEAD
cd models/ncm
cargo test --locked -p ncm-server --test prefix_comparison -- --show-output
```

Keep the revision, printed table and test verdict together.

[The fixture](tests/prefix_comparison.rs) sends the same system turn, lookup tool
and 50 user turns in order to two fresh, single-slot CPU engines. User text grows
from one to 50 copies of `x` with the byte tokenizer. Each request asks for one
greedy token. A hit means `GenStats.cached_tokens > 0`. The first cold request
counts in each denominator.

The baseline explicitly prepends enough pad tokens to round the full rendered
prompt up to a concept boundary. It can cache every complete concept in the
padded system and tool prefix. The aligned arm uses `encode_aligned_prefix`
and its returned boundary. This synthetic comparison measures cache reuse only.
It does not establish latency or trained-model quality.

## Trained quality comparison

Trained results are pending. The existing synthetic cache-hit comparison measures
prefix reuse. This diagnostic compares the final answers from explicit left
padding and concept-aligned prefix packing on the same trained checkpoint.

### Inputs

Use a clean checkout with an approved, locally available, instruction-tuned
ordinary NCM checkpoint in dense safetensors format. Provide the tokenizer and
config used with that checkpoint. The config must match the checkpoint's header.
The tokenizer must disable automatic truncation and padding.
The runner requires a manifest from the checkpoint's training records with an
observed positive training step and independently recorded hashes. The
safetensors format can also store untrained tensors, so the training record
establishes provenance and the SHA-256 pins verify artifact identity. Keep these
files immutable and on a local filesystem for the duration of the comparison.

Set these environment variables to local filenames.

| Variable | Local file |
| --- | --- |
| `NCM_PREFIX_WEIGHTS` | The approved trained checkpoint |
| `NCM_PREFIX_TOKENIZER` | The corresponding tokenizer JSON |
| `NCM_PREFIX_CONFIG` | The corresponding model config TOML |
| `NCM_PREFIX_MANIFEST` | A JSON manifest with the fields below |

| Manifest field | Value |
| --- | --- |
| `revision` | Full lowercase commit SHA from `git rev-parse HEAD` in the checkout running the comparison |
| `training_step` | Positive integer from the checkpoint's training record |
| `weights_sha256` | Lowercase SHA-256 of the approved checkpoint |
| `tokenizer_sha256` | Lowercase SHA-256 of the approved tokenizer |
| `config_sha256` | Lowercase SHA-256 of the approved config |

Use Git and already cached Cargo dependencies. The runner checks that the
manifest revision equals the observed clean checkout HEAD immediately before
and after each arm. The source revision identifies the comparison code. The
positive training step and artifact pins come from the checkpoint's independent
training record. Run from the NCM workspace.

```sh
cargo test --offline --locked --release -p ncm-server --test prefix_quality trained_prefix_quality -- --ignored --exact --nocapture
```

### Controls and scoring

The six fixed cases cover arithmetic, extraction, ordering, a boundary rule, a
correction across turns, and retrieval of a value from a supplied tool result.
Each arm receives the same ordered cases, message turns and tool definitions.
The tool result is fixed input. Generation uses CPU F32, a 16,384-token context,
one slot, seed 0, greedy sampling and a 96-token budget per case. Each arm loads
its own engine in a separate process, one at a time. The runner stops and reaps
an arm that exceeds 15 minutes and refuses incomplete results. Warmup, prefix
reuse, speculation and output constraints are disabled.

The left-padded arm encodes the entire rendered prompt and prepends enough pads
to make its total length a multiple of the concept size, as in the cache-hit
fixture. The current HTTP default preserves a trailing partial concept for
multi-concept prompts, so the diagnostic covers these two explicit packing
methods. The aligned arm calls `encode_aligned_prefix` and passes the returned
boundary to the engine. The runner verifies that both arms preserve every prompt
token other than their layout tokens. Both packed prompts must leave room for
the full generation budget and the engine's possible empty concepts.

A correct answer matches the expected final text exactly after trimming
surrounding whitespace and parsing reasoning and tool-call channels. A
completed unexpected tool call scores as wrong. An actual terminal token and
closed channels are required. A length cutoff, missing stop, open channel,
missing final answer, or generation failure is reported separately and blocks
the comparison criterion.

### Evidence

Copy the two output tables and the paired summary to the evidence record with
the tool's revision, training step, SHA-256 pins and printed controls. Include
the platform and the authorized training record reference when shareable. The
tables report outcomes for every case and the prompt, stable boundary and
emission lengths in tokens. Keep local paths and model text out of the record.

Each arm's denominator is all six cases. A gain is a completed wrong answer on
the left-padded arm and a correct answer on the aligned arm. A loss is the
reverse. The paired summary also counts both correct, both wrong and identical
normalized visible answers. Pairs with an incomplete arm contribute to the arm
denominators and incomplete counts. They are excluded from paired agreement and
gain/loss counts.

A complete run meets this fixed-set criterion when the aligned score equals or
exceeds the left-padded score and at least one arm has a correct answer. Two
zero scores are inconclusive. Keep the table for lower scores and incomplete
runs too. The result applies only to this checkpoint, CPU setup and six
prompts. It provides no estimate of deployment-wide quality or cache speed.
