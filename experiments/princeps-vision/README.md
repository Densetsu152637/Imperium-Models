# Princeps matched visual routes

The [Rust interface](../../models/cursus/crates/cursus-model/src/vision/mod.rs) exercises a native
multimodal checkpoint and a local encoder with a separately approved learned adapter. Each route
has a text control using its exact checkpoint and tokenizer. The image path projects pixels into
feature rows. The existing dense Princeps decoder reads those rows in its usual causal sequence.

## Admission and registration

Supply independent owner approvals for the exact manifest bytes and each component's serialized
source declaration. The manifest binds the rights, revision, provenance, teacher and benchmark
exposure, byte size and SHA-256 of each component. It also binds the model, native tokenizer,
preprocessing and position limits. Give `admit` a bounded reader with an explicit allowlist of
local files keyed by artifact role. All grants are verified before the reader is called, and all
opened bytes are verified before constructing the runtime. A missing source stays unavailable.
Substituted bytes, unreviewed rights, known distillation, invented teacher-free claims and
stage mismatches are refused.

Version one implements scoped initialized correctness bundles. The checkpoint is a Cursus Loop
F32 safetensors file with its independent native version and full model configuration in the
header. Admission checks the stored logical depth, RoPE and other parameters, then verifies the
complete tied tensor inventory, shapes, dtypes and contiguous byte ranges before restoring the
model. The restricted literal fixture tokenizer has 256 byte IDs and three reserved BOS, EOS and
pad IDs. Its separate version and inventory must match the approval, and reserved IDs stay out of
active text positions. Compatible genuine pretrained formats need an eligible loader and approval.
Version one reports those unsupported arms as unavailable.

The native tower projects directly into the residual width. The adapted route projects into the
encoder width and applies a separate learned projection. Both projection files contain row-major
little-endian F32 coefficients. `AdmittedRoute::visual_parameters()` reports their parameter
counts. All components are frozen during evaluation. Version one accepts canonical top-left RGB8
at the registered dimensions, scales bytes by 1/255 and emits nonoverlapping square patches in
row-major order. The image slots occupy a fixed interval at absolute positions under the decoder's
causal window. An immutable cache binds the admitted route, exact image bytes, request ID,
ordered positions and batch instance.

Open a `RegisteredRoute` from each independently approved manifest before opening any artifact.
Create one `Comparison` for the sealed panel partition, with distinct route identities, common
preprocessing and fixed host/device capacities for one PC. Use `run_matched_arm` to keep one
route resident at a time on that machine. The four-arm convenience runner also checks the
combined static footprint when both routes are resident. Use the same route registration for
each control and record the predeclared counterbalanced order.

The driver verifies the sealed task bytes, runs each arm with fresh state, and issues an immutable
receipt binding the comparison, case, arm, served identity, outcome and local timing. Compare
external total elapsed time, extraction time, visual positions, fixed limits, observed host and
device peaks and charged cost through `score`. Submit synthetic resource fields as
`MeterBasis::SyntheticFixture` for correctness controls. Fixture meters never count as observed
receipts. Static allocation estimates guide admission, and the independently observed peaks of
the whole selected route establish whether that run fits. Include load, failures, retries and
other charged work in the external time and cost.

## Sealed synthetic panel

[panel-synthetic-v1.json](panel-synthetic-v1.json) pins task, prompt, canonical image and equivalent
text hashes, separate judgement hashes, source ancestry and perturbation strata. Its LF SHA-256
is `cc12d4c8d7913adfa0122cb3cdd78e067aa1e2d71b778a87653d61d6cb4e7278`. [probes-synthetic-v1.json](probes-synthetic-v1.json) contains
original two-pixel RGB grids and independent judgement fixtures. The fixture assets and
annotations are dedicated under [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The inspection and transfer families inspect the left region and report the visible sites. Both
cover positive, answer-changing and answer-preserving swaps, unrelated changes, occlusion,
ambiguous and blank cases, contradiction, sham, no-image and unseen composition. Their text
controls use the values of both positioned RGB regions in the same left-to-right order. The
absence marker represents missing pixels. The text supplies observations without the adjudicated
answer. The prompt keeps the same prior color cue in each paired comparison. The contradicting
image and equivalent text present a different actual color from that cue. Gray is uncertain
and dark blank pixels supply no visible color claims in these synthetic tasks.

The independent panel seal requires every final family and perturbation and exactly one positive
baseline for each observed change pair. Its fingerprints cover exact image, prompt, equivalent
text and judgement bytes, task bundles and declared transform ancestry. An approved source
repackaged under a new name retains its held-out overlap. All five Ratio workflows and their
derivatives are evaluation-only. Metadata screening can refuse a candidate before artifact access.
Keep judgement bytes outside model requests and supply them only to the scorer.

The scorer retains every planned arm, including unavailable, denied, incompatible, failed and
timed-out cells. It reports attempted annotations separately from the completed subset, with
one-to-one region overlap, unsupported claims, abstention, task accuracy, warranted corrections,
harmful flips, text regressions and costs. Observed coverage and PC fit are reported separately.
An authored fixture replay establishes metric behavior. A trained comparison and any selection
require a separately authorized held-out panel with registered support, protected floors, benefit
and common-case cost-per-success thresholds. Retired label-only runs supply historical context.

## Verification

`models/cursus/scripts/check.sh` selects the Rust CPU fixtures through
`cargo test --workspace --locked`. They exercise both drivers and every sealed variant, using
independent positional and text readouts. Planted controls cover native headers, depth and RoPE,
tokenizer IDs, local read order, role substitutions, positions and caches, sealed bytes and
derivatives, missing family support, machine and receipt mismatches, failed annotated cells, and
unsupported claims. No UI behavior changes.
