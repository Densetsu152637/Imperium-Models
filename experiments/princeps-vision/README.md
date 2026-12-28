# Princeps matched visual routes

The Rust API is [cursus_model::vision](../../models/cursus/crates/cursus-model/src/vision/mod.rs).
It compares a compatible native multimodal bundle and a local encoder with a separately
approved learned adapter. Each route has a text control using exactly the same Princeps
checkpoint and tokenizer as that route's image arm. The local extractor emits feature rows.
The dense Princeps decoder consumes those rows at declared positions with its usual causal
mask and reads out every answer. Both routes have synthetic CPU fixtures.

## Local admission

Supply an independently reviewed SHA-256 for the exact route manifest and for each component's
serde JSON declaration. The manifest binds the source revision, rights, provenance, teacher and
benchmark exposure, exact size and SHA-256 for each payload, preprocessing, layout, and checkpoint
configuration. Select the approved stage and a single-PC host admission ceiling. The local reader
receives an artifact role and exact approved size. Give it an explicit allowlist of local files keyed
by those roles and enforce the size while reading. Missing artifacts produce unavailable cells.
Ineligible declarations, unauthorized stages, or substituted bytes are denied.

Route version 1 accepts dense Cursus Loop safetensors and the corresponding version-one byte
tokenizer descriptor. Its native image tower projects pixels directly into the residual width.
The adapter route first projects to the encoder width, then uses a separate learned projection
to reach residual width. Both projection files contain row-major little-endian f32 coefficients,
one output row at a time. Record visual parameter counts with
`AdmittedRoute::visual_parameters()`. All components are frozen during evaluation.

Version one expects orientation-normalized RGB8 at the exact admitted width and height. Pixels
are scaled by 1/255. There is one feature row per square patch in row-major order. Contiguous
image rows enter the sequence at the pinned index, with absolute positions and the decoder's
configured causal window. The CPU fixture uses a two-pixel raster and one pixel per patch. A
route with different weights, tokenizer, pipeline, preprocessing or layout needs new pins and
a fresh request scope. Cache rows are immutable and additionally bind the image digest,
ordered slots, request ID and batch instance. Text-only runs allocate no visual cache.

The admission estimate accounts for artifact buffers, resident weights, visual features, and
decoder work at the admitted shape and batch bounds. Use `run_matched_arm` to evaluate one
resident route at a time on the same PC and supply the same preapproved preprocessing to every
arm. The caller records observed total load and processing time, extraction time, peak host
and device memory, image-token counts, device limits, and cost under the frozen accounting
schedule. Route estimates, synthetic metering, and independent observed measurements answer
different questions. Fit requires the observed peaks of the whole selected route to clear
the machine's limits.

## Synthetic sealed panel

[panel-synthetic-v1.json](panel-synthetic-v1.json) pins the tasks, prompt segments, image and
equivalent-text bytes, judgement hashes, perturbation strata, and source ancestry. Its LF
SHA-256 is `a523e39540d260de9493b688300517efc94f76b403e51c47b2f6b0cccc72adc2`.
[probes-synthetic-v1.json](probes-synthetic-v1.json) contains the original synthetic RGB grids
and independent adjudication fixtures. Those fixture assets and annotations are dedicated
under [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/).

Both families locate and inspect the first colored region. The transfer family reverses the
base colors and includes an unseen composition. Matched swaps change or retain the answer
as the evidence warrants, unrelated changes affect the second pixel, occlusion removes
first-region evidence, and contradictions defy the anticipated baseline. Ambiguous gray
and blank grids exercise abstention. Sham images have a neutral first region. The no-image
text-regression control returns the sealed text result. A and B are fixed prompt markers for
the CPU fixture. R, G and B in the equivalent text encode the adjudicated color, T encodes
the stable text-only decision, and empty evidence represents abstention. See each probe's
frozen judgement for the expected answer and independent source-pixel annotations.

For an authorized comparison, a panel owner freezes a separate undisclosed final manifest
before execution. Supply independently approved difficulty, paired order, support, fit and
cost limits. Keep the sealed judgement outside the model request and join it only during
adjudication. Execute each case against the four registered arms and retain missing,
incompatible, failed, and timed-out cells in the attempted denominator. Report case family,
perturbation, served identity, paired support, and resource accounting with localization,
unsupported claims, abstention, task accuracy, warranted corrections, harmful flips, and
text regression. The Rust scorer checks cells and computes fixture metrics. Route selection
requires the registered benefit, protected floors, adequate support, single-PC fit and the
matched cost-per-success rule.

All five Ratio workflows and their derivatives are evaluation-only. The panel lineage
screen checks candidate metadata against an independent approval before artifact access.
Separate authorization, inputs and measurements are required for any trained comparison
or capable-rival conclusion. Retired label-only runs supply historical context.

## Verification

`models/cursus/scripts/check.sh` discovers the Rust CPU unit tests through
`cargo test --workspace --locked`. The fixtures cover causal feature insertion, swaps, blank
images, preserved text inference, batch and cache isolation, ordinal and position bounds,
denied metadata before reader calls, byte substitutions, missing artifacts, sealed ancestry,
all five Ratio holds, measured-field coverage, and independent label and answer scoring.
