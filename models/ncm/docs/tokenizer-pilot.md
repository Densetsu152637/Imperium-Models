# Tokenizer pilot (`ncm-train tokenizer-pilot`, local test plan step 7)

Trains the block VQ-VAE (`ncm-model` `hybrid/vq.rs`) at stage 3a's shape on 32-token blocks cut
from the stage 2 shards the way the hybrid sees them, reports how well it reconstructs, and
freezes it for the hybrid-joint kind. Code: `crates/ncm-train/src/tokpilot/`.

```text
ncm-train tokenizer-pilot --config pilot.toml [--seed N] [--out-dir DIR]
```

## Run file (`PilotConfig`)

`out_dir`, `seed`, `dtype` (`f32` default; `bf16` also rounds the EMA statistics), the model
(`arch` inline or `arch_file`, a `model = "ncm"` config with `[hybrid]`; only the tokenizer's
part is used, e.g. `configs/ncm-250m-hybrid.toml`), `[data]` (as the main driver; `seq` must be a
multiple of the block, default 512), `[batch] sequences` (sequences per step, each `seq / 32`
blocks), `[optim]` (AdamW, no weight decay by default, norm clip 1), `[schedule]` (WSD, peak
1e-3), `[budget]` (tokens or GPU seconds), `[log]` (`log_every`, `eval_every`, `eval_windows`,
`eval_slices`, default `overall`, `code`, `json`).

Step 7's run is `[budget] tokens = 200_000_000` on the real shards, with held-out slices large
enough that codebook use reads on thousands of blocks (set `[data.heldout]` slice `windows`: the
default 64 / 32 / 32 windows give 1,024 / 512 / 512 blocks of 512-token windows, too few to fill
4,096 entries at the coarse levels).

## What it does

Per step: `sequences` training windows, the first `seq` tokens of each cut into blocks from the
window's start; nested-dropout cut-offs (`sample_keep`, probability `hybrid.nested_dropout`);
`BlockTokenizer::forward_train` and `tokenizer_loss` (token cross-entropy plus the quantiser
terms); an AdamW step on the encoder embedding, positions, phi convolutions, decoder and the
shared token embedding; then the EMA update of the codebooks (`Ema::update`, `with_codebooks`).
The codebooks take no gradient.

## Outputs (`out_dir`)

- `tokenizer.safetensors`: the frozen export, `save_weights` of `PilotModel` with the
  architecture in the header. Tensors: `tokenizer.*` (the encoder embedding and positions, the
  codebooks, phi, the decoder) and `emb.weight` (the shared token embedding the decoder head
  projects onto). Load with `tokpilot::load_pilot(path, device, dtype)`, which returns the
  `PilotModel` (`tokenizer()`, `embedding()`) and its config.
- `report.json`: per slice, over every window of the slice: `token_accuracy` (decoder argmax from
  all eight levels' codes equals the original token), `exact_block_rate` (all 32 tokens), and per
  level `used`/`entries`, `use_fraction` and `perplexity_fraction` (`exp(entropy)` over entries).
- `metrics.jsonl`: `start`, `step` (loss, quantiser loss, train token accuracy), `eval`, `end`.
- `config.json`: the run file as parsed.

## Test

`cargo test -p ncm-train --features cuda,train --test tokenizer_cuda -- --nocapture`: a short run
(about 1.5M tokens, 4 sequences of 512) reports all metrics on `overall`, `code` and `json`,
reaches at least 0.25 token accuracy (a regression guard, not step 7's 0.90 pass mark), and the
export reloads with identical codes and reconstructed latents, decoder logits within 1e-3 of the
row scale, and the same token wherever the top-2 logit margin is clear (near-ties flip on float
noise and are skipped). The 10M-token run is the same body behind `#[ignore]` (`-- --ignored`): it
reached 0.668 token accuracy, so its floor is 0.60. Real shards from `NCM_TOKENS_DIR` when
present, else synthetic ones. Under the hardware lock (gpu).

## Limits

- No resume: the pilot is one short run. A crashed run restarts.
- The slice named `json` is the proxy the main driver defines (`nemotron-tools`).
- Dead entries are revived (`[revive] every`, `below`; `Ema::revive`): plain EMA codebooks
  collapse early (a 1M-token run used 216 of 4,096 finest-level entries and stayed near 25%
  token accuracy). Revival is not in the paper's recipe; `revive.every = 0` turns it off.
- Defaults: 4 sequences per step, `[revive] every = 5, below = 0.05`; the arch overrides the
  tuned recipe needs (`ema_decay = 0.95`, `nested_dropout = 0.25`) are set in the test config and
  belong in a step 7 run file's `arch`. See the probes below for the 10M-token result (0.668, not
  yet 0.90).
- CPU test: `cargo test -p ncm-train --test tokpilot_cpu` (tiny model, whole pipeline).

## Tuning probes (2026-12-09, RTX 5080 at stock clocks, f32, real shards, guard clean on every run)

All runs: 250M-hybrid tokenizer shape, 512-token sequences, WSD at the given peak, overall
held-out token accuracy on 256 windows (4,096 blocks). `ema` and `nd` are the arch's
`ema_decay` and `nested_dropout`; `revive` is `every/below`. Peak VRAM from the guard's log.

| Run | Seqs/step | lr | ema | nd | revive | Tokens | Overall | Code | JSON | tok/s | VRAM MiB |
| --- | --------- | -- | --- | -- | ------ | ------ | ------- | ---- | ---- | ----- | -------- |
| p0 | 8 | 1e-3 | 0.99 | 0.5 | 10/0.01 | 2M | 0.316 | 0.221 | 0.324 | 38.7k | 6,406 |
| p1 | 2 | 1e-3 | 0.99 | 0.5 | 10/0.01 | 2M | 0.489 | 0.422 | 0.490 | 12.5k | 4,357 |
| p2 | 8 | 3e-3 | 0.99 | 0.5 | 10/0.01 | 2M | 0.277 | 0.193 | 0.281 | 48.7k | 4,731 |
| p3 | 8 | 1e-3 | 0.99 | 0.5 | 5/0.05 | 2M | 0.343 | 0.250 | 0.358 | 48.5k | 4,726 |
| p4 | 4 | 1e-3 | 0.95 | 0.5 | 5/0.05 | 2M | 0.582 | 0.526 | 0.599 | 39.6k | 3,364 |
| p5 | 4 | 1e-3 | 0.95 | 0.25 | 5/0.05 | 2M | 0.622 | 0.568 | 0.646 | 39.8k | 3,364 |
| p6 | 4 | 1e-3 | 0.95 | 0.25 | 5/0.05 | 10M | stopped | | | 3.5k late | 3,608 |
| p7 | 4 | 1e-3 | 0.95 | 0.25 | 5/0.05 | 10M | 0.668 | 0.622 | 0.709 | 42.2k | 3,241 |

Findings:

- Learning is step-limited at this size: more, smaller steps beat larger ones per token
  (p1 against p0), and a faster codebook EMA (0.95) is the biggest single gain (p3 to p4, with
  a smaller batch). A higher peak lr hurts (p2). Less nested dropout helps a little (p5), and
  stays a deviation from the design's 0.5.
- p6 exposed a leak: the EMA statistics were never detached from the autodiff graph, so each
  step was slower than the last (42k tok/s at step 600, 3.5k at step 2800), and the run was
  stopped at the timeout. `Ema::update` and `Ema::revive` now detach their state; the CPU
  diagnostic `step_time_stays_flat_over_a_long_run` (`--ignored`) went from 0.5 s to 7.7 s per
  250 steps to a flat 0.43 s. p7 ran at 42k tok/s throughout.
- The 10M-token run (p7) reaches 0.668 and does not meet 0.90. Its training accuracy sat at
  0.5 to 0.6 from step 850 to 4,883 (loss flat near 4.3), so a larger budget at this recipe is
  not the lever: the run plateaued, it was not still improving. Codebook use at the finest level
  is 4,018 of 4,096 overall (3,280 on code), so collapse is not the limit either. Untried
  levers: a lower peak lr or a longer decay phase (the stable phase was constant 1e-3 to 80%),
  commitment weight, a learned-rate encoder, 384 latent width (the plan's fallback), and an
  encoder block (the plan's note for below 99%). The probe budget of 8 GPU runs is spent.

## Why p7 stops at 0.67 (diagnostic, 2026-12-09)

`cargo test -p ncm-train --features cuda,train --test tokenizer_cuda diag_accuracy_by_level -- --ignored --nocapture`
with `NCM_DIAG_EXPORT` pointing at an export reports, on 512 held-out blocks, the decoder's token
accuracy from the unquantised latents and after each quantiser level, with the relative residual
`||z - ẑ_k|| / ||z||`. On p7's export (10M tokens):

| After | Overall acc | Residual | Code acc | Residual |
| ----- | ----------- | -------- | -------- | -------- |
| level 0 (ℓ = 1) | 0.071 | 0.984 | 0.061 | 0.980 |
| level 3 (ℓ = 8) | 0.221 | 0.903 | 0.182 | 0.904 |
| level 5 (ℓ = 16) | 0.416 | 0.750 | 0.363 | 0.762 |
| level 6 (ℓ = 24) | 0.497 | 0.680 | 0.443 | 0.692 |
| level 7 (ℓ = 32) | 0.666 | 0.322 | 0.617 | 0.353 |
| unquantised `z` | 0.768 | 0 | 0.720 | 0 |

Findings:

- **The decoder is the first ceiling.** Fed the encoder's exact latents (no quantisation at
  all) it reconstructs only 77% of tokens (72% on code). With `z = emb(token) + pos` the decoder
  must learn a 32,000-way map from the encoder embedding back to the shared token embedding, and
  after 10M tokens (about 300 occurrences per vocabulary entry on average, far fewer for most) it
  has not seen most tokens often enough to learn theirs. This is a training-budget limit: the
  design's pilot budget is 200M tokens (plan step 7) and the paper's tokenizer saw about 6.8B
  token positions; p7 ran 10M, 5% of the pilot budget.
- **The quantiser costs about 10 more points, and its coarse levels carry little.** The first
  seven levels (ℓ up to 24) leave 68% of the latent's norm, so almost all information rides on
  the finest level, one 4,096-entry code (12 bits) per token for a 32,000-token vocabulary
  (15 bits). Area-pooled averages of un-contextualised token embeddings cancel out, so the
  coarse-to-fine structure only pays once the embedding has learned a geometry that sums well
  across scales, which again needs far more tokens.
- **"Plateau" is not settled.** p7's training loss was flat from step 850 at the stable
  learning rate of 1e-3 with a fast codebook EMA (0.95); both keep the latents and codebooks
  moving and can hold the loss on a noise floor. The decay phase only covered the last 20%.

What to run next (GPU, after the weekly reset), in order:

1. The pilot's own budget: 200M tokens at p7's recipe (about 80 minutes at 42k tok/s), with
   the EMA decay annealed from 0.95 to 0.99 over the run and a longer decay phase. Track the
   unquantised accuracy and the per-level residuals with the diagnostic every 25M tokens. If the
   unquantised accuracy climbs towards 99% and the residual falls, the design holds and the gap
   was budget.
2. If the unquantised accuracy stalls below about 95%: the decoder is too small for the map
   (one bidirectional block); add a second block or widen its MLP.
3. If the unquantised accuracy is high but the level-7 residual stays above about 0.2: latent
   384 (the plan's fallback) or an encoder block (the plan's other fallback), which gives the
   coarse levels smoother, contextual latents to quantise.

## The 200M-token run (2026-12-09)

p7's recipe at the pilot's planned budget: `ncm-train tokenizer-pilot`, 200,001,536 tokens in 4,817 s
(97,657 steps, 42k tok/s throughout, 5.2 GB VRAM peak, guard clean: no TRIP, memory clock 15,001
MHz, graphics at most 2,947 MHz). 4 sequences of 512, peak lr 1e-3, WSD with a 35% decay phase
(floor 0.1), revival 5/0.05, nested dropout 0.25, EMA decay annealed 0.95 to 0.99 linearly over the
run (`[ema] decay_start`, `decay_end`), held-out slices 256/128/128 windows, an eval and an export
(`tokenizer-<N>M.safetensors`, `[log] export_every`) every 25M tokens. New in code: the EMA anneal,
`[log] export_every`, and `ncm-train tokenizer-diag --config pilot.toml --export FILE` (the
per-level diagnostic as a CLI; `tokpilot::diag::level_table`).

Held-out token accuracy (first 32 windows per slice at each checkpoint) and the final
report (all windows):

| Tokens | Overall | Code | JSON | Exact blocks (overall) |
| ------ | ------- | ---- | ---- | ---------------------- |
| 25M | 0.670 | 0.623 | 0.718 | 0.0000 |
| 50M | 0.701 | 0.649 | 0.750 | 0.0000 |
| 75M | 0.722 | 0.665 | 0.774 | 0.0020 |
| 100M | 0.742 | 0.691 | 0.790 | 0.0000 |
| 125M | 0.753 | 0.706 | 0.803 | 0.0000 |
| 150M | 0.764 | 0.716 | 0.808 | 0.0020 |
| 175M | 0.774 | 0.732 | 0.817 | 0.0039 |
| 200M | 0.783 | 0.741 | 0.828 | 0.0039 |

Final report over all windows:

| Slice | Token accuracy | Exact-block rate | Codebook entries used per level (of 4,096) |
| ----- | -------------- | ---------------- | ------------------------------------------ |
| code | 0.7491 | 0.0063 | 394 / 694 / 1196 / 2049 / 2699 / 3002 / 3201 / 3394 |
| json | 0.8368 | 0.0317 | 323 / 603 / 1223 / 2155 / 2888 / 3272 / 3467 / 3593 |
| overall | 0.7929 | 0.0088 | 660 / 1008 / 1673 / 2820 / 3481 / 3893 / 3988 / 4075 |

Per-level diagnostic (32 windows, 512 blocks; each cell is accuracy / residual `||z - zhat_k|| / ||z||`):

| Export, slice | Unquantised | Level 0 | Level 3 | Level 5 | Level 6 | Level 7 |
| ------------- | ----------- | ------- | ------- | ------- | ------- | ------- |
| 25M overall | 0.758 / 0.000 | 0.065 / 0.985 | 0.230 / 0.908 | 0.443 / 0.752 | 0.529 / 0.683 | 0.671 / 0.347 |
| 25M code | 0.705 / 0.000 | 0.057 / 0.983 | 0.195 / 0.910 | 0.395 / 0.762 | 0.469 / 0.694 | 0.623 / 0.374 |
| 100M overall | 0.805 / 0.000 | 0.057 / 0.976 | 0.237 / 0.900 | 0.493 / 0.744 | 0.585 / 0.681 | 0.741 / 0.390 |
| 100M code | 0.758 / 0.000 | 0.055 / 0.971 | 0.204 / 0.898 | 0.438 / 0.752 | 0.519 / 0.690 | 0.692 / 0.411 |
| 200M overall | 0.838 / 0.000 | 0.060 / 0.969 | 0.251 / 0.891 | 0.527 / 0.733 | 0.630 / 0.670 | 0.784 / 0.387 |
| 200M code | 0.793 / 0.000 | 0.057 / 0.963 | 0.225 / 0.887 | 0.479 / 0.738 | 0.574 / 0.677 | 0.740 / 0.404 |

Findings:

- **200M tokens do not reach 0.90**: overall 0.793, code 0.749, JSON 0.837 over the whole
  held-out slices (0.783 on the checkpoint windows). Accuracy rises about 3 points per doubling
  of the budget (0.670 at 25M, 0.743 at 100M, 0.783 at 200M) and is not close to flattening, but
  the log-linear rate puts 0.90 well beyond the pilot's budget.
- **The unquantised accuracy is 0.84 and is not the main limit.** It climbs 0.758, 0.805, 0.838 over
  the run, below the 0.95 mark. But the decoder only ever sees straight-through quantised
  reconstructions in training, never exact latents, so this row measures a decoder run off its
  training distribution, not its capacity.
- **The level-7 residual does not fall**: 0.35 at 25M, 0.39 at 100M, 0.39 at 200M (0.38 to 0.41 on
  code), above the 0.2 mark and slightly rising; levels 0 to 5 leave 0.73 to 0.97 of the latent
  at every checkpoint. The coarse levels carry almost nothing and the finest level carries it all.
- **The latents grow.** The logged quantiser loss rose from 0.001 at the start to 3.3 at step 9,800,
  12 by step 50,000 and 13 at the end (the total loss from 5.7 to 15.8 with train accuracy flat at
  about 0.65): the encoder inflates the latent scale (the shared embedding is unconstrained and the
  token loss rewards separating tokens), and the MSE terms scale with it. A latent whose norm keeps
  growing is harder to quantise coarsely, which fits the flat level-7 residual and a loss that
  does not fall. Revival, the EMA anneal and a longer decay did not change it.
- Codebook use at the finest level: 4,075 of 4,096 overall (3,394 on code); coarse levels use fewer
  entries because they have few positions, and use is not the limit.

Recommendation: the budget was not the gap by itself. The diagnostic's own rule sends this to the
latent: the unquantised accuracy stalls below 0.95 and the level-7 residual stays above 0.2, so
the plan's two fallbacks apply (latent 384 and an encoder block); but first fix the scale. Try, in
this order, each at 25M tokens against this run's 0.670: normalise the encoder latents (an RMSNorm
on `z`, or a weight decay or norm penalty on the encoder embedding) so the quantiser loss stays
near its starting scale; then train the decoder on exact `z` for part of each batch (so the
unquantised row is meaningful); then latent 384 or an encoder block. The pilot's own 200M budget
should only be spent again on the recipe that wins that 25M comparison.
