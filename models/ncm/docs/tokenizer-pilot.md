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

`cargo test -p ncm-train --features cuda,train --test tokenizer_cuda -- --nocapture`: a 10M-token
run reports all metrics on `overall`, `code` and `json`, reaches at least 90% token accuracy, and
the export reloads with bit-identical codes, reconstructed latents and tokens. Real shards from
`NCM_TOKENS_DIR` when present, else synthetic ones. Under the hardware lock (gpu).

## Limits

- No resume: the pilot is one short run. A crashed run restarts.
- The slice named `json` is the proxy the main driver defines (`nemotron-tools`).
- Dead entries are revived (`[revive] every`, `below`; `Ema::revive`): plain EMA codebooks
  collapse early (a 1M-token run used 216 of 4,096 finest-level entries and stayed near 25%
  token accuracy). Revival is not in the paper's recipe; `revive.every = 0` turns it off.
- Memory: a step of 8 sequences of 512 tokens (128 blocks) failed to allocate 8.4 GB on the
  16 GB card (about 1 GB per sequence in one buffer, 16x the logits' size; not traced), so the
  GPU smoke test defaults to 4 sequences per step. A non-finite loss now stops the run.
- Not yet shown on the GPU: the 10M-token run reaching 90% (a 4M-token run with revival was at
  34% train accuracy at step 1,620 of 1,953 when it died; see the report).
- CPU test: `cargo test -p ncm-train --test tokpilot_cpu` (tiny model, whole pipeline).
