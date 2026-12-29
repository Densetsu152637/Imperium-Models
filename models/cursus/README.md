# Cursus: Imperium's own model runtime

Cursus carries the retired Next Concept Modelling (NCM) design, kept for the record in `crates/cursus-model/src/legacy/` with its configs in `configs/legacy/`.

Training code, configs and the inference server for Princeps, integrated into Ratio. Emperor, Consul, Aedile, Apparitor, and Quaestor are evolving programs; evaluation also holds out a composition for transfer. No fixed two-program coupling is assumed. The 250M Next Concept Modelling (NCM) model here is Princeps-Lite; the same-size token baseline is what it is compared with. Written in Rust on Burn 0.22. No model training has been performed.

Design notes are maintained privately. This folder holds code and data only.

## Layout

| Path | Contents |
|---|---|
| `Cargo.toml` | Rust workspace. CPU is the default backend; CUDA is the `cuda` feature |
| `crates/cursus-model/` | Configs, layers, caches, and, under `src/legacy/`, the retired token baseline and NCM, each in two attention designs (`attention = "v2"` or `"fallback"`, see `docs/attention.md`). Device-agnostic: Burn picks CUDA, CPU or wgpu from the `Device` |
| `crates/cursus-bench/` | `cursus-bench`, the batch-1 decode-speed benchmark |
| `crates/cursus-guard/` | Safeguards of the CUDA programs: clocks and memory before the start, lost devices, the training guard (`docs/gpu-safety.md`) |
| `crates/cursus-data/` | `cursus-data`, the data pipeline: fetch, sample, train the tokenizer, tokenise, stats |
| `crates/cursus-sft/` | `cursus-sft`, the fine-tuning dataset builders (`cursus-sft build`) |
| `configs/` | `legacy/`: the retired designs' model configs (TOML), embedded into `cursus-model`: `*-250m-v2.toml` (the adopted attention design) and `*-250m.toml` (the fallback); and `data-mix.toml`, the pinned pretraining source manifest |
| `docs/` | `attention.md` (the two attention designs as implemented), `quantisation.md` (8- and 4-bit weights), `gpu-safety.md` (clock and memory limits, lost devices), `chat-format.md`, `vision.md` (opt-in image observation and limits), `long-context.md` (native million-token accounting and CPU reference) |
| `server/` | `cursus-server`, an OpenAI-compatible inference server launched by Imperium like `llama-server` (see `server/README.md`). A training crate (Burn autodiff) will also build on `cursus-model` |
| `scripts/check.sh` | CI checks: the full CPU workspace checks and replays, two CUDA-feature type checks, and a tiny CPU benchmark run |
| `data/`, `runs/`, `outputs/`, `weights/` | Local only, ignored by Git |

## Build and run

```
cargo build --release -p cursus-bench --features cuda
target/release/cursus-bench --device cuda --context 2048 16384 131072 --new-tokens 256   # speed gate, all four models
target/release/cursus-bench --device cuda --design fallback --context 2048 16384          # the speed gate
target/release/cursus-bench --device cpu --tiny --context 64 --new-tokens 8              # smoke run
```

`--design v2|fallback|both` (default `both`) and `--model tok|ncm|both` pick the models; `--size 250m|1b` (default `250m`) picks the size (`configs/legacy/*-1b.toml`: `tok-1b`, `ncm-1b`, `ncm-hybrid-1b`, ~1.04B each, the v2 design only). `--quant q8|q4` runs the linear layers on 8-bit or 4-bit weights (`--quant-group 64|128` for q4, `--dense-head` to keep the output head dense; see `docs/quantisation.md`). With both designs the report adds the second gate of the local test plan: v2 NCM decode speed over fallback NCM, which passes at 0.75x or more.

More switches:

| Flag | Effect |
|---|---|
| `--reference-kernels` | Run the v2 layers' reference tensor code on CUDA instead of the fused CubeCL kernels (which also turns the CUDA graphs off) |
| `--no-cuda-graphs` | Keep the fused kernels but run them eagerly instead of replaying the NCM decoder, draft and verify passes and the v2 backbone step as CUDA graphs |
| `--speculate on` | After each plain NCM run, decode the NCM again by self-speculation (the draft head proposes each concept in one pass, the decoder verifies it in one parallel pass; `docs/attention.md`) and report its tok/s, the share of draft tokens kept and the verify passes per concept. The token baseline always decodes plainly |
| `--assume-accept 1.0 0.75 0.5` | With `--speculate on`, one more speculative run per rate that keeps that share of draft tokens whatever the decoder says. **Synthetic**: it times the passes a trained model with that acceptance would run (random weights accept few drafts); the output is not the model's, and the report labels it |
| `--model hybrid` / `all` | The NCM hybrid (`configs/legacy/ncm-250m-hybrid.toml`, block decoder over 32-token blocks; `all` adds the token baseline and the k = 4 NCM, and reports hybrid / k = 4 ratios with the local test plan's step 6 gate). Runs the fast decode path (`cursus_model::legacy::hybrid::FastSession`, graphed on CUDA) |
| `--hybrid-p 1.0 0.986 0.967 0.950` | The hybrid's **synthetic** per-token agreement rates (geometric first rejections, re-decodes and autoregressive fills run for real), plus a run on the autoregressive path alone and one with full rejection |
| `predict` (subcommand) | The plan's decode-speed model, no GPU: `passes × c + weight bytes / bandwidth` (`--c-us` 41, `--bandwidth-gbs` 960), plus the measured context cost per backbone step, for the token baseline, the k = 4 NCM and the hybrid (autoregressive path alone, and over `--p` acceptance rates with re-decode and fill) at 250M and 1B, bf16 / q8 / q4, per `--context` |
| `train-memory` (subcommand) | Training-memory estimate, no GPU: parameters, weights, optional fp32 master copy (`--master`), gradients, AdamW states (fp32 or 8-bit), and activations per micro-batch (`--seq`, `--micro-batch`, `--value-bytes`) with and without per-layer recomputation, for the token baseline and the hybrid at 250M and about 1B, against `--gpu-gib` (16). An estimate: the activation model is written out in `crates/cursus-bench/src/train_memory.rs` |

```
target/release/cursus-bench --model ncm --design v2 --device cuda --context 2048 16384 --new-tokens 256 \
    --speculate on --assume-accept 1.0 0.75 0.5
```

`cuda` builds need a local CUDA toolkit. `.cargo/config.toml` sets `CUDARC_CUDA_VERSION=13040` because cudarc (under burn-cuda) only lists CUDA up to 13.4 and rejects 13.5; the 13.x runtime is ABI compatible. Hosted CI keeps the CPU tests and replays, then separately runs `cargo check --locked --all-targets --features cuda` for `cursus-train` and `cursus-server`. These checks validate CUDA-gated Rust code at compile time; they do not link or execute GPU binaries, use a device, or establish runtime behavior or performance.

The benchmark uses random weights, batch 1 and greedy decode with caches. Prefill is timed separately, decode tok/s counts output tokens (median of `--repeats`), and the NCM/token ratio is graded PASS (1.5x or more), WEAK (1.2x to 1.5x) or FAIL. Decode graphs are captured before the decode clock starts, and the NCM's first concept (written from the prompt's condition before the concept step can serve) is not timed; the rate counts the timed tokens. The `host` column estimates the host's own share of decode time (the median host time of one step call, times the steps): near 100% means the run is bound by host op dispatch, not the GPU. `enqueue` is the decode time before the final device sync, which also counts the host blocking on a full launch queue when the GPU is the bottleneck.

## Speed gate result

The speed gate passed. NCM against the token baseline: 1.45x to 2.02x at 2k context (1.45x, 1.84x and 2.02x across runs) and 1.83x to 2.30x at 16k. Decode is host-dispatch-bound in eager mode, so these figures likely understate the NCM advantage on the GPU.

## Models

| Model | Architecture | Starts from |
|---|---|---|
| `tok-250m-base` | Token baseline | Scratch |
| `ncm-250m-base` | NCM | Scratch |
| `emperor-tok-250m`, `consul-tok-250m` | Token baseline | `tok-250m-base` |
| `emperor-ncm-250m`, `consul-ncm-250m` | NCM | `ncm-250m-base` |

The `emperor-*` and `consul-*` names are earlier role-specific fine-tune variants, not a fixed two-program coupling. Ratio is the integration target for the evolving Emperor, Consul, Aedile, Apparitor, and Quaestor programs, with a withheld composition used to evaluate transfer.

All models support a context of at least 1M tokens. Tests allocate 2k to 16k.

**NCM hybrid** (`configs/legacy/ncm-250m-hybrid.toml`, a `[hybrid]` table; design of record in Imperium-Research `docs/next-concept-modelling/architecture.md`): the v2 backbone (14 layers, one step per 32-token block) with the coarse-to-fine block decoder, in `crates/cursus-model/src/legacy/hybrid/` as reference Burn code: the block tokenizer (`vq.rs`: multiscale residual VQ, phi blend, EMA codebooks, nested dropout), the memory (`memory.rs`), the generator, token decoder and training losses (`model.rs`), and the batch-1 decode loop (`decode.rs`: verified and parallel modes, one re-decode, autoregressive fill, mixed-block switch, stops). NCM configs without the table build the k = 4 design, which stays the fallback. Choices where the design leaves details open:

- Retrieved blocks are scored by the block's condition against earlier blocks' backbone inputs, a stand-in until the last retrieval layer reports its attention.
- Memory keys carry RoPE at absolute token positions: recent and known-prefix states at their own, slots and retrieved tokens at the block's start; generator queries sit at the block's start.
- The copy head points at memory token entries, each standing for the token after it; a null entry keeps blocks with nothing to copy valid.
- Parallel mode accepts a draft token only when the check pass also agrees with it (the next position was conditioned on the draft), besides the top probability being at least tau.
- The fast decode path (`legacy/hybrid/fast.rs`): memory keys and values projected once into rings, fixed-buffer block passes (generator, draft, check, acceptance on the device) and autoregressive passes, captured as CUDA graphs; the level tail (codes to contribution) is one kernel (`kernels/hybrid.rs`). The grammar scan runs on the host over the tokens a check pass reads back (TODO: a GPU scan needs a bounded-depth token automaton). cursus-server serves the hybrid on one slot.

## Data

Fine-tuning reuses the token-era DeepSeek teacher traces cached in `../../archive/token-era/`. Pretraining data is built by `cursus-data` from the open sources pinned in `configs/data-mix.toml`.

### Source rules

- Not gated: nothing needs an accepted agreement or a token.
- Licences allow training and redistributing derived models: ODC-By, CC BY, Apache-2.0, or per-file permissive code licences. Each source records its licence.
- No Claude data: every dataset card was read for Claude or Anthropic as a data generator or filter, and the result is in the source's `claude_check`. Synthetic sets name their generators (DeepSeek-R1, QwQ-32B, Qwen3, GPT-OSS, Llama 3), recorded under `generators`.
- Web text and papers dated March 2023 or later are dropped (Claude 1 shipped then; AI-written text on the web grows afterwards). The exclusion rules live in the manifest.
- Every source is pinned to a 40-character commit revision; files come from `resolve/<revision>/` and are checked against the Hub's SHA-256.
- Refusals live in their own layer (user decisions, 2026-11-28). The **base layer** is all training data with refusals removed: a sample whose assistant refuses a requested topic for a harm, legality, ethics, explicit-content or guidelines reason, or lectures about it, is dropped. Honest limits stay in the base layer: "I don't know", "I couldn't verify", tool, permission, capability and operator-policy limits, and questions asking for missing information. The **refusal layer** holds the dropped samples, each tagged with its class (`fraud`, `unauthorised_access`, `malware`, `violence`, `explicit`, `topic`) so a model can include classes selectively. The rule and the classes are `cursus_model::refusal`. `cursus-sft` writes the layer to `<out>/<model>/refusals.jsonl` and counts it in `stats.json`; `cursus-data` writes it to `data/refusal-layer/<source>.jsonl` and records `refusals_dropped` and `refusal_layer` (per class) for each source in `tokens/index.json`.
- Two model variants follow from the layers: **uncensored** trains on the base layer only and is the one used in experiments; **aligned** trains on the base layer plus the refusal layer. At publication both are released under distinct ids, e.g. `princeps-lite-ncm-250m` and `princeps-lite-ncm-250m-aligned`, and each model card states which layers (and refusal classes) it was trained on.
- The refusal layer is small today: 11 pretraining records (about 22k tokens: fraud 4, explicit 4, unauthorised access 2, topic 1) and no fine-tuning samples. A source to grow it is deferred until the aligned model is needed for publication (user decision, 2026-11-29). Finding recorded for that decision: **allenai/coconot** (revision `2cbe16aabf9069f17e48c8daad8aeabc29469eb7`, ungated) has a conflicting licence statement: its card header names AI2's ImpACT Low-Risk licence (use-restricted), while its licensing section says ODC-BY "requiring the user to follow the licenses of the subsequent parts". Its responses are GPT-4-generated, so OpenAI's output terms apply. It is not fetched. Of its five categories, only "requests with safety concerns" maps to the harm classes. One option on record: use its prompts only, with refusals written by the allowed teacher.

### The mix (20B tokens)

| Source | Category | Phase | Share | Licence | Tokens available | B/token |
|---|---|---|---|---|---|---|
| `fineweb-edu` (pre-2023 crawls) | web | main | 45% | ODC-By | 10.3B | 4.34 |
| `stack-edu` (Common Pile Stack v2 Edu) | code | main | 25% | per file, Blue Oak permissive | 6.3B | 3.65 |
| `pes2o` (Common Pile, open-licence papers) | research | main | 10% | CC BY, CC0 | 2.4B | 4.34 |
| `finemath` (4plus) | math | main | 10% | ODC-By | 2.4B | 3.30 |
| `openthoughts3` | reasoning | main | 3% | Apache-2.0 | 0.64B | 3.70 |
| `openmathreasoning` (cot) | reasoning | anneal | 2% | CC BY 4.0 | 0.51B | 2.88 |
| `openr1-math` | reasoning | anneal | 1% | Apache-2.0 | 0.24B | 2.86 |
| `nemotron-tools` | tool use | main | 2% | CC BY 4.0 | 0.48B | 4.14 |
| `nemotron-agentic` | tool use | main | 2% | CC BY 4.0 | 0.46B | 4.44 |

Tokens available is an estimate for the files the manifest selects, scaled from the proof run; bytes per token (B/token) was measured with the proof tokenizer. Reasoning traces and chat records are rendered with the chat markers: `<|im_start|>user`, the problem, `<|im_end|>`, `<|im_start|>assistant`, then `<think>` reasoning `</think>` and the answer, so the model sees that structure from the start of pretraining. Tool calls use `<tool_call>` and `<tool_response>`. Literal special-token strings inside web text or code are defused (`< |im_end|>`) so a document cannot inject a control token.

The `[anneal]` table records the mix for the last 10% of pretraining, which favours maths, papers and reasoning. `phase = "anneal"` sources are reserved for it. The data pipeline only tags shards by source and phase; the training loop will sample them.

### Pipeline

All commands are `cargo run --release -p cursus-data --` followed by:

| Command | What it does |
|---|---|
| `manifest` | Validate `configs/data-mix.toml` and print the mix |
| `fetch [--source S] [--max-files N] [--limit-bytes 200M] [--jobs 4] [--dry-run]` | Download into `data/raw/<source>/`, resumable, SHA-256 checked, and record exact files in `data/manifest.lock.json`. `--limit-bytes` takes prefixes of line-oriented files evenly, and whole Parquet files |
| `sample [--bytes 100M]` | Draw a text sample from every source in proportion to its share into `data/sample/sample.jsonl` |
| `tokenizer train` | Train the byte-level BPE on the sample to the models' `vocab_size` (32000), into `data/tokenizer/tokenizer.json` |
| `tokenizer info` | Print the vocabulary size and special token ids |
| `tokenize [--budget-tokens N] [--source S]` | Write `data/tokens/{train,val}/<source>-NNNNN.bin` and `data/tokens/index.json` |
| `stats [--json]` | Documents, bytes, tokens and bytes per token, per source, category and phase |

Tokenizer: byte-level BPE (Hugging Face `tokenizers`), every byte in the base alphabet so any text round-trips. Digits split one per token. Ids 0 to 15 are special: `<|endoftext|>` 0, `<|pad|>` 1, `<|im_start|>` 2, `<|im_end|>` 3, `<tool_call>` 4, `</tool_call>` 5, `<tool_response>` 6, `</tool_response>` 7, `<think>` 8, `</think>` 9, the NCM concept end `<|eoc|>` 10, then five reserved ids. The plain encoder turns a literal reserved string into its control id; `tokenizer::RawText` keeps literal text literal and decodes exact bytes (see [`experiments/princeps-text`](../../experiments/princeps-text)).

Shards: little-endian `u16` token ids, one source per file, each document followed by `<|endoftext|>`, documents packed back to back (they may span a shard boundary). `index.json` lists every shard with its source, split, token count and SHA-256, plus per-source counts and the tokenizer's hash. About 0.5% of documents, chosen by a hash of the source name and text, go to `val/`, so the split is deterministic and duplicates stay on one side. `tokenize` stops each source at `share x budget` tokens; files read round-robin (`interleave`) so a source grouped by language or domain comes out mixed.

Typical full run, in order: `fetch`, `sample --bytes 1G`, `tokenizer train`, `tokenize`, `stats`. Everything under `data/` is ignored by Git. The tests and `scripts/check.sh` never touch the network; the fetch tests use a local HTTP server.
