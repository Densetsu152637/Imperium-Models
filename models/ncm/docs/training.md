# Training driver (`ncm-train`)

`crates/ncm-train` trains the test arms of the local test plan (steps 7 and 8, arms 8e-8j) from
the stage 2 shards. This page is the layout and the extension points; the plan is
`docs/next-concept-modelling/test-arms-implementation.md` in Imperium-Research.

```text
ncm-train run --config run.toml [--resume] [--mode NAME] [--seed N] [--out-dir DIR]
              [--stop-after-tokens N]
ncm-train kinds                       # kinds and their modes
ncm-train slices --config run.toml    # the held-out slices a run file defines
```

## Run file

One TOML file per run (`RunConfig`, `src/config.rs` has a worked example in its header):
`kind`, `seed`, `out_dir`, the model (`[arch]` inline or `arch_file`), `[data]` (`dir`, `seq`,
`phase`, `weights`, `[data.heldout]`), `[optim]` (AdamW), `[schedule]` (WSD), `[batch]`
(`micro_batch`, `accum`), `[precision]` (`dtype` bf16 or f32, `checkpointing`), `[budget]`
(exactly one of `tokens` or `seconds`), `[mode]` (`name`, `[mode.params]`) and `[log]`.

## Layout

| Module | Role |
| ------ | ---- |
| `data` | `Corpus` (shards, windows, the training stream), `HeldOut` (named slices), `testing` (synthetic shards) |
| `schedule` | `Wsd`, `Schedule` (restartable), `Budget`, `Clock` |
| `kind`, `kinds/` | `TrainKind` trait; `kinds/tok.rs` is the token baseline |
| `mode` | `TrainMode` trait, `Batch`, `ModeCx`, `PhaseAction`, `ModeRegistry`, `NoopMode` |
| `modes/` | the arms' modes, one module each; `modes/mod.rs` registers them per kind |
| `checkpoint` | `HostCheckpoint` (host-memory capture, directory write and read, apply) and `RunState` |
| `trainer` | `Trainer<K>`: the loop, evaluation, checkpoints |
| `registry` | `KINDS`: name to kind, and `run` |
| `metrics` | JSONL writer |

## Data and held-out slices

A window is `seq + 1` tokens of one shard (input `seq`, targets shifted by one); windows tile a
shard without overlap. Training sequence `i` is a pure function of the data seed and `i`
(`Corpus::train_window`): source by weight, then a uniform window of that source's `train/`
shards. The data cursor is the count of sequences consumed, so resume replays the stream. Only
`phase = "main"` sources are drawn (set `data.phase = "anneal"` for the anneal phase and give
`data.weights`).

Held-out windows come only from the `val/` shards the stage 2 build cut by document, so they
share no document with training. `HeldOut::build(&corpus, &cfg.data.heldout)` draws a fixed
number of windows per slice by a seeded draw without replacement, slice after slice, so slices
are pairwise disjoint. The seed is `data.heldout.seed`, not the run's seed: every arm and every
seed is scored on the same windows. Default slices (sources they draw from, windows):
`overall` (all, 64), `code` (stack-edu, 32), `json` (nemotron-tools, 32), `tool_call`
(nemotron-tools, nemotron-agentic, 32), `prose` (fineweb-edu, pes2o, 32). `json` is a proxy:
no content test selects JSON documents yet.

```rust
let corpus = Corpus::open(&cfg.data)?;
let held = HeldOut::build(&corpus, &cfg.data.heldout);
let code = held.slice("code").unwrap();            // Slice { name, windows: Vec<WindowRef> }
let rows: Vec<Vec<u16>> = corpus.read_windows(&code.windows)?;   // each seq + 1 tokens
```

## Kinds

| Kind | Model | Loss | Arch |
| ---- | ----- | ---- | ---- |
| `tok` | `TokenLm` | next-token cross-entropy | `model = "tok"` |
| `fallback` | `NcmLm` (k = 4) | cross-entropy over input tokens `k..seq` | `model = "ncm"`, no `[hybrid]` |
| `hybrid` | `HybridTrain` (`HybridLm` + codebook EMA state) | code loss + token loss | `model = "ncm"` with `[hybrid]` |

`hybrid` trains jointly over a frozen block tokenizer: `[kind_params] tokenizer_weights =
"pilot.safetensors"` loads the step 7 pilot (a `BlockTokenizer` saved with
`weights::save_weights`); without it the random tokenizer stays, frozen. The EMA counts and sums
of the codebooks are frozen module parameters, so checkpoints carry them; nothing updates them
while the tokenizer is frozen. The training draws (known prefixes, zero-z blocks, code
corruption) come from a generator seeded by the micro-batch's first sequence number, so a
resumed run draws what the uninterrupted one would.

20M configs: `configs/test-20m/` (`tok-20m`, `fallback-20m`, `hybrid-20m`, and the two 8h
splits `hybrid-20m-wide-backbone`, `hybrid-20m-wide-decoder`). Decision (owner, 2026-12-09):
the 20M budget counts parameters trained. For the hybrid that is everything but the frozen
tokenizer (about 20.7M); the inference total, which adds the tokenizer's codebooks, phi and
decoder, is about 30.8M. `kinds::hybrid::param_counts` returns both.

## Precision

`dtype = "bf16"` with `master_weights = true` (default): parameters and AdamW moments are f32,
the forward and backward passes run on a bf16 copy, gradients are cast to f32 (and accumulated
there), and the copy is refreshed from the master weights after each step (`src/precision.rs`).
Checkpoints hold the f32 master weights and moments. `master_weights = false` trains the bf16
parameters directly (the N1a behaviour). Burn rebuilds a loaded optimiser state in the device's
default dtype, so `MasterAdamW` casts the moments back to f32 on the first step after a resume
(they pass through bf16 once). The loss is a bf16 number, so training-time evaluation scores
windows in batches of `log.eval_batch` (default 1) and the hybrid sums its two losses in f32.

Pending: the hybrid-joint resume check (within 1e-3 relative, `kinds_cuda`) has not passed yet;
GPU runs are paused. The first run measured 2.8e-3, one bf16 step of the loss; the eval batching
above is the fix and is untested on the GPU.

## Adding a kind (N1b)

Implement `TrainKind` (`type Model: Module`, `type Out`, `build`, `vocab_size`, `forward`,
`loss`, `register_modes`) in `src/kinds/<name>.rs`, declare it in `kinds/mod.rs`, and add one
`KindEntry` to `registry::KINDS`. The loop, optimiser, schedule, budget, checkpoints and
evaluation need nothing else. A kind whose state is not in module parameters (the hybrid's
codebook EMA) carries it as non-gradient `Param`s so the module record saves it, or extends
`RunState` and `Trainer::save`.

## Adding a mode (N5, N8, N9)

Implement `TrainMode<K>` in `src/modes/<name>.rs` (override only the hooks the arm needs),
add `pub mod name;` and `reg.register("name", |params| ...)` to `modes::register_<kind>`, and select
it with `[mode] name = "name"` or `--mode name`. Order within a step: `on_phase_switch`, then per
micro-batch `transform_inputs`, `block_mask`, the kind's forward, the kind's loss (replaced by
`loss_override`, plus `extra_loss`). `state`/`restore` carry mode state through checkpoints.
`none` runs no mode; `noop` runs a mode with no overrides.

## Checkpoints

`out_dir/last` (every `log.ckpt_every` steps and at every stop) and `out_dir/best` (on
improvement of the first `log.eval_slices` entry): `weights.burnpack` (module record, keeps
parameter ids and dtypes), `optim.burnpack` (AdamW moments and step counts) and `state.json`
(step, tokens, train seconds, cursor, RNG word, schedule origin, best score, mode state). Saving
serialises into host buffers before writing; loading reads into host buffers and drops them once
applied. `--resume` reads `last`, refusing one whose kind, mode, seed, `seq` or batch differ.

## Metrics

`out_dir/metrics.jsonl`, appended across resumes: `start`, `step` (`loss`, `lr`, `tok_s`,
`progress`), `eval` (held-out loss per slice), `checkpoint`, `phase`, `end`. Held-out loss is
mean next-token cross-entropy in nats per token; bits per byte needs the tokenizer's bytes per
token and belongs to the evaluation node.

## Tests

`cargo test -p ncm-train` (CPU: schedule values, budgets by tokens and seconds, no-op modes,
loss accounting, held-out disjointness and stability, resume equality) and
`cargo test -p ncm-train --features cuda,train --test resume_cuda` (1M-token run resumed at
half; local GPU, under the hardware lock).
