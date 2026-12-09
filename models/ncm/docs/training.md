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
| `distill/` | arm 8i: the teacher cache file, the teacher pass, the `distill` mode |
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

Hybrid training on the GPU is not reproducible run to run: a few generator-block gradients differ
in the last bf16 bit from the first step on (`kinds_cuda` `hybrid_step_determinism`, run by hand),
and the difference grows through the early steps, so two identical uninterrupted runs differ in
held-out loss by 0.02 RMS (about 2e-3 relative) over steps 10 to 80. A resume is therefore
checked in two parts (`kinds_cuda` `hybrid_joint_resume_...`): after the load the f32 master
weights and the codebook EMA state equal the saved ones exactly, and the optimiser state has the
same tensor count (240; only the count is compared, since the moments pass through bf16 on
reload); and the resumed run's held-out losses stay within twice the run-to-run RMS of an
uninterrupted run's (a noise band taken from one A/B pair of runs, plus a 1e-3 relative floor).
The tok kind's 1M-token resume (`resume_cuda`) is asserted to reach the uninterrupted run's final
held-out loss within 1e-3 relative.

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

The loss override is asked first: a mode that changes the shape of the forward's output (patches)
returns the loss itself, and the kind's own loss is not computed. `Batch::patch` (tokens per input
patch, 1 = token level) is how a mode tells the kind's forward which input path to take, and
`step_fields` adds fields to the logged `step` lines.

## Patch mode (N5, arm 8e)

`[mode] name = "patch"`, `[mode.params] k = 4, share = 0.6667` (kinds `tok` and `hybrid`; the
block-AR hybrid is `hybrid` with `[hybrid] block_ar = true`). For the first `share` of the budget
every `k` consecutive token embeddings are averaged into one input position; then training goes
on at token level with the same weights, the optimiser reset and the schedule restarted
(`PhaseAction::RESET_BOTH`, logged as a `phase` event). `k = 1` has no patch phase.

- **Token baseline.** `TokenLm::forward_patched` embeds, averages groups of `k` and runs the
  stack on `T / k` positions. Patch p is scored against the `k` tokens of patch p + 1 with one
  distribution (`next_patch_loss`): the mean of the `k` cross-entropies, a per-token figure
  comparable to the token-level loss; patches without a complete next patch are not scored; `k = 1`
  is `next_token_loss` exactly. The plan's sum of `k` cross-entropies is this figure times `k`:
  AdamW's update is the same apart from its epsilon, but the gradient-norm clip sees a norm `k`
  times smaller.
- **Hybrid.** The averaging enters at the local encoder's input through the training forward's
  input hook (`TrainHooks::input_transform`, `patch_average`): each group is replaced by its mean at
  all `k` of its positions, so the encoder keeps one position per token and the backbone one per
  block. The loss is the kind's own (the token decoder predicts the block's tokens). `k` must divide
  the block length (asserted, so no group straddles two blocks). In the patch phase each block's
  known prefix is rounded down to a multiple of `k`, so no group straddles the prefix boundary and
  the generator never sees an average that includes tokens of the block it predicts.
- **Metrics.** `step` lines carry `phase` (`patch` or `token`), `patch_k` and `tok_s`: the patch
  phase's tokens per second are the lines with `phase = "patch"`. Evaluation always runs at token
  level.
- **Resume.** The mode's state `{switched}` is in the checkpoint; a run resumed after the switch
  does not switch again.

## Self-drafting (N6, arm 8f)

The token decoder drafts its own block. Model side (`ncm-model`, `crates/ncm-model/src/hybrid`):

- `[hybrid] draft_rank = r` (default 0: none, and the model has exactly the parameters it had
  before) adds `DraftAdapter` to `HybridLm`: a learned mask embedding and, per token-decoder layer,
  a bias-free down/up projection of rank `r`. `has_draft`, `draft_params` (not counted in
  `parts()`), `without_draft` (same weights, adapter dropped, for comparisons).
- The draft pass (`HybridLm::draft_decoder_input`, `run_decoder_draft`; `HybridSession::draft_pass`):
  positions up to and including the first open one read the fixed tokens as the autoregressive path
  does (so the first output is the path's own next token); every later position reads the mask
  embedding, and the adapter's residual is added after each decoder layer at those positions only.
  A pass with no mask position (the autoregressive pass, every check pass) never reads the adapter:
  its rows are bit-identical to the model without it, and `tests/hybrid.rs` runs with
  `draft_rank = 4` throughout.
- `DecodeOptions::self_draft`: per round one draft pass and one check pass on the autoregressive
  path, accepting drafts up to the first mismatch (the speculative-sampling rule above
  temperature 0), no generator. At temperature 0 the reply equals the greedy autoregressive reply.
  `BlockStats::draft_rounds` records each round as `(fixed positions at the start, position of the
  first rejection)`; a rejection at the block length means the whole draft was accepted.

Measurement (`ncm-train`, `eval::decode`): `run_self_draft` decodes each reply block from the true
text before it and returns a `SelfDraftReport` (`mean_accepted`, `mean_accepted_drafts`, the first
rounds' rejection histogram in N2b's `first` form, and every block's rounds);
`SelfDraftReport::histogram_json` is the file `ncm-bench predict --self-draft rounds.json` replays:
per block the fixed pass, then a draft pass (a decoder pass plus the adapter's weight reads,
`--draft-rank`) and a check pass per recorded round, at the measured pass costs. Arm 8f's fail rule
(fewer than 1.5 accepted drafts per round) is on `mean_accepted_drafts`, which does not count each
round's first token (the path's own).

### Training the adapter (N6b)

- **Rollouts** (`ncm-train rollouts --config run.toml --base CKPT --sequences N [--first N]
  [--draw-seed S] [--out F]`, `src/rollout.rs`): for each training sequence and each block, the base
  checkpoint's autoregressive path (a model without an adapter, loaded strictly) is run greedily
  from the true text before the block, after a known prefix of the block's own true tokens whose
  length is a pure function of the draw seed, the sequence and the block (uniform over
  `0..block`; block 0 has nothing before it and is left out of the loss). The file
  (`NCMROL01`) holds per sequence a fingerprint of the window, the rollout tokens and the known
  lengths; the same inputs give the same bytes. It rolls out on the eager reference session, one
  decoder pass per token, so a 50M-token file is far too slow this way: a fast-path (CUDA graph)
  rollout session is the missing piece before the full-size run.
- **Kind `selfdraft`** with mode `rollouts` (`[mode.params] file = "..."`; `[kind_params] base =
  "runs/hybrid/last"`): builds the base without an adapter, loads the checkpoint into it, adds a
  fresh adapter of the arch's `draft_rank`, and freezes everything else
  (`HybridLm::train_draft_only`), so the optimiser steps the adapter alone and every other weight
  and the codebook EMA state stay bit for bit what they were. `HybridLm::forward_train_draft` runs
  the draft pass on every block over memories built from the true text (as at decode time) and the
  loss is the negative log-likelihood of the rollout tokens at the mask positions. Evaluation has
  no rollouts; it scores the true text with half of each block known. A rollout file built for
  another data seed or directory stops the run (fingerprint check).
- **`ncm-train self-draft --config run.toml --checkpoint CKPT [--slices prose code tool_call]
  [--windows N] [--prompt-blocks N] [--reply-blocks N] [--temperature T] [--out-dir DIR]`**
  (`src/drafting.rs`): loads a `selfdraft` checkpoint (strictly, with the arch's rank), runs
  `run_self_draft` per held-out slice, and writes `self-draft-<slice>.rounds.json` (block,
  `draft_rank`, `first`, every block's rounds: `ncm-bench predict --self-draft`) and
  `self-draft-<slice>.histogram.json` (N2b's `block` and `first`: `--histogram`), and prints the
  means.

Checkpoint loading is strict. A checkpoint with an adapter does not load into a model without
one, a plain one does not load into a model with an adapter, and a different rank does not load
(`tests/selfdraft.rs`); `selfdraft` handles the one useful case itself by loading the plain base
into a plain model and adding the adapter afterwards.

Pricing and counting (replay, `ncm-bench predict`): the adapter's residual is selected at mask
positions (`mask_fill`), not multiplied, so a non-finite residual elsewhere cannot reach the
output. A round's first token is the autoregressive path's own, sampled at the request
temperature from the draft pass's first row (its inputs are all real tokens) and never put to
the acceptance test; `mean_accepted_drafts` counts only the drafts after it. The replay prices the
draft pass as a decoder pass plus two extra launches per decoder layer and the adapter's weights
read dense at 2 bytes (it is never quantised), with the rank taken from the rounds file's
`draft_rank` (else `--draft-rank`).

Not built: a fast-path rollout session, and the full-size 50M-token rollout and training runs
(they are runs, not code); the draft pass itself runs on the eager reference session only.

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

## GPU safeguards

Training on a GPU that also drives the display must not fault or exhaust it. `ncm_train::guard`
runs in the trainer and the tokenizer pilot; none of its checks reads a device value per step.

| Variable | Default | Effect |
| --- | --- | --- |
| `NCM_CHECK_EVERY` | 25 (CUDA builds), 1 (CPU) | Steps between checks. Each check is one small device read (two sticky flags: the loss was not finite; a quantiser code fell outside `[0, entries)`), the window's wall time against the step limit, and the VRAM check. A bad value is reported at most this many steps late with the step range. The tokenizer pilot checks every level's codes on the device this way; the hybrid kind does not, but `TrainPlan::sample` already reads its codes to the host each step, so it range-checks them there (clamping them and flagging the guard), and that path syncs once per step by itself. |
| `NCM_STEP_BUDGET_MS` | 10x the median step time, at least 2000 ms | Longest allowed average step time of a window; `0` turns the watchdog off. Until three steps are timed a warm-up limit applies (`NCM_STEP_WARMUP_MS`, default 300000, because the first steps compile kernels). Without CUDA the watchdog is on only when this or the timeout is set. |
| `NCM_TEST_TIMEOUT_S` | none | Longest allowed wall time of the whole run. |
| `NCM_VRAM_CAP_GB` | 11 | Largest CUDA pool the run may reserve; `0` turns it off. CubeCL has no allocation cap of its own, so this is a check at each sync point (reserved bytes), not an allocation limit: one step that allocates past the cap is caught after it ends. Use a small micro-batch. |

A background thread on a host heartbeat ends the process (exit code 86 for a step window, 87 for
the timeout) when a window overruns its limit by a wide margin, which covers a hung device call
that never returns to the loop. The run's seconds (`Summary.seconds`, `tok_s`) are measured over
the sync windows, not per enqueued step, so they are the real device time.

Related safeguards in `ncm-model`:

- The `argmax` kernel never emits a sentinel: a row of NaN or -inf returns index 0.
- The cross-entropy kernel reads a logit only for a target in `[0, vocab)` (otherwise the row's
  loss is NaN), the codebook-gather kernel clamps codes, and the memory-attention key windows are
  clamped to the tensors they index.
- Tests build every kernel with CubeCL's checked `launch` instead of `launch_unchecked` (bounds
  checked): the `checked-launch` feature, enabled automatically for test builds through a self
  dev-dependency (and under `cfg(test)`). Production builds are unchanged.
- `fused::linear` flattens batched inputs to `[rows, K]` before the matmul, so the backward does
  not build a `[blocks, K, N]` weight-gradient transient.
- `Ema::update` scatter-adds instead of building a dense one-hot, with no host read.

## Test builds and the GPU tests

`models/ncm/Cargo.toml` optimises dependencies (Burn, CubeCL, cudarc) in the `dev` and `test`
profiles (`opt-level = 3`); a step is dominated by host dispatch, which is several times slower
at opt-level 0. This workspace's own crates stay unoptimised and debuggable. For the fastest GPU
runs use `cargo test --release`.

The `*_cuda` test files serialise their tests with a mutex, so one test binary never has two GPU
jobs in flight. The tokenizer pilot's smoke test runs about 1.5M tokens at 4 sequences of 512;
the 10M-token acceptance run (with the 90% token-accuracy check) is `#[ignore]` and runs with
`-- --ignored`.

## Block-selective supervision (`select` mode, arm 8j)

`[mode] name = "select"` on the hybrid kind (best with `[hybrid] block_ar = true`). Each
micro-batch the mode returns a `[b, seq / block]` block mask through `TrainMode::block_mask`; the
hybrid kind turns it into `TrainPlan::select`, so the token decoder, its memory attention and
the head run on the selected blocks and the token loss averages over them. The encoder, the
backbone and (without block-AR) the generator still run on every block. Code:
`src/modes/select.rs`; the kind change is the mask branch of `HybridKind::forward`.

```toml
[mode]
name = "select"
[mode.params]
fraction = 0.6          # f in (0, 1]; 1 selects every block
strategy = "stats"      # random | stats | reference
block = 32              # tokens per block
seed = 0
# reference only: a token-baseline weight file (save_weights, config in the header)
# reference_weights = "runs/tok-20m/best/reference.safetensors"
# reference_dtype = "bf16"   # or f32
# prefer = "surprising"      # or predictable
```

- `random`: a hash of (seed, first sequence, block index): the arm's control.
- `stats`: CPU only. A block seen before (in the micro-batch or among the last 4,096 blocks) is a
  duplicate and ranks last; the rest rank by mean bigram surprisal under running unigram and
  hashed-bigram counts (scored before the block's own counts are added), highest first.
- `reference`: a reference token model scores each block's mean cross-entropy on a plain
  (`valid()`) copy loaded lazily on the first batch, one sequence at a time, one host read per
  micro-batch; the highest-loss blocks are kept (`prefer = "predictable"` flips it). Keep the
  reference on bf16 to leave memory for training.

The count per micro-batch carries its rounding: after `seen` blocks exactly `round(f * seen)` are
selected (at least one per micro-batch), so the run's share is within one block of f. Every draw is
a pure function of the batch and the mode's state, which is checkpointed (counts, recent hashes,
the carry), so a resume selects what an uninterrupted run would. The logged `step` lines carry
`select_fraction`, the share selected so far. Evaluate on all tokens (the eval module does: it
never applies a mask).

Tests: `cargo test -p ncm-train --test select` (f = 1 selects all, determinism per seed, the share
within 1%, duplicates last, state restore, the reference strategy, the kind's masked loss, a
registry run) and, on the GPU, `--features cuda,train --test select_cuda` (20 block-AR steps at
f = 0.6).
