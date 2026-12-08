# Evaluation (`ncm-train::eval`)

The metrics the test plan's steps 7 and 8 and arms 8e-8j score. All are library calls; the
module docs in `crates/ncm-train/src/eval/` hold the details.

| module | what |
|---|---|
| `predict` | `Predictor` (teacher-forced nll and argmax per position) for the token baseline, the fallback, the hybrid's autoregressive path (z-hat = 0, exact) and the hybrid's parallel-path upper bound; `NextToken` for generation. All run on `valid()` models. |
| `bytes`, `bpb` | held-out bits per byte per named slice, same tokens for every kind (`skip` 32) |
| `copy`, `retrieval` | exact copy of 32-256 token spans (paths, JSON) and the synthetic key-value retrieval task; teacher-forced argmax equals greedy copying |
| `json` | schema-constrained tool-call decoding (byte-level automaton), validity, intervention rate |
| `genppl` | generative perplexity of greedy and sampled output, scored by the token baseline |
| `decode` | the hybrid's decode metrics (below) |
| `report` | `Suite`, `EvalReport`, `seed_spread` (2 seeds per arm), `beats` (better by more than the seed spread) |

`ncm-train spread report.json... [--markdown]` prints the seed-spread report of saved
`EvalReport` files.

## Decode metrics (N2b)

`eval::decode::run(model, device, windows, &DecodeConfig)` decodes each block of a held-out
reply with the eager reference session and records, per cell of mode (verified, parallel) x
temperature (0, 0.65) x z-hat source:

- `teacher`: the tokenizer's codes of the true block replace the generator's samples (the draft
  is the tokenizer's reconstruction of the true text); each block decodes on the true prefix;
- `generated`: the generator's own samples, also on the true prefix, so it differs from
  `teacher` only in where z-hat comes from;
- `generated_free`: generated, the reply running on the model's own text.

Per cell: the mean accepted prefix (draft tokens the first check pass accepts), the share of
blocks accepted whole, the re-decode share, and the histograms:

- `first[a]`, `a < L`: the first check pass accepted `a` tokens and rejected the next (first
  rejection at position `a`); `first[L]`: none;
- `second[a][b]`: of blocks first rejected at `a`, those whose re-decode pass accepted `b` of
  the `L - a - 1` remaining positions (`second_by_position()` gives the by-position marginal).

`DecodeConfig.redecode_min` is 8, the sweep's lowest threshold: a second pass is observed
whenever any threshold of 8 or more would have run it. `Cell::histogram_json()` writes the file
`ncm-bench predict --histogram` reads. **Sweep input must come from `generated` or
`generated_free` cells:** in a `teacher` cell the re-decode's codes are rewritten to the true
block's, so its second pass repeats the first; its `histogram_json()` therefore omits `second`.

## Histogram mode of `ncm-bench predict`

```text
ncm-bench predict --size 250m --histogram acceptance.json [--sweep]
```

adds rows priced on the measured histograms beside the geometric `p` rows: the same block-time
expectation with empirical probabilities, so a geometric histogram reproduces the geometric
result (`cargo test -p ncm-bench predict`). `--sweep` prices every re-decode threshold from 8 to
`L - 1` and "never" (adopt the best if it beats the current 20 by more than 2%). A first-rejection
position with no second-pass data is priced as an autoregressive fill, and each sweep row prints
how many first-rejection positions the threshold re-decodes, how many of those are priced as
fill, and the second-pass sample size behind it (JSON: `eligible_rows`, `fill_rows`,
`second_samples`): a threshold resting mostly on fill rows or a small sample is not evidence. N6's accepted-draft
histogram per round uses the same file (a `first` histogram without `second`).

## Tests

`cargo test -p ncm-train --test eval` and `--test decode_metrics` (CPU); the GPU runs are
`--features cuda,train --test eval_cuda` and `--test decode_metrics_cuda`, under the GPU
safeguards (see `training.md`).
