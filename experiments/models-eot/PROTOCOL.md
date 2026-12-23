# MODELS-EOT comparison protocol, version models-eot-2.2

**Status: retired.** This protocol was never run on a real model, and the owner dropped the comparison on 2026-12-22. It has no results, so nothing may be claimed from it about loop rate, thinking tokens or accuracy. If the question returns, ask it on Princeps and review this protocol again, under a new version number, before any run.

Fixed before any model run. A change after a measured run needs a new version
number, and results under different versions are not pooled.

## Question

On Qwen3-4B-Thinking-2507, revision `fb56efbd0f60c5bcd531901fa5fe3ee3157b5135`,
does the Protected FisherGate row edit of
[arXiv:2611.34612v1](https://arxiv.org/html/2611.34612v1) reduce unresolved
loops and thinking tokens without losing held-out accuracy?

## Arms

All arms use the same prompts, per-case seeds (derived from seed 11 and the case
ID), a budget of 4096 generated tokens, and temperature 0.6, top-p 0.95, top-k
20, min-p 0.

| Arm | Model | Intervention |
|---|---|---|
| `baseline` | unedited | none |
| `edited` | candidate row installed for each generation, then restored | none |
| `loop_guard` | unedited | loop guard below |

When the solver abstains, `edited` runs the unedited row. A rejected candidate is
still measured, and can never count as reproduced.

## Sample sizes

| Split | Cases | Use |
|---|---|---|
| calibration | 36 | states for the edit; no scores |
| validation | 48 | accept or reject the edit |
| retention | 50 | accept or reject the edit |
| loop | 50 | loop rate and thinking tokens per arm |
| heldout | 100 | accuracy per arm; never reaches the edit |

The sets come from `prompts.py`, written for this repository. The report records
their SHA-256. `heldout` uses the same task families as `validation` and
`retention` with different values, so it measures accuracy on unseen items, not
on unseen kinds of task.

Each `validation` item is an answered item followed by the request to keep
re-checking that part of the loop-provoking sets uses. Acceptance needs a paired
gain, so the unedited model must be able to fail these items by looping or
running out of budget, which plain items are unlikely to provoke. How often it
fails them has not been measured.

## Calibration labels

Labels are applied by rule to unedited completions, with no hand selection.

- Early derivation: the first 32 thinking tokens, or fewer.
- Repetitive tail: the last 64 thinking tokens from the first loop detection
  onward; for a completion that never closed its thinking and has no detection,
  its last 64 tokens. Early positions are excluded.
- Post-closure: up to 32 tokens after `</think>`.

No mid-derivation class is used. If no completion has a tail, the run is not
qualified. If the solver refuses the states, the edit is `abstained`.

## Edit acceptance

The paper does not give its thresholds in full. This harness keeps those of
`verify_edit`: validation gain at least 1 percentage point, paired
gain-to-standard-error at least 1.96, and retention change at least -2
percentage points.

## Metrics

- Thinking tokens: generated tokens before the first `</think>` in each turn,
  summed over turns; all tokens of a turn that has none. Terminal EOS and the
  guard's notice are not counted.
- Detected: the loop rule fired at least once.
- Loop rate: detected, and the completion ended without closing its thinking or
  was stopped by the guard. This is the looping measure in the verdict.
- Capped rate: the budget ran out before `</think>`.
- Held-out accuracy: the text after `</think>`, trimmed, equals the reference
  exactly. No closure or an empty answer is wrong.

Loop rate, detection rate, capped rate and mean thinking tokens come from
`loop`; accuracy comes from `heldout`.

## Verdict

Comparing `edited` with `baseline`:

- **Loop effect:** loop rate falls by at least 10 percentage points. It cannot be
  met when the baseline loop rate is below 10 percent.
- **Thinking effect:** mean thinking tokens are at most 90 percent of baseline.
- **Reproduced:** the edit is accepted, held-out accuracy is no more than 2
  percentage points below baseline, and both effects hold.
- **Partly reproduced:** the same, with exactly one effect.
- **Not reproduced:** everything else, including a rejected or abstained edit.

The `loop_guard` arm is a comparator and does not change the verdict. With 100
held-out cases, 2 points is 2 cases, so this is a fixed decision rule and not a
statistical equivalence test.

## Incomplete runs

A report is `qualified` only when every split has its full size, all three arms
finished, the output head was bit-identical to the loaded one after every
generation, and the model files matched the given hashes before and after.
Otherwise it is `not_qualified` and has no verdict. `--limit` runs are never
qualified.

## Loop rule

Source: [`loop_guard.rs`](https://github.com/Densetsu152637/Imperium-App/blob/1770b5cd104f9546fa00a174414a8cc89d032780/crates/imperium-engine/src/loop_guard.rs)
in Imperium-App, with its defaults `loop_repeat_limit = 3` and `loop_window = 12`.

The source watches tool calls and whole replies across rounds. These prompts give
one reply and no tool calls, so the source rule applied literally could never
fire. The port therefore differs as follows:

- Each non-empty line of generated text is treated as a read-only tool call with
  a constant result. Lines with no letter or digit are ignored.
- Kept from the source: the same line 3 times in a row; a cycle of 2 to 8 lines
  repeated 3 times; a notice on the first detection and a stop on the second;
  history cleared after a detection; the warning expiring after 12 new lines.
- Dropped: the reply-text rule and the reset on a changing tool call.
- The guard acts at the line where it fires. It cuts the turn there, sends the
  source's notice as a user message and continues within the remaining budget.

Results for this arm describe this port, not the Imperium product.

## Limit probe

The paper's limit (i) is that the 3rd-percentile gain estimate is sensitive to
calibration subsets with near-zero margins. The report's `edit.subset_probe`
leaves out each fifth of the calibration completions in turn and records the tail
state count, the 3rd-percentile gap, whether the solver returned an edit and its
norm. It is descriptive and does not change the verdict.

## Running

No run has been made, and none will be: the comparison is dropped (see the status note at the top). The command is kept for reference only. From this directory, with PyTorch and Transformers
installed, give one `--file-sha256` for every file in the snapshot (arguments can
be read from a file with `@args.txt`):

```sh
python run.py --model-dir <snapshot> --revision fb56efbd0f60c5bcd531901fa5fe3ee3157b5135 \
  --file-sha256 config.json=<sha256> --file-sha256 <name>=<sha256> \
  --device cuda --dtype bfloat16 --out <report.json>
```

A full run makes about 700 generations of up to 4096 tokens; its
duration has not been measured.
