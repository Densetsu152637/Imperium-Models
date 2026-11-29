# H1c: the delegation set

H1c is eval R5's multi-step set. It covers work where planning, delegation and checking should pay off, and it is where Emperor has to beat the stock loop (Imperium-Research `docs/emperor-consul-harnesses/evals.md`, H1). There are 4 families × 8 tasks in each split, so 32 dev tasks and 32 held-out tasks. Python 3.13, standard library only.

Claude wrote the generators. This is evaluation data, not training data. Scoring is deterministic and never asks a model.

| Family | Task | Pass when |
|---|---|---|
| `multi_file_fix` | A small package (`pricing` → `taxes` → `ledger`) with 2–3 linked bugs in separate files, and a failing unittest suite | The tests pass (at least 3 run), the tests are unchanged, and files with no bug are unchanged |
| `data_pipeline` | Two CSVs and a question that needs a join, filters and a sum, count or average. The filters always match at least 3 orders | The reply ends with `Final answer: <number>`, within 0.005 of the answer the checker recomputes from the data. The data must be unchanged |
| `refactor_constraint` | Rename a function across the package, its exports, the CLI and the tests, but not the changelog | No old name is left in any `.py` file (an alias counts as left). The changelog is unchanged, the new name is defined, and the workspace tests plus a hidden behaviour test pass |
| `plan_then_execute` | 4–6 independent steps on separate files: a total, a count, a settings key, a changelog section, a rename, a spelling fix | Every step's own check passes, and the data is unchanged |

**Held-out names.** The held-out split (seeds 1001–1008) draws only from the last quarter of every vocabulary list: domains, function names, documents and words. Its names therefore never appear in the dev split (seeds 1–8).

## Files

- `families.py`: the four seeded generators. `build(held)` returns one split.
- `check.py`: the deterministic checkers.
- `test_h1c.py`: the self-test, run with `python test_h1c.py`. For all 64 tasks it checks that:
  - the untouched workspace fails;
  - the reference solution passes;
  - every sabotaged near miss fails: one bug left, an edited test, a file without a bug changed, a wrong number, no final-answer line, edited data, one old name left, an alias kept, a changed changelog, changed behaviour, or any single plan step skipped.

  It also drives `run.py` with a fake `imperium`: a completed run that leaves the reference workspace passes, a run that stops early fails without being checked, and empty sandbox flags are refused.
- `run.py`: runs one arm over one split through `imperium run --headless --json`, checks each task, and appends one record per task to `results/<arm>-<split>.jsonl`. Runs resume. The settings, including the Imperium version and a hash of the suite's code, go to `results/<arm>-<split>.settings.json`.
- `summarize.py`: pass rate per arm and family, tokens per pass, seconds per pass, and runs that did not complete.

## Sandbox only

These tasks edit files and run tests, and plan mode refuses both. They therefore run only inside the R1 headless sandbox, per the user's sandbox-only rule. Imperium Implementation is building it.

`run.py` has no default for either sandbox setting and refuses to start without both:
- `--imperium-args`: the flags that put the agent's run in the sandbox.
- `--checker-sandbox`: a command prefix for the checker's own test commands. The multi-file-fix and refactor checks run code the agent wrote, so that code never runs on the host either.

Only the self-test runs tests on the host, and its workspaces hold only this folder's reference solutions.

A run that does not complete is a fail and is never checked: a nonzero exit, an exit reason other than `completed`, unreadable output, or the outer timeout.

## Running H1

Arms:
- `stock`: the native loop.
- `std_default`: `--harness std:default`.
- `emperor`: `--harness emperor`.

H1's gate compares `emperor` with `std_default`. Noise is the spread between two repeat runs of `std_default`, so run it twice into separate `--out` folders. The same sets feed H4 (plan-gate rounds) and H5 (escalation).

```
python run.py --arm std_default --split dev --imperium <imperium> --root-model http://127.0.0.1:8099/v1 \
  --model-id <id> --imperium-args "<sandbox flags>" --checker-sandbox "<sandbox prefix>"
python run.py --arm emperor --split dev ...same flags...
python summarize.py
```
