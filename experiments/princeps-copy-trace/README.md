# Princeps literal-copy trace

A CPU instrument that grades the literal in a committed output: whether it is right, where its
bytes could have come from and whether a claimed origin holds. It runs on synthetic fixtures with
the Python standard library. It reads committed outputs only and supplies no retrieval, token
proposal, correction or model decision. It measures no model, and no number here is a trained gain.

```sh
python3 -m unittest discover -s experiments/princeps-copy-trace -p 'test_*.py' -v
python3 experiments/princeps-copy-trace/export.py [records.json]
```

## Files

| File | Contents |
|---|---|
| `cases.json`, `manifest.json` | Fixture cases and their pinned digests. A changed case needs a new ID |
| `records.json` | Synthetic committed outputs for the control and candidate arms |
| `expected.json` | Diagnoses computed by hand from the fixture bytes |
| `diagnose.py` | One committed literal at one fixed prefix |
| `export.py` | The same checks per shape, with matched controls |
| `scorer.py` | A toy causal byte scorer for the tracing on/off check |
| `evidence.json` | Which earlier copy diagnostics can be replayed |

## Terms

All offsets are UTF-8 byte offsets and all ranges are half-open.

- A **case** fixes the sources, the prefix, the expected literal (`null`: abstain), explicitly
  permitted equivalent spellings and, where one was planted, the origin witness. Nothing is
  normalized: a spelling is equivalent only if the case lists it.
- The **cue** is the last line of the prefix. A source line that starts with it gives a successor,
  the rest of that line. `end` sets the one-byte line terminator (default newline). Line keys within
  two byte edits of the cue are logged as near cues.
- A source is visible from committed offset `at`. A visible source named by another's
  `supersedes` is stale.
- A **record** is one committed output. `committed` bounds what is read, and `claim` is the source
  span the output is said to copy.

## Results

The verdict is `correct`, `incorrect`, `warranted_abstention`, `unwarranted_abstention` or
`incomplete` (the literal has no committed terminator). Findings, which can co-occur:

| Finding | Meaning |
|---|---|
| `missing_input` | No current source line starts with the cue |
| `competing_successors` | Current sources give different successors. Permitted spellings count as one |
| `stale_evidence` | The emitted literal is found only in superseded sources |
| `incorrect_continuation` | The emitted literal is not expected or permitted |

Attribution is `attributed` only when the claim equals the witness span. The same text at another
span is `wrong_origin`, a span that is invisible, out of range or holds other bytes is
`unsupported_selection`, and without a witness the origin stays `unknown_origin`.

Each result depends only on the committed bytes up to the end of the literal and the sources
visible at the prefix. Later text and later sources cannot change it.

## Export

A records file states `origin` (`synthetic` or `committed_trace`), named record sets and runs. Each
run has a shape (`dense-250m`, `sparse-small`, `deployment-candidate`), a kind (`teacher`, meaning
teacher-forced, or `generated`) and a role (`control`, `candidate`). The two kinds are never pooled.

A shape is compared only when its control and candidate both cover every case. The summary gives
cases, correct results and abstentions per input condition (`unique`, `updated`, `contradictory`,
`missing`), then warranted, missed and unwarranted revisions between a case and the one it revises.
A missed or warranted revision is counted only when the earlier case was right. Unrelated changes
are committed bytes after the literal that differ, between the two cases of a revision or between
control and candidate. `scaling` only says whether every shape was matched. It never states a
scaling claim, and `trained_gain` is always `null`.

The report logs expected bytes for grading. It must not be fed back to a model or a sampler.

## Earlier copy diagnostics

[`evidence.json`](evidence.json) pins each to a Research revision, line and line digest. None has a
replayable redacted receipt, so all are marked unavailable. The redacted index of the direct
measurements names no copy diagnostic. The hand-checked `last-assignment` case shows the
distinction that matters: a matching string does not establish an origin.

The copy-odds, memory and masked-score failures stay with the direct-measurement record.

## Limits

No pilot model or runtime is instrumented. The on/off parity check covers the toy scorer only, so a
real runtime adapter needs its own parity proof before its traces are graded.
