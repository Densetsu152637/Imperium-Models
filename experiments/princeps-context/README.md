# Princeps long-context cases

N-CONTEXT's measurement side, in standard-library Python on synthetic data. It loads no model and authorizes no run. State and byte accounting is in [long context](../../models/cursus/docs/long-context.md).

```sh
python3 -m unittest discover -s experiments/princeps-context -p 'test_*.py' -v
python3 experiments/princeps-context/cases.py export development.jsonl
```

| File | Holds |
| --- | --- |
| `pins.json` | Length strata, answer allowance, minimum accuracy per family, latency limits, stop rules and paired controls. `cases.py` refuses an edited copy |
| `cases.py` | The six case families, their variants, materialisation under a supplied token counter and exact-match scoring |
| `gates.py` | Refuses full training without a measured deployment-shape run, and release without that run and N-9's trained quality |

## Cases

Families are dispersed multi-item recall, reasoning over distant facts, similar distractors, late corrections, distant code edits and exact text retention. Each needs at least three planted items. Every family runs at every stratum; the 2,048 and 16,384 strata are the short-context regressions. A recipe stores items, question and answer. `materialise` adds distinct filler records until the supplied counter reaches the stratum's minimum. It never pads, and it needs a counter for the pinned tokenizer that is additive over lines.

`export` writes the development recipes, whose digest is pinned. Final tasks are separate: they need a seed kept by a custodian outside the repository, whose SHA-256 is committed in the pins first, and are written outside the repository. No commitment exists yet, so final export is refused. The templates are public, so the separation hides items and answers, not the kinds of task.

## Pins

The floors and latency limits are provisional and need the owner's confirmation before any selection. A change means editing `pins.json` and the digest in `cases.py` together, so it shows in review. Statistics over sources and seeds follow the [pilot protocol](https://github.com/Densetsu152637/Imperium-Research/blob/614a29db9629c95274d48012cf853e4a5ad26362/docs/next-concept-modelling/princeps-research.md) and `princeps-evidence/uncertainty.py`; this directory has no judge that applies the pins to results.
