# Ordering and signed pairs on completed text (N-PAIR)

Offline CPU diagnostics on completed 32-ID spans. Nothing is trained, nothing changes the tokens or
their IDs, and nothing here authorizes a run. Only `N-PILOT-RUN` measures learned effects.

## What is compared

- **Level-six pair tables** (`pairs.py`, `pair_table.py`): the signed difference `(a-b)/2` on the
  eight pairs starting at 0, 6, 8, 14, 16, 22, 24 and 30, scale 1/4, opposite signs in synthesis,
  against a mean table of the same size, dimension, scale and compute, against omission, and
  against a sham that does the signed work and adds nothing. Earlier pooling levels are removed
  exactly and stay fixed when a pair is swapped.
- **Order cues**: one unit-scaled weighting per span for the signed pairs, means, signed halves and
  the sham, plus the serial controls' scalar ID cue (`reference_id_cue`). A fixed signed
  permutation of the feature dimensions is an invariance control: it changes no nearest code.
- **Causality** (`causal.py`): a span's feature exists from its last committed ID onward. Partial
  tails, framing IDs, drafts, unfinished bytes and other batch members cannot reach it.

The estimator for gradients is straight-through, stated in `pair_table.py`. Tables are hashed,
checked against the expected kind, shape and scale on load, and saved disabled.

## Result on fixtures

`python3 evaluate.py` (admitted shape: 32 IDs, width 256, 4,096 codes; seeds 1234 to 1236, 32
disjoint blocks each) reports signed pairs as a **candidate, disabled**: swap error and total error
are below the matched mean, and every unequal swap changes a code.

That is weak. The verdict depends on the fixture's dictionary scale (`DICTIONARY_STD = 0.4` in
`evaluate.py`): at 1.0 the same rule goes negative at seed 1234. The vectors and dictionary are seeded independent noise, which gives the difference
modes more energy than real neighbouring embeddings need have. The recorded initialized-model
measurement (historical, not re-run) has signed pairs **raising** total error by 0.67 to 0.95 percent
against means while lowering swap error by 3.82 to 4.37 percent. Under this directory's own rule
(no rise in total error) that record would be refused. Treat the fixtures as a check of the
instrument, not as evidence for the feature.

A scaling claim needs the result repeated at a deployment shape (`scaling_claim`); none is made.

## Earlier results

[`records.json`](records.json) pins the source files by SHA-256 and classes each result as an
archived diagnostic or historical and unverified. None is trained evidence. The local against
common-row comparison is **historical and unverified**: its captures hold model tensors and were
not replayed here. The Research files it names are local and not in Git. The tetrahedral frame is
not part of this pilot.

## Running it

```sh
python3 -m unittest discover -s experiments/princeps-pair -p 'test_*.py'   # needs numpy
python3 experiments/princeps-pair/evaluate.py [--out signed.table]   # written only for a candidate
```

The tests take token IDs from the byte-level BPE in [`princeps-text`](../princeps-text), on its
synthetic vocabulary.
