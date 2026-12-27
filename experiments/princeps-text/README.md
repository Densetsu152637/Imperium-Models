# Lossless text tokenisers on the same source bytes (N-TEXT)

A comparison harness and a versioned candidate interface. It runs on the CPU with synthetic
fixtures and holds no trained result: `N-PILOT-RUN` supplies models. Nothing here authorizes a run
or changes any checkpoint's tokenization. The control stays eligible if no alternative passes.

## The control

The existing 32,000-id byte-level BPE (`cursus-data`): sixteen reserved ids, one token per digit,
31,728 merges, no normalizer. [`pin.json`](pin.json) pins the file, vocabulary and merge digests.
The file itself is not in Git (`models/shared/data/tokenizer/tokenizer.json` on the training
machine). Without it, or with a file that differs, control results are reported as withheld; CI is
in that state. Its learning sample came from external sources. Whether that sample overlaps a real
held-out corpus has not been checked and must be before a real comparison.

## Byte domain

Any valid UTF-8 byte string: every scalar value, including NUL, other controls, byte order marks
and unassigned code points. Other bytes are refused. Nothing is normalized or dropped, and a
candidate that does not give back the exact bytes is rejected.

Literal text never becomes a control id. The `tokenizers` library does that by default
(`<|im_end|>` encodes to id 3), so candidates here, and `RawText` in
`cursus-data/src/tokenizer.rs`, turn that off. Control ids come only from the caller's structural
path (`Marker`). The data pipeline's chat escaping rewrites bytes and is not this raw path.

## Interface (version 1)

A candidate (`candidates.py`) has `identity()`, `encode(bytes)`, `decode(ids)` and
`encode_framed(segments)`; a spec (`{"kind", "path", "name", "learned_families"}`) builds one.
Kinds: `reference` (the pinned control), `native` (a checkpoint's own `tokenizer.json`),
`library` (another `tokenizer.json`), `bytes` and `independent-bpe` (a standard-library encoder
that checks the library id for id).

## What is compared

- `corpus.py` freezes documents, byte ranges and train, development and confirmation splits under
  one digest. A family stays in one split, and a vocabulary must declare what it learned from.
- `compare.py` reports, per language and task: round trip, tokens per byte, the share of source
  bytes that fits 2,048 and 16,384 ids, encode and decode time, and the peak memory of a fresh
  process. Vocabulary parameters and output work use the given embedding width. The scored bytes
  are the frozen ranges whatever the token count.
- A checkpoint with its own vocabulary needs that native control and the 32k reference.
  `N-SOURCE` applies this; `scorer.vocabulary_change_evidence` asks for matched confirmation bytes
  and an unchanged backbone before a pretrained vocabulary is altered.
- `scorer.py` gives causal negative log likelihood and bits per byte, task quality, bytes and
  target tokens per second, cost, and embedding and output work apart. A higher token rate without
  a higher byte rate is rejected.

## Limits

- Causality and normalization hold by construction only for records `scorer.collect` makes.
  Records made elsewhere are checked for bytes, ids and probability range, not for how the model
  produced them.
- The independent encoder uses Python's Unicode tables. A code point newer than them can split
  differently from the library; round trips still hold.
- Timings on fixtures of a few hundred bytes show that the fields work, not how fast anything is.

## Running it

```sh
python3 -m unittest discover -s experiments/princeps-text -p 'test_*.py'
python3 experiments/princeps-text/run.py --embed-dim 1024 [--vocab PATH/tokenizer.json]
```

Tests that need the library are skipped without `tokenizers` (CI installs 0.22.2). Set
`PRINCEPS_TEXT_VOCAB` to the pinned file to check the control itself.
`make_corpus.py` and `fixture.py` regenerate the committed fixtures.
