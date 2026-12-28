# Princeps evidence instrument

N-EVIDENCE implements the frozen [pilot protocol](https://github.com/Densetsu152637/Imperium-Research/blob/614a29db9629c95274d48012cf853e4a5ad26362/docs/next-concept-modelling/princeps-research.md) with standard-library Python and fictional fixtures. It loads no model or weights, trains nothing and authorizes no run. A passing test shows that a rule separates its planted cases; it says nothing about any model.

```sh
python3 -m unittest discover -s experiments/princeps-evidence -p 'test_*.py' -v
```

| Module | What it does |
| --- | --- |
| `seal.py`, `fingerprint.py` | Group sources by family, ancestry, content and three-step workflow fragments, then assign splits and task IDs from the pinned seed |
| `collision.py` | Clear training and development shards against a versioned exclusion digest |
| `provenance.py` | Refuse teacher, distilled, generic model-written, Ratio and untraceable material. Require scoped external approval for openly licensed model corpus text |
| `scorer.py`, `counting.py`, `transitions.py` | Score ordered trajectories and count matched cohorts, transitions and active sets |
| `uncertainty.py` | Seeded paired bootstrap over sources then seeds, and the exact-binomial family screen |
| `cases.py` | Five-domain decision cases with domain checkers and degenerate policies |
| `isolation.py`, `replay.py` | Canary and frozen-index checks, the no-external-memory long case and the twelve-replay block |
| `final_eval.py` | Screen sealed final records with the pinned scorecard replay |
| `pins.py`, `pinned/` | Byte copies of the accepted Research inputs, checked by digest |

## For data builders

You get an exclusion manifest, its digest and `collision.check`. The manifest holds hashes of held-out families, ancestry, normalized lines and workflow fragments, with no task text or labels.

Call `collision.check(shards, lineage, splits, exclusion, exclusion_digest)`:

- `shards`: ordered JSON Lines bytes, one record per line with `id`, `family`, `ancestry`, `category`, `content`, `ops` and `edges`.
- `lineage`: for every record ID, its `source`, the `transforms` applied to it and the `inputs` those transforms read. The source and inputs count as ancestry. Transform names are bound in the receipt but do not link records, so two records may share a processing step.
- `exclusion_digest`: the `exclusion_digest` of the sealed manifest, obtained separately from the exclusion manifest. A different version or content is refused.
- `splits`: the `training` and `development` record IDs, which together list every record once.

The receipt binds the ordered shard hashes, lineage, both splits, the exclusion digest and the checker sources. A consumer calls `collision.verify` with the same inputs to repeat the check. Plain corpus text has the reserved operation pair `["$content", "plain-text"]` and empty edges. Workflows use their actual graph. Indexed fingerprints find all candidate pairs before applying the same overlap rules.

The [long-context builder](../../models/cursus/configs/princeps-long-context/README.md) supplies a separately pinned grant document. Its receipts bind that digest and the exact tokenizer declaration fingerprint. The scoped checker independently verifies every approved declaration, ordered parent fingerprint, graph and resolved lineage. Each nonempty scoped split uses one permitted stage. JSONL records carry each required field once. Its `open_model_corpus` records require immutable provenance, an open licence, an exact content digest, and current permission for the matching pilot use and stage. The builder checks the full declared ancestry before reading local source bytes. Earlier checker receipts require a new check under this checker revision. The regular Python module and CLI refuse unexpected sibling origins or source edits after import. The Rust bridge runs the exact independently pinned source snapshots in isolated Python. Text with no lexical tokens receives an exact UTF-8 fingerprint across both forms. Legacy seals with empty content fingerprints require resealing by the authorized holder.

## Limits

- Overlap detection is lexical. It catches renamed code identifiers and capitalized names, reordered lines and partial copies. It misses paraphrase and renamed lowercase words in prose, so declared family and ancestry remain required. Fingerprints are unsalted hashes: they do not stop someone testing a guessed sentence against them.
- A provenance check trusts the declared category and parents. Content screening only finds material close to a registered reserved fingerprint.
- Real sealed cases, answers and custody stay outside this repository. The fixtures are public and are excluded from training, selection and final scoring.
- The pinned files change only with a new accepted Research revision: update `pins.py` and `pinned/` together.
