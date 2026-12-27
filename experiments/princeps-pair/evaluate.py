"""Offline comparison on completed spans of fixture text (checks 1, 3 and 5).

    python3 evaluate.py [--dim 256 --codes 4096 --blocks 32 --seeds 1234 1235 1236] [--out TABLE]

Reconstruction numbers on seeded, untrained vectors. Only N-PILOT-RUN measures learned effects.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

import pairs
from pair_table import PairTable

HERE = Path(__file__).resolve().parent
TEXT = HERE.parent / "princeps-text"
sys.path.append(str(TEXT))
import candidates  # noqa: E402  (the N-TEXT byte-level BPE, on its synthetic vocabulary)

ADMITTED = {"span": pairs.SPAN, "dim": 256, "codes": 4096}
# Small enough that a chosen code shortens the error instead of lengthening it on unit-variance
# vectors, as the recorded initialized dictionary did. A fixture choice, not a fitted result.
DICTIONARY_STD = 0.4
WORDS = ("river", "field", "count", "total", "value", "node", "left", "right", "caf\xe9", "stra\xdfe",
         "the", "is", "not", "under", "again", "after")
FRAMES = (
    "{a} {b} the {c} {d}.\n",
    "def {a}({b}):\n    return {c} + {d}\n",
    '{{"{a}": "{b}", "n": [{n}, {m}], "{c}": "{d}"}}\n',
    "caf\xe9 {a}, \xa1{b}! {n}.{m} \xbd {c}\t {d}  \n",
)


CAVEATS = [
    "The vectors and dictionary are independent seeded noise, not model embeddings.",
    "The recorded initialized-model result (historical, unverified) has signed pairs raising total "
    "error by 0.67 to 0.95 percent against means, so passing here is no sign of a gain there.",
]


class Disposition(ValueError):
    pass


def tokenizer():
    return candidates.IndependentBpe(TEXT / "fixture" / "tokenizer.json", "fixture-bpe")


def development_blocks(seed, count, taken=frozenset()):
    """`count` completed 32-ID spans of seeded text, none of them in `taken`."""
    rng, encoder = random.Random(seed), tokenizer()
    blocks, seen, ids = [], set(taken), []
    while len(blocks) < count:
        parts = {name: rng.choice(WORDS) for name in "abcd"}
        text = rng.choice(FRAMES).format(n=rng.randrange(99), m=rng.randrange(99), **parts)
        ids += encoder.encode(text.encode("utf-8"))
        while len(ids) >= pairs.SPAN and len(blocks) < count:
            block, ids = tuple(ids[: pairs.SPAN]), ids[pairs.SPAN :]
            if block not in seen:
                seen.add(block)
                blocks.append(block)
    return blocks


def vectors(seed, dim, codes):
    """Seeded stand-ins for word vectors and a dictionary. Untrained by construction."""
    cache = {}

    def embed(ids):
        for i in set(ids) - cache.keys():
            cache[i] = np.random.default_rng([seed, int(i)]).normal(size=dim)
        return np.stack([cache[i] for i in ids])

    dictionary = DICTIONARY_STD * np.random.default_rng([seed, dim, codes]).normal(size=(codes, dim))
    return embed, dictionary.astype("<f4")


def _arm_outputs(tables, arm, target):
    """The level's contribution and codes. The sham does the signed work and adds nothing."""
    if arm == "omission":
        return np.zeros_like(target), np.zeros(pairs.SPAN // 2, dtype=int)
    table = tables["signed" if arm == "sham" else arm]
    labels = table.labels(target)
    out = table.lookup(labels)
    return (out * 0.0, np.zeros_like(labels)) if arm == "sham" else (out, labels)


def compare_pairs(blocks, embed, dictionary, transform=None):
    """Per arm: total error, swap error, spillover, changed swaps and code collisions."""
    projector = pairs.early_projector()
    turn = np.eye(dictionary.shape[1]) if transform is None else transform
    tables = {kind: PairTable(kind, dictionary @ turn) for kind in ("mean", "signed")}
    report = {arm: {"total_sse": 0.0, "swap_sse": 0.0, "spill_sse": 0.0, "unequal_swaps": 0,
                    "changed_swaps": 0, "collisions": 0, "equal_id_swaps": 0,
                    "equal_id_changes": 0, "codes": []} for arm in pairs.PAIR_ARMS}
    for ids in blocks:
        word = embed(ids) @ turn
        residual = word - projector @ word
        base = {arm: _arm_outputs(tables, arm, residual) for arm in pairs.PAIR_ARMS}
        for arm, row in report.items():
            row["total_sse"] += float(np.sum((base[arm][0] - residual) ** 2))
            row["codes"].append(base[arm][1].tolist())
        for start in pairs.AMBIGUOUS_STARTS:
            equal = ids[start] == ids[start + 1]
            # Earlier levels stay fixed: the exchange moves only this level's input.
            moved = residual + pairs.swap(word, start) - word
            untouched = np.ones(pairs.SPAN, dtype=bool)
            untouched[[start, start + 1]] = False
            for arm, row in report.items():
                out, labels = _arm_outputs(tables, arm, moved)
                changed = not np.array_equal(labels, base[arm][1])
                if equal:
                    row["equal_id_swaps"] += 1
                    row["equal_id_changes"] += changed
                    continue
                movement = out - base[arm][0]
                row["unequal_swaps"] += 1
                row["changed_swaps"] += changed
                row["collisions"] += not changed
                row["swap_sse"] += float(np.sum((movement - (moved - residual)) ** 2))
                row["spill_sse"] += float(np.sum(movement[untouched] ** 2))
    return report


def compare_cues(blocks, embed):
    """Order sensitivity and collisions of the cues on ambiguous swaps and whole reversals."""
    report = {arm: {"swap_sensitivity": 0.0, "collisions": 0, "spill_sensitivity": 0.0,
                    "reversal_sensitivity": 0.0, "unequal_swaps": 0} for arm in pairs.CUE_ARMS}
    other_starts = [i for i in range(0, pairs.SPAN - 1, 2) if i not in pairs.AMBIGUOUS_STARTS]
    for ids in blocks:
        rows = embed(ids)
        for arm, out in report.items():
            base = pairs.vector_cue(arm, rows)

            def moved(changed_rows):
                return float(np.linalg.norm(pairs.vector_cue(arm, changed_rows) - base))

            for start in pairs.AMBIGUOUS_STARTS:
                if ids[start] != ids[start + 1]:
                    distance = moved(pairs.swap(rows, start))
                    out["unequal_swaps"] += 1
                    out["swap_sensitivity"] += distance
                    out["collisions"] += distance < 1e-9
            out["spill_sensitivity"] += sum(moved(pairs.swap(rows, s)) for s in other_starts)
            out["reversal_sensitivity"] += moved(rows[::-1])
    return report


def decide(report, max_total_increase=0.0):
    """Signed pairs against the matched mean. A gain bought by losing other content is refused."""
    signed, mean, omission = report["signed"], report["mean"], report["omission"]
    reasons = []
    if not signed["swap_sse"] < mean["swap_sse"]:
        reasons.append("swap error does not improve on the matched mean")
    if signed["total_sse"] > mean["total_sse"] * (1 + max_total_increase):
        reasons.append("total error rises against the matched mean")
    if signed["total_sse"] > omission["total_sse"]:
        reasons.append("total error is worse than adding nothing")
    if signed["spill_sse"] > mean["spill_sse"]:
        reasons.append("unrelated positions move more")
    if signed["equal_id_changes"]:
        reasons.append("equal IDs change codes when exchanged")
    return reasons


def evaluate(*, dim, codes, blocks, seeds, max_total_increase=0.0, out=None):
    """`out` receives the last seed's disabled signed table, only for a candidate."""
    taken, runs, reasons, table = set(), [], [], None
    for seed in seeds:
        spans = development_blocks(seed, blocks, taken)
        taken.update(spans)
        embed, dictionary = vectors(seed, dim, codes)
        report = compare_pairs(spans, embed, dictionary)
        reasons += [f"seed {seed}: {r}" for r in decide(report, max_total_increase)]
        for row in report.values():
            row.pop("codes")
        digest = hashlib.sha256(json.dumps(spans).encode()).hexdigest()
        runs.append({"seed": seed, "blocks_sha256": digest, "pairs": report,
                     "cues": compare_cues(spans, embed)})
        table = PairTable("signed", dictionary)
    negative = bool(reasons) or not runs
    if out and not negative:
        Path(out).write_bytes(table.to_bytes())
    return {
        "evidence": "cpu-fixture",
        "shape": {"span": pairs.SPAN, "dim": dim, "codes": codes},
        "max_total_increase": max_total_increase,
        "runs": runs,
        "disposition": "negative" if negative else "candidate, disabled until N-PILOT-RUN",
        "reasons": reasons,
        "caveats": CAVEATS,
        # A table is only emitted, opt-in and disabled, for a candidate.
        "table_sha256": None if negative else table.digest,
    }


def scaling_claim(admitted, deployment):
    """A scaling claim needs the promising result repeated at a larger, deployment shape."""
    if admitted["disposition"] == "negative":
        raise Disposition("nothing promising to scale")
    if not deployment:
        raise Disposition("repeat at the deployment shape first")
    small, large = admitted["shape"], deployment["shape"]
    keys = ("dim", "codes")
    if any(large[k] < small[k] for k in keys) or all(large[k] == small[k] for k in keys):
        raise Disposition("the deployment shape must be larger and nowhere smaller")
    if deployment["disposition"] == "negative":
        raise Disposition("the result did not repeat at the deployment shape")
    return {"admitted": admitted["shape"], "deployment": deployment["shape"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dim", type=int, default=ADMITTED["dim"])
    parser.add_argument("--codes", type=int, default=ADMITTED["codes"])
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234, 1235, 1236])
    parser.add_argument("--out", type=Path, help="write a candidate's disabled table here")
    args = parser.parse_args(argv)
    print(json.dumps(evaluate(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
