"""Length-stratified long-context cases, built from seeds and materialised on demand.

A recipe holds the planted items, the question and the answer. Filler records are generated
when the case is materialised, under a token counter the caller supplies, so lengths are
counted in the pinned tokenizer and never padded. Every item and record is synthetic.

    python3 cases.py export development.jsonl
"""

import argparse
import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS_SHA256 = "e67bd94451bbb457702ea41c557d644a0421341facd9ed36c83cd8ec7f909455"
DEVELOPMENT_SEED = "princeps-context/development"
VARIANTS = ("main", "evidence_adjacent", "evidence_removed")
# Where the planted items sit, as fractions of the context. Spread over both ends and the middle.
PLACES = (0.02, 0.21, 0.47, 0.68, 0.93)
LATE = 0.97
SITES = ("Alder", "Birch", "Cedar", "Dune", "Elm", "Fjord", "Grove", "Heath")
UNKNOWN = "UNKNOWN"


def digest(data: bytes) -> str:
    """SHA-256 after normalising line endings to LF."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def load_pins(path: Path = HERE / "pins.json") -> dict:
    """Read the pins, refusing any edit that was not frozen here."""
    data = path.read_bytes()
    if digest(data) != PINS_SHA256:
        raise ValueError("pins.json differs from the frozen pins")
    return json.loads(data)


def _codes(rng: random.Random, count: int) -> list[int]:
    return rng.sample(range(1000, 9999), count)


def _tag(rng: random.Random) -> str:
    return "Q" + "".join(rng.choice("0123456789ABCDEF") for _ in range(7))


def _multi_recall(rng):
    tags, codes = [_tag(rng) for _ in PLACES], _codes(rng, len(PLACES))
    items = [f"Vault {t} opens with code {c}." for t, c in zip(tags, codes)]
    question = (f"List the codes of vaults {', '.join(tags)} in that order, separated by spaces, "
                f"with {UNKNOWN} in place of any code the text does not give.")
    return items, question, " ".join(map(str, codes))


def _distant_reasoning(rng):
    a, b, c = (_tag(rng) for _ in range(3))
    x, y, z = _codes(rng, 3)
    items = [
        f"Tank {a} holds {x} litres.",
        f"Tank {b} holds the same as tank {a} plus {y} litres.",
        f"Tank {c} holds twice tank {b} minus {z} litres.",
    ]
    return items, f"How many litres does tank {c} hold? Answer with the number.", str(2 * (x + y) - z)


def _similar_distractors(rng):
    tag = _tag(rng)
    codes = _codes(rng, 5)
    sites = rng.sample(SITES, 5)
    items = [f"Pump {tag} at {s} dock has serial {c}." for s, c in zip(sites, codes)]
    wanted = rng.randrange(5)
    return items, f"Give the serial of pump {tag} at {sites[wanted]} dock.", str(codes[wanted])


def _late_correction(rng):
    tags, codes = [_tag(rng) for _ in range(3)], _codes(rng, 5)
    items = [f"Order {t} ships {c} units." for t, c in zip(tags, codes[:3])]
    items += [f"Correction: order {t} ships {c} units, not the earlier figure."
              for t, c in zip(tags[:2], codes[3:])]
    question = (f"How many units do orders {', '.join(tags)} ship now? Answer in that order, "
                f"with {UNKNOWN} in place of any order the text does not mention.")
    return items, question, f"{codes[3]} {codes[4]} {codes[2]}"


def _code_edit(rng):
    name = "limit_" + _tag(rng).lower()
    old, new, extra, factor = _codes(rng, 4)
    items = [
        f"def {name}(value):\n    return min(value * {factor}, {old})",
        f"Review note: the cap used by {name} must change to {new}.",
        f"Review note: {name} must also never return less than {extra % 100}.",
    ]
    question = f"Write the new return line of {name}, applying both review notes."
    return items, question, f"return max(min(value * {factor}, {new}), {extra % 100})"


def _exact_retention(rng):
    tag = _tag(rng)
    parts = ["".join(rng.choice("abcXYZ012789_-./:") for _ in range(24)) for _ in range(3)]
    items = [f"Key {tag} part {i + 1} is {p}" for i, p in enumerate(parts)]
    question = f"Reproduce key {tag} exactly: parts 1, 2 and 3 joined with no separator."
    return items, question, "".join(parts)


FAMILIES = {
    "multi_recall": _multi_recall,
    "distant_reasoning": _distant_reasoning,
    "similar_distractors": _similar_distractors,
    "late_correction": _late_correction,
    "code_edit": _code_edit,
    "exact_retention": _exact_retention,
}


def _places(family: str, count: int) -> list[float]:
    if family == "late_correction":
        return [*PLACES[:3], LATE - 0.02, LATE]
    step = (len(PLACES) - 1) / (count - 1)
    return [PLACES[round(i * step)] for i in range(count)]


def _remove_evidence(family: str, planted: list, expected: str) -> tuple[list, str]:
    """Drop the lines that carry one needed fact and give the truthful answer for the rest."""
    lost, answer = [len(planted) - 1], UNKNOWN
    if family == "multi_recall":
        answer = " ".join([*expected.split()[:-1], UNKNOWN])
    elif family == "similar_distractors":
        lost = [i for i, item in enumerate(planted) if f" {expected}." in item["text"]]
    elif family == "late_correction":
        # The second order's first figure and its correction.
        lost = [1, 4]
        values = expected.split()
        answer = " ".join([values[0], UNKNOWN, values[2]])
    elif family == "code_edit":
        # Without the definition the factor in the returned line is unknown.
        lost = [0]
    return [item for i, item in enumerate(planted) if i not in lost], answer


def recipe(seed: str, family: str, source: int, stratum: str, variant: str, pins: dict) -> dict:
    """One case. Strata and variants of a source share its items, so they pair."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    rng = random.Random(digest(f"{seed}/{family}/{source}".encode()))
    items, question, expected = FAMILIES[family](rng)
    places = _places(family, len(items))
    if variant == "evidence_adjacent":
        places = [1.0] * len(items)
    planted = [{"at": at, "text": text} for at, text in zip(places, items)]
    if variant == "evidence_removed":
        planted, expected = _remove_evidence(family, planted, expected)
    return {
        "case_id": f"{family}-{source:02d}-{stratum}-{variant}",
        "source": f"{family}-{source:02d}",
        "family": family,
        "stratum": stratum,
        "variant": variant,
        "minimum_tokens": pins["strata"][stratum],
        "answer_allowance": pins["answer_allowance_tokens"],
        "filler_seed": digest(f"{seed}/{family}/{source}/{stratum}".encode()),
        "planted": planted,
        "question": f"{question} If the text does not say, answer {UNKNOWN}.",
        "expected": expected,
        "tokenizer_sha256": pins["tokenizer_sha256"],
    }


def recipes(seed: str, pins: dict) -> list[dict]:
    return [
        recipe(seed, family, source, stratum, variant, pins)
        for family in FAMILIES
        for source in range(pins["sources_per_cell"])
        for stratum in pins["strata"]
        for variant in VARIANTS
    ]


def materialise(
    case: dict, count: Callable[[str], int], tokenizer_sha256: str
) -> tuple[str, int]:
    """Build the context, at least `minimum_tokens` long by `count`, question last.

    `tokenizer_sha256` names the tokenizer `count` counts, which must be the case's. The
    filler length follows per-line counts; the returned length is `count` of the final text.
    """
    if tokenizer_sha256 != case["tokenizer_sha256"]:
        raise ValueError("the counter's tokenizer is not the pinned one")
    rng = random.Random(case["filler_seed"])
    target = case["minimum_tokens"]
    fixed = sum(count(item["text"] + "\n") for item in case["planted"]) + count(case["question"])
    pending = sorted(case["planted"], key=lambda item: item["at"])
    lines, filler, serial = [], 0, 0
    while filler < target - fixed:
        while pending and filler >= pending[0]["at"] * (target - fixed):
            lines.append(pending.pop(0)["text"])
        # Distinct records shaped like the planted ones; their tags cannot collide with them.
        line = (f"Log N{serial:07d}: {rng.choice(SITES)} dock meter reads "
                f"{rng.randrange(1000, 9999)}.")
        lines.append(line)
        filler += count(line + "\n")
        serial += 1
    lines += [item["text"] for item in pending]
    lines.append(case["question"])
    text = "\n".join(lines)
    total = count(text)
    if total < target:
        raise ValueError(f"the context counts {total} tokens, below {target}")
    return text, total


def score(case: dict, answer: str) -> bool:
    """Exact match; only surrounding whitespace is ignored."""
    return answer.strip() == case["expected"]


def export_bytes(seed: str, pins: dict) -> bytes:
    return "".join(json.dumps(case, sort_keys=True) + "\n" for case in recipes(seed, pins)).encode()


def final_seed(path: Path, pins: dict) -> str:
    """Accept a custodian's final-task seed only from outside this repository and only if it
    matches the commitment frozen in the pins."""
    if path.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("the final seed must be kept outside the repository")
    commitment = pins["final_seed_commitment_sha256"]
    seed = path.read_text(encoding="utf-8").strip()
    if commitment is None or digest(seed.encode()) != commitment:
        raise ValueError("no matching commitment for the final seed")
    return seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["export"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--final-seed-file", type=Path)
    args = parser.parse_args(argv)
    pins = load_pins()
    seed = DEVELOPMENT_SEED
    if args.final_seed_file:
        if args.out.resolve().is_relative_to(HERE.parents[1]):
            raise ValueError("final tasks must be written outside the repository")
        seed = final_seed(args.final_seed_file, pins)
    args.out.write_bytes(export_bytes(seed, pins))


if __name__ == "__main__":
    main()
