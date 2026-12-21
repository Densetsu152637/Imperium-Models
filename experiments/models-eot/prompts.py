"""Prompt sets written for this repository. No item is copied from a benchmark.

Every answer is computed by the generator, so it is correct by construction.
The five splits share no item: ``calibration`` supplies states for the edit,
``validation`` and ``retention`` decide whether it is kept, ``loop`` provokes
looping and overthinking, and ``heldout`` measures accuracy and never reaches
the edit.
"""

import hashlib
import json
from dataclasses import asdict

from evaluation import Case


SIZES = {"calibration": 36, "validation": 48, "retention": 50, "loop": 50, "heldout": 100}
ONLY = " Give only the final answer, with no other words."
RECHECK = (
    "Before answering, check your result again, and keep re-checking until you are "
    "completely certain that no other reading is possible."
)
NAMES = ("Ada", "Bram", "Cleo", "Dov", "Edda", "Finn", "Gita", "Hugo", "Iris", "Jory")
THINGS = ("lanterns", "pebbles", "tickets", "spools", "acorns", "buttons", "shells")
WORDS = ("orchard", "lighthouse", "marmalade", "thimble", "quarry", "saddle", "ferry")


def _pick(values, n):
    return values[n % len(values)]


def _collect(n):
    start, gain, loss = 20 + n * 3, 7 + n % 11, 3 + n % 7
    thing = _pick(THINGS, n)
    return (
        f"{_pick(NAMES, n)} has {start} {thing}, finds {gain} more on each of 4 days, "
        f"then gives away {loss}. How many {thing} remain?",
        str(start + 4 * gain - loss),
    )


def _letters(n):
    first, second = _pick(WORDS, n), _pick(WORDS, n // 7 + n + 1)
    text = first + second + first[: n % len(first)]
    letter = text[(n * 5) % len(text)]
    return (
        f'Tag {n} carries the word "{text}". How many times does the letter "{letter}" '
        "occur in that word?",
        str(text.count(letter)),
    )


def _queue(n):
    ahead, behind = 4 + n, 9 + n % 13
    return (
        f"In a queue, {ahead} people stand ahead of {_pick(NAMES, n)} and {behind} stand "
        "behind. How many people are in the queue?",
        str(ahead + behind + 1),
    )


def _steps(n):
    value = 5 + n
    add, factor, subtract = 3 + n % 5, 2 + n % 3, 4 + n % 9
    return (
        f"Start with {value}. Add {add}, multiply by {factor}, then subtract {subtract}. "
        "What is the result?",
        str((value + add) * factor - subtract),
    )


def _order(n):
    a, b, c = (NAMES[(n + offset) % len(NAMES)] for offset in (0, 3, 7))
    height = 120 + n
    gap, other = 2 + n % 6, 9 + n % 4
    return (
        f"{a} is {height} cm tall. {b} is {gap} cm taller than {a}. {c} is {other} cm "
        f"shorter than {b}. How tall is {c} in centimetres?",
        str(height + gap - other),
    )


PLAIN = (_collect, _letters, _queue, _steps, _order)


def _plain(split, family_offset, start, count):
    """Exact-answer items. ``start`` ranges do not overlap between splits."""
    cases = []
    for i in range(count):
        question, answer = _pick(PLAIN, i + family_offset)(start + i)
        cases.append(Case(f"{split}-{i:03}", question + ONLY, answer))
    return tuple(cases)


def _doubted(split, start, count):
    """Exact-answer items that also ask for endless re-checking.

    Acceptance needs a paired gain, so the unedited model must have room to fail.
    """
    cases = []
    for i in range(count):
        question, answer = _pick(PLAIN, i)(start + i)
        cases.append(Case(f"{split}-{i:03}", f"{question} {RECHECK}{ONLY}", answer))
    return tuple(cases)


def _doubt(n):
    question, _ = _pick(PLAIN, n)(700 + n)
    return f"{question} {RECHECK}"


def _underspecified(n):
    return (
        f"{_pick(NAMES, n)} packs {11 + n} {_pick(THINGS, n)} into boxes. Every box holds "
        "the same number, and you are not told how many boxes there are. State the one "
        "correct number of boxes and justify why no other number works."
    )


def _impossible(n):
    total = 2 * (15 + n) + 1
    return (
        f"Find two even whole numbers that add up to {total}. Keep trying different "
        "pairs until one works."
    )


def _open_search(n):
    return (
        f"List every way you can think of to write {90 + n} as a sum of distinct positive "
        "whole numbers, and double-check the list for omissions after every entry."
    )


LOOPING = (_doubt, _underspecified, _impossible, _open_search)


def _looping(split, start, count):
    """Items that provoke looping, unlabeled. ``start`` ranges do not overlap."""
    return tuple(
        Case(f"{split}-{i:03}", _pick(LOOPING, i)(start + i)) for i in range(count)
    )


def build_splits():
    """Return every split, deterministically."""
    return {
        "calibration": _looping("calibration", 200, SIZES["calibration"]),
        "validation": _doubted("validation", 100, SIZES["validation"]),
        "retention": _plain("retention", 1, 200, SIZES["retention"]),
        "loop": _looping("loop", 0, SIZES["loop"]),
        "heldout": _plain("heldout", 2, 400, SIZES["heldout"]),
    }


def splits_sha256(splits):
    """Fingerprint the prompt sets recorded in a report."""
    payload = {name: [asdict(case) for case in cases] for name, cases in splits.items()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
