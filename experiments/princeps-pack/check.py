"""Reject a historical packing count or coding bound presented as a measured deployment result.

Checks `index.json` beside this file, then every Git-tracked Markdown file. A block (a run of
non-blank lines) that carries a historical number is read together with the headings above it.
Standard library only.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

OVERHEADS = ("score_collection", "masks", "tables", "padding", "synchronization",
             "transport", "decode", "state_restoration")
# The archive holds CPU counts and bounds only, so no other kind or presentation is valid.
PRESENTATION = {"enumeration": "cpu-count", "bound": "theoretical-bound"}

# Counts this large are distinctive enough to recognise anywhere in the repository.
DISTINCTIVE = 10_000
# 8! is ordinary arithmetic elsewhere, so it is searched for only in this directory.
GENERIC = {math.factorial(8)}
LABEL = re.compile(r"CPU counts?|theoretical bounds?", re.IGNORECASE)
CLAIM = re.compile(
    r"\b(measured|measurements?|throughput|latency|speed-?up|faster|deploy\w*|"
    r"benchmark\w*|tokens?/s|tok/s|per second|GPU|CUDA|RTX)\b", re.IGNORECASE)
# A size in bits or bytes is a coding bound inside this directory, or beside the result's name.
NAMES_RESULT = re.compile(
    r"princeps-pack|constrained[- ]score|\b(?:score|choice)[- ]pack(?:ed|er|ing)\b", re.IGNORECASE)
SIZE = re.compile(r"\b\d[\d,]*[ -](?:bits?|bytes?)\b", re.IGNORECASE)


def check_index(index: dict) -> list[str]:
    errors = []
    if not index.get("numbers"):
        return ["index: no numbers"]
    for number in index["numbers"]:
        name = f"index: {number.get('id')}"
        kind = number.get("kind")
        if kind not in PRESENTATION:
            errors.append(f"{name}: kind {kind!r} is not an enumeration or a bound")
        elif number.get("presented_as") != PRESENTATION[kind]:
            errors.append(f"{name}: {kind} presented as {number.get('presented_as')!r}")
        includes = number.get("includes", {})
        if set(includes) != set(OVERHEADS) or not all(type(v) is bool for v in includes.values()):
            errors.append(f"{name}: `includes` must state true or false for {', '.join(OVERHEADS)}")
        if number.get("parity") != "cpu-choice":
            errors.append(f"{name}: parity is CPU choice parity only")
        if number.get("speed_claim") is not False:
            errors.append(f"{name}: a historical number cannot support a speed claim")
    return errors


def _spellings(value: int) -> str:
    grouped = f"{value:,}".split(",")
    return "[, _\u00a0\u202f]?".join(grouped)


def _bound_phrases(numbers: list[dict]) -> re.Pattern:
    """The indexed bounds as written with their units, recognisable anywhere."""
    units = {"bits per row": r"[ -]bits?\s+per\s+row",
             "bytes per 32 rows": r"[ -]bytes?\s+per\s+32[ -]rows"}
    phrases = [rf"{n['value']}{units[n['unit']]}" for n in numbers if n.get("unit") in units]
    return re.compile(rf"(?<![\d.,])(?:{'|'.join(phrases) or '(?!)'})", re.IGNORECASE)


def _sections(text: str) -> Iterator[tuple[str, str]]:
    """Each block with the `#` headings it stands under, its own included."""
    headings: list[tuple[int, str]] = []
    block: list[str] = []
    above: list[str] = []
    fenced = False
    for line in [*text.splitlines(), ""]:
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        heading = None if fenced else re.match(r" {0,3}(#{1,6})\s", line)
        if block and (heading or not line.strip()):
            yield "\n".join(block), "\n".join([*above, *block])
            block = []
        if heading:
            level = len(heading[1])
            headings = [h for h in headings if h[0] < level]
        if line.strip():
            if not block:
                above = [title for _, title in headings]
            block.append(line)
        if heading:
            headings.append((level, line))


def check_markdown(text: str, numbers: list[dict], in_pack: bool, name: str) -> list[str]:
    values = [n["value"] for n in numbers]
    phrase = _bound_phrases(numbers)
    counts = [_spellings(v) for v in values
              if v >= DISTINCTIVE and (in_pack or v not in GENERIC)]
    number = re.compile(rf"(?<![\d.])(?:{'|'.join(counts)})(?![\d]|\.\d)")
    errors = []
    for block, context in _sections(text):
        sized = SIZE.search(block) and (in_pack or NAMES_RESULT.search(context))
        if not (number.search(block) or phrase.search(block) or sized):
            continue
        claim = CLAIM.search(context)
        first = block.strip().splitlines()[0][:80]
        if claim:
            errors.append(f"{name}: historical number beside {claim.group(0)!r}: {first}")
        elif not LABEL.search(context):
            errors.append(f"{name}: historical number not labelled "
                          f"'CPU count' or 'theoretical bound': {first}")
    return errors


def check(root: Path = ROOT, pack: Path = HERE) -> list[str]:
    index = json.loads((pack / "index.json").read_text(encoding="utf-8"))
    errors = check_index(index)
    numbers = index.get("numbers", [])
    if not any(n["value"] >= DISTINCTIVE for n in numbers):
        return errors + ["index: no large count to search for"]
    listed = subprocess.run(["git", "ls-files", "-z", "--", "*.md"], cwd=root,
                            check=True, capture_output=True).stdout.decode("utf-8")
    for name in filter(None, listed.split("\0")):
        path = root / name
        if path.is_file():
            errors += check_markdown(path.read_text(encoding="utf-8"), numbers,
                                     path.resolve().is_relative_to(pack.resolve()), name)
    return errors


if __name__ == "__main__":
    failures = check()
    print("\n".join(failures) or "princeps-pack: no historical number presented as measured")
    sys.exit(1 if failures else 0)
