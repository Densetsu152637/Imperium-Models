"""Reject a historical packing count or coding bound presented as a measured deployment result.

Checks `index.json` beside this file, then every Git-tracked Markdown file for blocks (runs of
non-blank lines) that carry one of its large counts. Standard library only.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

OVERHEADS = ("score_collection", "masks", "tables", "padding", "synchronization",
             "transport", "decode", "state_restoration")
# The archive holds CPU counts and bounds only, so no other kind or presentation is valid.
PRESENTATION = {"enumeration": "cpu-count", "bound": "theoretical-bound"}

# Counts this large are distinctive enough to recognise anywhere in the repository.
DISTINCTIVE = 10_000
# 8! is ordinary arithmetic elsewhere in the repository, so it is searched for only in this directory.
GENERIC = {math.factorial(8)}
LABEL = re.compile(r"CPU counts?|theoretical bounds?", re.IGNORECASE)
CLAIM = re.compile(
    r"\b(measured|measurements?|throughput|latency|speed-?up|faster|deploy\w*|"
    r"benchmark\w*|tokens?/s|tok/s|per second|GPU|CUDA|RTX)\b", re.IGNORECASE)
# Inside this directory, sizes in bits or bytes are the coding bounds.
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


def check_markdown(text: str, values: list[int], in_pack: bool, name: str) -> list[str]:
    counts = [_spellings(v) for v in values
              if v >= DISTINCTIVE and (in_pack or v not in GENERIC)]
    number = re.compile(rf"(?<![\d.])(?:{'|'.join(counts)})(?![\d]|\.\d)")
    errors = []
    for block in re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n")):
        if not (number.search(block) or (in_pack and SIZE.search(block))):
            continue
        claim = CLAIM.search(block)
        first = block.strip().splitlines()[0][:80]
        if claim:
            errors.append(f"{name}: historical number beside {claim.group(0)!r}: {first}")
        elif not LABEL.search(block):
            errors.append(f"{name}: historical number not labelled "
                          f"'CPU count' or 'theoretical bound': {first}")
    return errors


def check(root: Path = ROOT, pack: Path = HERE) -> list[str]:
    index = json.loads((pack / "index.json").read_text(encoding="utf-8"))
    errors = check_index(index)
    values = [n["value"] for n in index.get("numbers", [])]
    if not any(v >= DISTINCTIVE for v in values):
        return errors + ["index: no large count to search for"]
    listed = subprocess.run(["git", "ls-files", "-z", "--", "*.md"], cwd=root,
                            check=True, capture_output=True).stdout.decode("utf-8")
    for name in filter(None, listed.split("\0")):
        path = root / name
        if path.is_file():
            errors += check_markdown(path.read_text(encoding="utf-8"), values,
                                     path.resolve().is_relative_to(pack.resolve()), name)
    return errors


if __name__ == "__main__":
    failures = check()
    print("\n".join(failures) or "princeps-pack: no historical number presented as measured")
    sys.exit(1 if failures else 0)
