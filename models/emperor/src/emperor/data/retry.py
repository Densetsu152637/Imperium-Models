"""Retry rounds: prompts whose trace was rejected get another go with a different seed.

Round `k` lives in `<data_dir>/retry-k/` with the same layout as the main directory (prompts,
traces, rejects, judged), so generation, judging and resuming are the same code. The first pass
is never touched: a prompt is kept from the earliest round that produced a kept sample. The
pipeline runs each round as a teacher phase and then a judge phase, one model at a time.
"""

import json
from pathlib import Path

from emperor.data.generate import (
    ROUND_SEED_STEP,
    SEED_MASK,
)
from emperor.data.records import current
from emperor.data.shards import read_jsonl

DEFAULT_RETRIES = 2
NO_RETRY_REASONS = frozenset({"too_long"})


def round_dir(data_dir: Path, k: int) -> Path:
    """The directory of retry round `k`: the data directory itself for round 0."""
    return data_dir if k == 0 else data_dir / f"retry-{k}"


def retry_dirs(data_dir: Path) -> list[Path]:
    """Existing retry round directories, in round order."""
    found = [p for p in data_dir.glob("retry-*") if p.is_dir() and p.name[6:].isdigit()]
    return sorted(found, key=lambda p: int(p.name[6:]))


def kept_ids(directory: Path) -> set[str]:
    """The ids of samples in `directory` that the judge kept."""
    return {
        i
        for i, s in current(directory / "judged").items()
        if s.get("meta", {}).get("judge", {}).get("keep")
    }


def _round_complete(directory: Path) -> bool:
    prompts = directory / "prompts.jsonl"
    if not prompts.exists():
        return False
    ids = {r["id"] for r in read_jsonl(prompts)}
    finished = set(current(directory / "rejects")) | set(current(directory / "judged"))
    return ids <= finished


def prepare_round(data_dir: Path, k: int) -> int:
    """Write `retry-k/prompts.jsonl` from round k-1's failures; returns how many prompts it holds.

    Idempotent: once the file exists it is left alone, so a resumed run keeps the same prompts.
    Round k-1 must be complete (every prompt either judged or rejected); otherwise nothing is
    written and 0 is returned.
    """
    directory = round_dir(data_dir, k)
    target = directory / "prompts.jsonl"
    if target.exists():
        return sum(1 for _ in read_jsonl(target))
    previous = round_dir(data_dir, k - 1)
    if not _round_complete(previous):
        return 0
    won = set()
    for j in range(k):
        won |= kept_ids(round_dir(data_dir, j))
    # A prompt whose trace was too long is long by nature (pilots: 30 of 33 extra tries were too
    # long again); another round would pay for the same rejection.
    traced = set(current(previous / "traces"))
    too_long = {
        i
        for i, r in current(previous / "rejects").items()
        if r.get("reason") in NO_RETRY_REASONS and i not in traced  # not a stale reject
    }
    lines = []
    for record in read_jsonl(previous / "prompts.jsonl"):
        if record["id"] in won or record["id"] in too_long:
            continue
        record = {**record, "seed": (record["seed"] + ROUND_SEED_STEP) & SEED_MASK}
        lines.append(json.dumps(record, ensure_ascii=False))
    directory.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
    tmp.replace(target)
    return len(lines)
