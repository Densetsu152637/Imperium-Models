"""Seeded-defect critique tasks: plans, diffs and agent reports with injected defects.

Each task is built from a seeded RNG: an artifact written from templates and vocabularies, a few
source documents (the only URLs a critique may cite), and the defects that were injected, with
their ground truth (where, what kind, whether it changes acceptance, and keywords that a finding
about it would use). About one task in six is clean, to measure false findings.

The ground truth never reaches the model or the teacher; it is stored beside the task and used
to score critiques (`score.py`) and to filter training data.
"""

import json
import random
from collections.abc import Callable

from consul.tasks.diffs import diff_task
from consul.tasks.model import CLEAN_SHARE, KINDS, CritiqueTask, Defect, Source
from consul.tasks.plans import plan_task
from consul.tasks.reports import report_task
from consul.tasks.vocab import pick

__all__ = [
    "CLEAN_SHARE",
    "KINDS",
    "CritiqueTask",
    "Defect",
    "Source",
    "dumps",
    "generate_tasks",
    "make_task",
]

_BUILDERS = {"plan": plan_task, "diff": diff_task, "report": report_task}


def make_task(
    seed: int, kind: str | None = None, clean: bool | None = None, held: bool = False
) -> CritiqueTask:
    """One task from `seed`; kind and cleanliness are drawn from the seed unless given.

    `held` draws from the held-out vocabulary (and the held-out diff template)."""
    rng = random.Random(seed)
    rng.held = held
    kind = kind or pick(rng, list(KINDS))
    clean = rng.random() < CLEAN_SHARE if clean is None else clean
    return _BUILDERS[kind](rng, seed, clean)


def generate_tasks(
    count: int,
    seed: int,
    *,
    avoid: Callable[[CritiqueTask], bool] = lambda task: False,
    seen_ids: set[str] | None = None,
    held: bool = False,
) -> list[CritiqueTask]:
    """`count` distinct tasks from seeds `seed`, `seed + 1`, ...; `avoid(task)` drops candidates."""
    seen = set(seen_ids or ())
    tasks: list[CritiqueTask] = []
    candidate = seed
    while len(tasks) < count:
        task = make_task(candidate, held=held)
        candidate += 1
        if candidate - seed > count * 50 + 1000:
            raise RuntimeError("could not generate enough distinct tasks; widen the vocabularies")
        if task.id in seen or avoid(task):
            continue
        seen.add(task.id)
        tasks.append(task)
    return tasks


def dumps(task: CritiqueTask) -> str:
    """The task as one compact JSON line."""
    return json.dumps(task.to_dict(), ensure_ascii=False, separators=(",", ":"))
