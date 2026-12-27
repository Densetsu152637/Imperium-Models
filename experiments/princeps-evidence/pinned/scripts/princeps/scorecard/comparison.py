"""Score each rival only on its own declared, paired workload."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from statistics import mean

from capture import Observation
from manifest import Manifest, PRINCEPS, SUBJECTS, Unit
from quality import paired_quality


@dataclass(frozen=True)
class Pair:
    """One shared task, condition, seed and repeat for a rival comparison."""

    unit: Unit
    princeps: Observation
    rival: Observation


def verdict(results: list[str]) -> str:
    """Combine required verdicts without allowing one result to mask another."""
    if "fail" in results:
        return "fail"
    if "inconclusive" in results:
        return "inconclusive"
    return "pass"


def _task_means(pairs: list[Pair]) -> dict[str, tuple[Fraction, Fraction]]:
    grouped: dict[str, list[Pair]] = defaultdict(list)
    for pair in pairs:
        grouped[pair.unit.task].append(pair)
    return {
        task: (
            mean(Fraction(pair.princeps.quality) for pair in group),
            mean(Fraction(pair.rival.quality) for pair in group),
        )
        for task, group in grouped.items()
    }


def _dimension(
    means: dict[str, tuple[Fraction, Fraction]],
    tags: dict[str, str],
    coverage_minimums: dict[str, int],
    minimum_tasks: int,
) -> dict[str, object]:
    covered = {task: tag for task, tag in tags.items() if task in means}
    result = paired_quality([means[task] for task in covered], minimum_tasks)
    counts = Counter(covered.values())
    result["coverage"] = {tag: counts[tag] for tag in sorted(coverage_minimums)}
    shortfalls = [tag for tag, count in coverage_minimums.items() if counts[tag] < count]
    result["coverage_gaps"] = sorted(shortfalls)
    if shortfalls:
        result["verdict"] = "inconclusive"
    return result


def _quality(manifest: Manifest, rival: str, pairs: list[Pair]) -> dict[str, dict[str, object]]:
    means = _task_means(pairs)
    minimum = manifest.plan.minimum_tasks
    reference = manifest.plan.reference_language
    values = {
        subject: paired_quality(
            [points for task, points in means.items() if manifest.tasks[task].subject == subject],
            minimum,
        )
        for subject in SUBJECTS
    }
    languages = {task: item.language for task, item in manifest.tasks.items()}
    values["overall"] = _dimension(means, languages, manifest.plan.languages, minimum)
    values["multilingual"] = _dimension(
        means,
        {task: tag for task, tag in languages.items() if tag != reference},
        {tag: count for tag, count in manifest.plan.languages.items() if tag != reference},
        minimum,
    )
    if manifest.systems[rival].supports_vision:
        values["visual"] = _dimension(
            means,
            {task: item.image for task, item in manifest.tasks.items() if item.image is not None},
            manifest.plan.images,
            minimum,
        )
    return values


def _cost_side(observations: list[Observation]) -> tuple[dict[str, object], Fraction | None]:
    successes = sum(item.success for item in observations)
    total = sum((item.cost_usd for item in observations), Fraction())
    actual = sum((item.actual_usd for item in observations), Fraction())
    per_success = total / successes if successes else None
    return {
        "supported_units": len(observations),
        "successes": successes,
        "normalized_usd": str(total),
        "actual_usd": str(actual),
        "normalized_usd_per_success": None if per_success is None else str(per_success),
    }, per_success


def _cost(pairs: list[Pair]) -> dict[str, object]:
    princeps, princeps_per_success = _cost_side([pair.princeps for pair in pairs])
    rival, rival_per_success = _cost_side([pair.rival for pair in pairs])
    outcome = "inconclusive"
    if princeps_per_success is not None and rival_per_success is not None:
        outcome = "pass" if princeps_per_success < rival_per_success else "fail"
    return {"princeps": princeps, "rival": rival, "verdict": outcome}


def _elapsed(pairs: list[Pair]) -> dict[str, object]:
    jointly_solved = [pair for pair in pairs if pair.princeps.success and pair.rival.success]
    slower = [
        {"task": pair.unit.task, "condition": pair.unit.condition, "seed": pair.unit.seed,
         "repeat": pair.unit.repeat, "princeps_ms": pair.princeps.elapsed_ms,
         "rival_ms": pair.rival.elapsed_ms}
        for pair in jointly_solved if pair.princeps.elapsed_ms > pair.rival.elapsed_ms
    ]
    outcome = "fail" if slower else "pass"
    return {
        "supported_units": len(pairs),
        "joint_successes": len(jointly_solved),
        "joint_tasks": len({pair.unit.task for pair in jointly_solved}),
        "slower_successes": slower,
        "verdict": outcome if jointly_solved else "inconclusive",
    }


def _state(observations: list[Observation]) -> dict[str, object]:
    leaked = sorted(item.namespace for item in observations if item.reset == "leaked")
    unverified = sorted(item.namespace for item in observations if item.reset == "unverified")
    outcome = "fail" if leaked else "pass"
    if not leaked and (unverified or not observations):
        outcome = "inconclusive"
    return {
        "audited_units": len(observations),
        "leaked": leaked,
        "unverified": unverified,
        "verdict": outcome,
    }


def compare(
    manifest: Manifest, observations: dict[Unit, Observation], rival: str, mode: str
) -> dict[str, object]:
    """Evaluate each acceptance metric for one rival and comparison mode."""
    pairs = []
    for unit in sorted(observations):
        if unit.system != rival or unit.mode != mode:
            continue
        candidate_unit = replace(unit, system=PRINCEPS)
        if candidate_unit in observations:
            pairs.append(Pair(unit, observations[candidate_unit], observations[unit]))
    quality = _quality(manifest, rival, pairs)
    cost = _cost(pairs)
    elapsed = _elapsed(pairs)
    state = _state([
        record for unit, record in observations.items()
        if unit.mode == mode and unit.system in (PRINCEPS, rival)
    ])
    by_condition = Counter(pair.unit.condition for pair in pairs)
    checks = [entry["verdict"] for entry in (*quality.values(), cost, elapsed, state)]
    return {
        "verdict": verdict(checks),
        "tasks": len({pair.unit.task for pair in pairs}),
        "units": len(pairs),
        "excluded_tasks": manifest.systems[rival].exclusions,
        "visual_applicable": manifest.systems[rival].supports_vision,
        "unavailable_warm_for": [
            system_id for system_id in (PRINCEPS, rival)
            if manifest.systems[system_id].setups[mode].warm_cache is None
        ],
        "paired_conditions": {condition: by_condition[condition] for condition in ("cold", "warm")},
        "quality": quality,
        "cost": cost,
        "elapsed": elapsed,
        "reset": state,
    }
