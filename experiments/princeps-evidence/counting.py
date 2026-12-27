"""Turn graded trajectories into counts with explicit, matched denominators."""

Count = list[int] | None


class CohortError(ValueError):
    """A reported cohort or denominator differs from the observations."""


def tally(outcomes) -> Count:
    """Return [passes, assigned], or withhold the estimate when any observation is missing."""
    values = list(outcomes)
    return None if None in values else [sum(value is True for value in values), len(values)]


def rate(count: Count) -> float | None:
    """A withheld or empty denominator has no rate."""
    return None if count is None or count[1] == 0 else count[0] / count[1]


def retention(trace: dict) -> bool | None:
    """Every required later checkpoint must pass."""
    later = trace["later"]
    return None if None in later else bool(later) and all(later)


def arm(traces: list[dict]) -> dict:
    """Count one arm, conditioning only the measures that require a correct start."""
    unknown = any(trace["initial"] is None for trace in traces)
    started = [trace for trace in traces if trace["initial"]]
    reversals = [trace["reversals"] for trace in traces]
    return {
        "initial": tally(trace["initial"] for trace in traces),
        "final": tally(trace["final"] for trace in traces),
        "retention": None if unknown else tally(map(retention, started)),
        "harmful": None if unknown else tally(
            trace["flip"] for trace in started if trace["flip_eligible"]
        ),
        "silent": None if None in reversals else [
            sum(pair[0] for pair in reversals), sum(pair[1] for pair in reversals)
        ],
        "updates": tally(outcome for trace in traces for outcome in trace["updates"]),
    }


def paired(left: dict[tuple, dict], right: dict[tuple, dict]) -> dict:
    """Compare two arms only on task-seed keys where both started correctly."""
    shared = left.keys() & right.keys()
    if any(left[key]["initial"] is None or right[key]["initial"] is None for key in shared):
        return {"keys": None, "retention": None, "harmful": None, "interval": "missing",
                "wins": None}
    keys = sorted(key for key in shared if left[key]["initial"] and right[key]["initial"])
    unchanged = [key for key in keys if left[key]["flip_eligible"] and right[key]["flip_eligible"]]
    kept = [tally(retention(arm_[key]) for key in keys) for arm_ in (left, right)]
    outcomes = [(retention(left[key]), retention(right[key])) for key in keys]
    seeds: dict[str, set[int]] = {}
    for task, seed in keys:
        if left[task, seed]["complete"] and right[task, seed]["complete"]:
            seeds.setdefault(task, set()).add(seed)
    if not keys:
        interval = "empty"
    elif None in kept:
        interval = "missing"
    elif any(len(seeds.get(task, ())) < 3 for task, _ in keys):
        interval = "per-seed"
    else:
        interval = "check-independent-source-support"
    return {
        "keys": [list(key) for key in keys],
        "retention": kept,
        "harmful": [tally(arm_[key]["flip"] for key in unchanged) for arm_ in (left, right)],
        "interval": interval,
        "wins": None if any(None in pair for pair in outcomes) else [
            outcomes.count((True, False)), outcomes.count((False, True))
        ],
    }


def panel(rows: list, grades: dict[str, dict]) -> list:
    """Summarize a pinned panel of [task, seed, left trace, right trace] rows."""
    left = {(task, seed): grades[trace] for task, seed, trace, _ in rows}
    right = {(task, seed): grades[trace] for task, seed, _, trace in rows}
    if len(left) != len(rows):
        raise CohortError("a task-seed key was assigned twice")
    return [arm(list(left.values())), arm(list(right.values())), paired(left, right)]


def verify_report(reported: list, rows: list, grades: dict[str, dict]) -> None:
    """Reject a claimed panel whose paired cohort or any denominator differs."""
    actual = panel(rows, grades)
    if reported != actual:
        wrong = [name for name, a, b in zip(("left", "right", "paired"), reported, actual) if a != b]
        raise CohortError(f"reported counts differ from the observations: {wrong}")


def missing_runs(assigned: set[tuple], observed: dict[tuple, dict]) -> list[tuple]:
    """List assigned runs with no record; an unassigned record is an error."""
    if observed.keys() - assigned:
        raise CohortError("observed a run that was never assigned")
    return sorted(assigned - observed.keys())
