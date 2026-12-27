"""The paired uncertainty rules of the pilot protocol.

Two separate rules apply. A paired bootstrap over source groups then seeds describes
the difference. Decisions on protected endpoints use conservative exact-binomial
bounds at 0.05/(2K) across the frozen family of K tests.
"""

import math
import random

BOOTSTRAP_SEED = 1220
DRAWS = 10_000
MINIMUM_TAIL_DRAWS = 10
MINIMUM_SOURCES = 30
MINIMUM_SEEDS = 3


def nearest_rank(ordered: list[float], quantile: float) -> float:
    """Nearest empirical rank, clipped to the sample range."""
    rank = math.ceil(quantile * len(ordered))
    return ordered[min(max(rank, 1), len(ordered)) - 1]


def draws_for(alpha: float) -> int:
    """Raise the draw count until each tail holds at least ten draws."""
    return max(DRAWS, math.ceil(MINIMUM_TAIL_DRAWS / (alpha / 2)))


def bootstrap(
    cells: dict[str, dict[int, tuple[float, float]]], alpha: float = 0.05, family: int = 1,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Resample sources, then seeds within a source, with arms co-resampled.

    `cells[source][seed]` is the (candidate, comparator) outcome. Intervals are in
    percentage points. Too few seeds withholds the interval.
    """
    flat = [pair for seeds in cells.values() for pair in seeds.values()]
    report = {
        "sources": len(cells),
        "pairs": len(flat),
        "wins": sum(a > b for a, b in flat),
        "losses": sum(a < b for a, b in flat),
        "difference": None,
        "interval": None,
        "draws": 0,
        "per_seed": None,
        "supported": False,
    }
    if not flat:
        return report
    report["difference"] = 100 * sum(a - b for a, b in flat) / len(flat)
    if any(len(seeds) < MINIMUM_SEEDS for seeds in cells.values()):
        labels = sorted({item for seeds in cells.values() for item in seeds})
        report["per_seed"] = {
            item: [a - b for _, seeds in sorted(cells.items()) if item in seeds
                   for a, b in [seeds[item]]]
            for item in labels
        }
        return report
    tail = alpha / family
    draws = draws_for(tail)
    generator = random.Random(seed)
    groups = [[a - b for _, (a, b) in sorted(cells[source].items())] for source in sorted(cells)]
    samples = []
    for _ in range(draws):
        total, size = 0.0, 0
        for group in generator.choices(groups, k=len(groups)):
            total += sum(generator.choices(group, k=len(group)))
            size += len(group)
        samples.append(100 * total / size)
    samples.sort()
    report.update(
        draws=draws,
        interval=[nearest_rank(samples, tail / 2), nearest_rank(samples, 1 - tail / 2)],
        supported=len(cells) >= MINIMUM_SOURCES and len(set(samples)) > 1,
    )
    return report


def _cdf(trials: int, limit: int, probability: float) -> float:
    log_p, log_q = math.log(probability), math.log1p(-probability)
    head = math.lgamma(trials + 1)
    return math.fsum(
        math.exp(head - math.lgamma(k + 1) - math.lgamma(trials - k + 1)
                 + k * log_p + (trials - k) * log_q)
        for k in range(limit + 1)
    )


def upper_limit(successes: int, trials: int, tail: float) -> float:
    """Exact (Clopper-Pearson) upper binomial limit, by bisection."""
    if successes >= trials:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        if _cdf(trials, successes, middle) <= tail:
            high = middle
        else:
            low = middle
    return high


def paired_bounds(wins: int, losses: int, pairs: int, tail: float) -> tuple[float, float]:
    """lower(win) - upper(loss) and upper(win) - lower(loss), in percentage points."""
    if pairs < 1 or min(wins, losses) < 0 or wins + losses > pairs or not 0 < tail < 0.5:
        raise ValueError("invalid paired counts or tail")
    lower = lambda count: 1 - upper_limit(pairs - count, pairs, tail)
    return (
        100 * (lower(wins) - upper_limit(losses, pairs, tail)),
        100 * (upper_limit(wins, pairs, tail) - lower(losses)),
    )


def family_tail(tests: int) -> float:
    """The per-tail level of the conservative screen."""
    return 0.05 / (2 * tests)


def decide(interval: tuple[float, float] | None, floor: float) -> str:
    """Pass at or above the floor, fail wholly below it, otherwise inconclusive."""
    if interval is None:
        return "inconclusive"
    if interval[1] < floor:
        return "fail"
    return "pass" if interval[0] >= floor else "inconclusive"
