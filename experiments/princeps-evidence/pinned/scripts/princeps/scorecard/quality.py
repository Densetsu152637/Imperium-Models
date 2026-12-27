"""Compute predeclared task-weighted paired quality estimates."""

from fractions import Fraction
from math import sqrt
from statistics import mean, variance

QUALITY_FLOOR = Fraction(-3)
# At least five independent tasks means at least four degrees of freedom.
# This rounded-up two-sided t critical value is conservative at every allowed n.
T_CRITICAL = Fraction(2777, 1000)


def interval_verdict(center: Fraction, half_width_squared: Fraction) -> str:
    """Compare the unrounded paired interval against the noninferiority floor."""
    distance = center - QUALITY_FLOOR
    if distance >= 0 and distance ** 2 >= half_width_squared:
        return "pass"
    if distance < 0 and distance ** 2 > half_width_squared:
        return "fail"
    return "inconclusive"


def paired_quality(
    points: list[tuple[Fraction, Fraction]], minimum: int
) -> dict[str, object]:
    """Score equally weighted paired task means with a conservative 95% t interval."""
    count = len(points)
    result: dict[str, object] = {
        "tasks": count,
        "princeps_mean": None,
        "rival_mean": None,
        "difference": None,
        "interval": None,
        "verdict": "inconclusive",
    }
    if not points:
        return result
    princeps = mean(left for left, _ in points)
    rival = mean(right for _, right in points)
    difference = princeps - rival
    result.update(princeps_mean=float(princeps), rival_mean=float(rival),
                  difference=float(difference))
    if count >= minimum:
        gaps = [left - right for left, right in points]
        half_width_squared = T_CRITICAL ** 2 * variance(gaps) / count
        half_width = sqrt(half_width_squared)
        result["interval"] = [max(-100, float(difference) - half_width),
                              min(100, float(difference) + half_width)]
        result["verdict"] = interval_verdict(difference, half_width_squared)
    return result
