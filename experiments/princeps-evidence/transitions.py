"""Per-pair before/after transitions, active sets and offers under unchanged truth."""

from dataclasses import dataclass

from counting import tally


@dataclass(frozen=True)
class Pair:
    """One common pair. `None` means that endpoint was never observed."""

    source: str
    before: bool | None
    after: bool | None
    offered: bool = True
    used: bool = False
    deadline_met: bool = True
    receipt: bool = True
    verified_exit: bool = False


def _endpoint(pair: Pair) -> bool | None:
    """Observed outcome after the offer. A hypothetical continuation earns nothing."""
    if not pair.deadline_met:
        return False
    if not pair.receipt:
        return None
    if pair.verified_exit:
        return pair.before
    return pair.after


def transitions(pairs: list[Pair]) -> dict:
    """Report endpoints, spoiled and repaired pairs, conditional rates and net gain."""
    before = [pair.before for pair in pairs]
    after = [_endpoint(pair) for pair in pairs]
    common = [(a, b) for a, b in zip(before, after) if a is not None and b is not None]
    right = [b for a, b in common if a]
    wrong = [b for a, b in common if not a]
    spoiled = right.count(False)
    repaired = wrong.count(True)
    return {
        "before": tally(before),
        "after": tally(after),
        "common": len(common),
        "spoiled": spoiled,
        "repaired": repaired,
        "retained_given_right": tally(right) if right else None,
        "repaired_given_wrong": tally(wrong) if wrong else None,
        "net_gain": (repaired - spoiled) / len(common) if common else None,
        "offer_unused": sum(pair.offered and not pair.used for pair in pairs),
        "verified_exits": sum(pair.verified_exit and pair.receipt for pair in pairs),
        "missed_deadlines": sum(not pair.deadline_met for pair in pairs),
        "absent_receipts": sum(not pair.receipt for pair in pairs),
    }


def active_sets(steps: list[dict[str, bool | None]], exits: dict[str, int]) -> list:
    """Count each step over the sources still active; an exited source is never imputed.

    `exits` maps a source to the step at which its exit was verified.
    """
    assigned = set().union(*steps) if steps else set()
    result = []
    for index, observed in enumerate(steps):
        active = {source for source in assigned if exits.get(source, len(steps)) > index}
        if observed.keys() - active:
            raise ValueError("an exited source cannot report a later checkpoint")
        result.append(tally(observed.get(source) for source in sorted(active)))
    return result


def cohorts(left: dict[str, bool | None], right: dict[str, bool | None]) -> dict:
    """Keep the joint correct-start set apart from each arm's own starts."""
    own = [sorted(source for source, start in arm.items() if start) for arm in (left, right)]
    return {"left": own[0], "right": own[1], "joint": sorted(set(own[0]) & set(own[1]))}
