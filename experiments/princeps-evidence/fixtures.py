"""Fictional source tasks for CI. None is a training example or an evaluation case."""

from seal import Source


def _source(identifier: str, family: str, content: str, ops: tuple, chain: bool = True) -> Source:
    nodes = tuple((f"{identifier}-{index}", op) for index, op in enumerate(ops))
    edges = tuple((nodes[0 if not chain else index][0], nodes[index + 1][0])
                  for index in range(len(nodes) - 1))
    return Source(identifier, family, (f"origin:{identifier}",), "independent_synthetic", content,
                  nodes, edges)


def sources() -> tuple[Source, ...]:
    """Eight unrelated sources with distinct content and workflow shapes."""
    return (
        _source("parser", "repo-kiln",
                "def widen(box, pad):\n    total = box + pad * 2\n    return total",
                ("read", "patch", "test")),
        _source("ledger", "repo-orchard",
                "The orchard ledger lists forty crates of pears.\nTwo crates were returned on Monday.",
                ("open", "sum", "report")),
        _source("tides", "almanac",
                "High water at the north pier arrives before noon.\nLow water follows six hours later.",
                ("search", "compare", "answer")),
        _source("lease", "contracts",
                "The tenant may renew once with written notice.\nRent stays fixed during the renewal term.",
                ("locate", "edit", "diff")),
        _source("relay", "sport",
                "Each relay team fields four runners.\nA dropped baton adds five seconds to the clock.",
                ("list", "rank", "announce")),
        _source("kiln", "craft",
                "Bisque firing runs at a lower heat than glaze firing.\nCooling takes a full night.",
                ("plan", "schedule", "confirm")),
        _source("choir", "music",
                "Rehearsal moves to the small hall on alternate weeks.\nBring the blue folder each time.",
                ("poll", "book", "notify")),
        _source("seed", "garden",
                "Sow the broad beans after the last hard frost.\nWater the bed every third morning.",
                ("measure", "sow", "record")),
    )
