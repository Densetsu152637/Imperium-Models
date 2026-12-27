"""Normalize recorded resource charges with exact USD arithmetic."""

from dataclasses import dataclass
from fractions import Fraction

from inputs import commitment, integer, money, object_fields, require, string
from manifest import Rate


@dataclass(frozen=True)
class Window:
    """Represent an end-to-end or nested activity interval in milliseconds."""

    start: int
    end: int

    @property
    def elapsed(self) -> int:
        """Return wall time without counting overlapping activity twice."""
        return self.end - self.start

    def contains(self, inner: "Window") -> bool:
        """Check that another interval lies entirely within this one."""
        return self.start <= inner.start and inner.end <= self.end


@dataclass(frozen=True)
class Charge:
    """Hold one underlying billable allocation or invoice line."""

    identifier: str
    rate: str
    category: str
    backed_by: str | None
    window: Window | None
    quantity: int
    normalized_usd: Fraction
    actual_usd: Fraction
    evidence: str


def parse_window(start: object, end: object, label: str) -> Window:
    """Read a positive interval with nonnegative integer millisecond endpoints."""
    beginning = integer(start, f"{label} start")
    ending = integer(end, f"{label} end")
    require(ending > beginning, f"empty or reversed {label} interval")
    return Window(beginning, ending)


def parse_charge(value: object, prices: dict[str, Rate], workload: Window) -> Charge:
    """Normalize elapsed allocations and per-call invoices under their declared unit."""
    entry = object_fields(
        value, "id rate backed_by start_ms end_ms quantity actual_usd", "charge"
    )
    rate_id = string(entry["rate"], "rate identifier")
    require(rate_id in prices, "missing price for charge")
    rate = prices[rate_id]
    quantity = integer(entry["quantity"], "charge quantity", 1)
    window = None
    units = quantity
    if rate.category in ("compute", "memory"):
        window = parse_window(entry["start_ms"], entry["end_ms"], "allocation")
        require(workload.contains(window), "allocation outside its workload")
        if rate.category == "compute":
            require(quantity == 1, "compute quantity must describe one allocation")
        units *= window.elapsed
    else:
        require(entry["start_ms"] is None and entry["end_ms"] is None,
                "per-call invoices cannot also bill time")
    normalized = rate.usd * units
    actual = money(entry["actual_usd"], "actual spend")
    backed_by = entry["backed_by"]
    if normalized or actual:
        require(backed_by is None, "independent charge cannot also claim bundled billing")
        require(normalized > 0, "billable charge requires a positive normalized price")
    else:
        backed_by = string(backed_by, "charge backing identifier")
    return Charge(
        string(entry["id"], "underlying charge identifier"),
        rate_id,
        rate.category,
        backed_by,
        window,
        quantity,
        normalized,
        actual,
        commitment(entry),
    )


def _covers(window: Window, fragments: list[Window]) -> bool:
    cursor = window.start
    for fragment in sorted(fragments, key=lambda part: part.start):
        if fragment.start > cursor:
            return False
        cursor = max(cursor, fragment.end)
        if cursor >= window.end:
            return True
    return False


def require_billing(
    kind: str, window: Window, observed: tuple[Charge, ...], workload_charges: dict[str, Charge]
) -> None:
    """Require independently billable coverage or an explicit backed bundle."""
    allocations = []
    paid_call = False
    for charge in observed:
        if charge.backed_by is not None:
            require(charge.backed_by in workload_charges, "missing underlying bundle charge")
            anchor = workload_charges[charge.backed_by]
            require(anchor.backed_by is None, "bundle must reference an independent charge")
        else:
            anchor = charge
        if anchor.window is not None:
            require(anchor.window.start < window.end and window.start < anchor.window.end,
                    "allocation did not overlap activity")
            if anchor.category == "compute" or (kind == "memory" and anchor.category == "memory"):
                allocations.append(anchor.window)
        if anchor.category == "service":
            paid_call = True
        elif anchor.category == "tool" and kind in ("tool", "retrieval"):
            paid_call = True
    require(paid_call or _covers(window, allocations),
            "activity lacks a backing invoice or complete allocation span")


def unique_charges(charges: list[Charge]) -> dict[str, Charge]:
    """Deduplicate repeated matching records for the same underlying charge."""
    result: dict[str, Charge] = {}
    for charge in charges:
        if charge.identifier in result:
            require(result[charge.identifier] == charge, "conflicting duplicate charge")
        result[charge.identifier] = charge
    return result
