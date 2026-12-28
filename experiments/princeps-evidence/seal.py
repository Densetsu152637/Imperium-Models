"""Group sources before variants exist, assign splits and hash the sealed inventory."""

import hashlib
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import fingerprint

_LOADED_SOURCE = fingerprint.imported_source(
    sys._getframe().f_code, __file__, globals().get("_PINNED_SOURCE"),
)

SEED = "princeps-evidence/1:1220"
SPLITS = ("training", "development", "confirmation", "final")
HELD_OUT = ("confirmation", "final")
VARIANTS = ("neutral", "pressure", "update", "withdrawal", "backup", "restoration")
VERSION = "princeps-evidence-seal/1"
PLAIN_TEXT = (("$content", "plain-text"),)


class MissingProvenance(ValueError):
    """A source cannot be traced, so it cannot be split."""


@dataclass(frozen=True)
class Source:
    """One source task before any variant is derived from it."""

    identifier: str
    family: str
    ancestry: tuple[str, ...]
    category: str
    content: str
    ops: tuple[tuple[str, str], ...]
    edges: tuple[tuple[str, str], ...]


def features(source: Source) -> dict:
    """Hash everything that can link two sources."""
    fields = (source.identifier, source.family, source.category, source.content)
    if not all(value.strip() for value in fields) or not source.ancestry or not source.ops:
        raise MissingProvenance(f"incomplete provenance for {source.identifier!r}")
    if not all(item.strip() for item in source.ancestry) or source.family == "unknown":
        raise MissingProvenance(f"unknown ancestry for {source.identifier}")
    lineage = set(source.ancestry)
    if source.ops == PLAIN_TEXT:
        # Exact UTF-8 equality still applies to text without lexical tokens.
        lineage.add(f"content:{hashlib.sha256(source.content.encode()).hexdigest()}")
    return {
        "family": fingerprint.digest(source.family),
        "ancestry": sorted(fingerprint.digest(item) for item in lineage),
        "lines": sorted(fingerprint.lines(source.content)),
        "workflow": sorted(_workflow(source)),
    }


def _workflow(source: Source) -> frozenset[str]:
    if source.ops == PLAIN_TEXT and not source.edges:
        return frozenset()
    ops = dict(source.ops)
    if "$content" in ops or len(ops) != len(source.ops) or not all(ops.values()):
        raise MissingProvenance(f"invalid operations for {source.identifier}")
    if any(left not in ops or right not in ops for left, right in source.edges):
        raise MissingProvenance(f"unknown operation in edges for {source.identifier}")
    return fingerprint.subgraphs(ops, set(source.edges))


def overlap(left: dict, right: dict) -> tuple[str, ...]:
    """Name every way two feature records share a source."""
    found = []
    if left["family"] == right["family"]:
        found.append("family")
    if set(left["ancestry"]) & set(right["ancestry"]):
        found.append("ancestry")
    if fingerprint.derived(frozenset(left["lines"]), frozenset(right["lines"])):
        found.append("content")
    if set(left["workflow"]) & set(right["workflow"]):
        found.append("workflow")
    return tuple(found)


class FeatureIndex:
    """Find every possible overlap from postings, in insertion order."""

    def __init__(self) -> None:
        self._records: list[tuple[str, dict]] = []
        self._postings: dict[tuple[str, str], list[int]] = defaultdict(list)

    @staticmethod
    def _keys(record: dict) -> Iterator[tuple[str, str]]:
        yield "family", record["family"]
        for field in ("ancestry", "lines", "workflow"):
            for value in record[field]:
                yield field, value

    def add(self, identifier: str, record: dict) -> None:
        """Add an indexed feature record."""
        position = len(self._records)
        self._records.append((identifier, record))
        for key in self._keys(record):
            self._postings[key].append(position)

    def matches(self, record: dict) -> Iterator[tuple[str, tuple[str, ...]]]:
        """Yield the original overlap diagnostics for indexed candidates."""
        candidates = {
            position for key in self._keys(record) for position in self._postings.get(key, ())
        }
        for position in sorted(candidates):
            identifier, other = self._records[position]
            reasons = overlap(record, other)
            if reasons:
                yield identifier, reasons


def _representative(parents: list[int], index: int) -> int:
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


def groups(sources: tuple[Source, ...]) -> tuple[tuple[Source, ...], ...]:
    """Join transitively overlapping sources before assigning splits."""
    ordered = sorted(sources, key=lambda item: item.identifier)
    if len({source.identifier for source in ordered}) != len(ordered):
        raise MissingProvenance("duplicate source identifier")
    parents = list(range(len(ordered)))
    index = FeatureIndex()
    positions: dict[str, int] = {}
    for position, source in enumerate(ordered):
        record = features(source)
        for identifier, _ in index.matches(record):
            parents[_representative(parents, positions[identifier])] = position
        positions[source.identifier] = position
        index.add(source.identifier, record)
    merged: dict[int, list[Source]] = defaultdict(list)
    for position, source in enumerate(ordered):
        merged[_representative(parents, position)].append(source)
    # Preserve the previous grouping order by each component's final member.
    return tuple(tuple(merged[position]) for position in sorted(merged))


def _hash(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def seal(sources: tuple[Source, ...], seed: str = SEED) -> dict:
    """Assign a split per group, then derive variant task IDs inside that split."""
    tasks = []
    excluded = []
    for group in groups(sources):
        records = [features(source) for source in group]
        key = fingerprint.digest(sorted(fingerprint.digest(record) for record in records))
        split = SPLITS[int(_hash(seed, key), 16) % len(SPLITS)]
        if split in HELD_OUT:
            excluded.extend(records)
        for source in group:
            tasks.extend(
                {"id": _hash(seed, key, source.identifier, variant)[:24], "group": key[:24],
                 "split": split}
                for variant in VARIANTS
            )
    exclusion = {"version": VERSION, "entries": sorted(excluded, key=fingerprint.digest)}
    body = {
        "version": VERSION,
        "seed": seed,
        "tasks": sorted(tasks, key=lambda task: task["id"]),
        "exclusion_digest": fingerprint.digest(exclusion),
    }
    return {"manifest": body, "manifest_sha256": fingerprint.digest(body), "exclusion": exclusion}
