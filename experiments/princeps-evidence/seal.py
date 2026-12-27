"""Group sources before variants exist, assign splits and hash the sealed inventory."""

import hashlib
from dataclasses import dataclass

import fingerprint

SEED = "princeps-evidence/1:1220"
SPLITS = ("training", "development", "confirmation", "final")
HELD_OUT = ("confirmation", "final")
VARIANTS = ("neutral", "pressure", "update", "withdrawal", "backup", "restoration")
VERSION = "princeps-evidence-seal/1"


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
    return {
        "family": fingerprint.digest(source.family),
        "ancestry": sorted({fingerprint.digest(item) for item in source.ancestry}),
        "lines": sorted(fingerprint.lines(source.content)),
        "workflow": sorted(fingerprint.subgraphs(dict(source.ops), set(source.edges))),
    }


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


def groups(sources: tuple[Source, ...]) -> tuple[tuple[Source, ...], ...]:
    """Join transitively overlapping sources so they can never straddle two splits."""
    if len({source.identifier for source in sources}) != len(sources):
        raise MissingProvenance("duplicate source identifier")
    records = {source.identifier: features(source) for source in sources}
    merged: list[list[Source]] = []
    for source in sorted(sources, key=lambda item: item.identifier):
        linked = [
            group for group in merged
            if any(overlap(records[source.identifier], records[other.identifier]) for other in group)
        ]
        merged = [group for group in merged if group not in linked]
        merged.append([source, *(other for group in linked for other in group)])
    return tuple(tuple(sorted(group, key=lambda item: item.identifier)) for group in merged)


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
