"""The collision check data builders run against a versioned exclusion manifest.

A clearance is only as good as the bytes it looked at. The receipt binds the ordered
shard hashes, lineage, split manifests, exclusion digest and checker sources, and
`verify` repeats the whole check instead of trusting a presented receipt.
"""

import hashlib
import json
from pathlib import Path

import fingerprint
import provenance
import seal

HERE = Path(__file__).resolve().parent
CHECKER_SOURCES = ("collision.py", "fingerprint.py", "provenance.py", "seal.py")
RECORD_FIELDS = {"id", "family", "ancestry", "category", "content", "ops", "edges"}


class Collision(ValueError):
    """A training-side record overlaps a held-out source, or a clearance no longer applies."""


def checker_revision() -> str:
    """Fingerprint the checker so a changed rule voids earlier clearances."""
    parts = []
    for name in CHECKER_SOURCES:
        data = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        parts.append(f"{name} {hashlib.sha256(data).hexdigest()}")
    return fingerprint.digest(parts)


def _records(shards: tuple[bytes, ...]) -> list[dict]:
    records = []
    for shard in shards:
        for line in shard.decode("utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if set(record) != RECORD_FIELDS:
                raise Collision("shard record lacks required provenance fields")
            records.append(record)
    if not records or len({record["id"] for record in records}) != len(records):
        raise Collision("shards are empty or repeat a record")
    return records


def _source(record: dict, lineage: dict) -> seal.Source:
    entry = lineage.get(record["id"])
    if not entry or not entry.get("source") or not {"transforms", "inputs"} <= set(entry):
        raise Collision(f"missing source and transformation lineage for {record['id']}")
    for name, value in (("ancestry", record["ancestry"]), ("inputs", entry["inputs"])):
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise Collision(f"{name} of {record['id']} must be a list of strings")
    return seal.Source(
        record["id"], record["family"],
        (*record["ancestry"], entry["source"], *entry["inputs"]),
        record["category"], record["content"],
        tuple(map(tuple, record["ops"])), tuple(map(tuple, record["edges"])),
    )


def _require_sealed(exclusion: dict, exclusion_digest: str) -> None:
    if exclusion.get("version") != seal.VERSION:
        raise Collision("unknown exclusion manifest version")
    if fingerprint.digest(exclusion) != exclusion_digest:
        raise Collision("exclusion manifest differs from the sealed exclusion digest")


def check(
    shards: tuple[bytes, ...], lineage: dict, splits: dict[str, tuple[str, ...]], exclusion: dict,
    exclusion_digest: str,
) -> dict:
    """Clear the shards or raise. The receipt carries hashes and counts only.

    `exclusion_digest` is the value in the sealed manifest, held apart from `exclusion`.
    """
    _require_sealed(exclusion, exclusion_digest)
    records = _records(shards)
    if set(splits) != {"training", "development"}:
        raise Collision("both the training and development split manifests are required")
    assigned = [identifier for name in sorted(splits) for identifier in splits[name]]
    if sorted(assigned) != sorted(record["id"] for record in records):
        raise Collision("split manifests do not partition the shard records")
    catalogue = {
        record["id"]: provenance.Material(record["id"], record["category"]) for record in records
    }
    observed_by_id = {}
    for record in records:
        provenance.admit(record["id"], "pretraining", catalogue)
        observed = observed_by_id[record["id"]] = seal.features(_source(record, lineage))
        for held in exclusion["entries"]:
            reasons = seal.overlap(observed, held)
            if reasons:
                raise Collision(f"{record['id']} overlaps a held-out source by {', '.join(reasons)}")
    for left in splits["training"]:
        for right in splits["development"]:
            reasons = seal.overlap(observed_by_id[left], observed_by_id[right])
            if reasons:
                raise Collision(f"{left} and {right} straddle the splits by {', '.join(reasons)}")
    body = {
        "shards": [hashlib.sha256(shard).hexdigest() for shard in shards],
        "lineage": fingerprint.digest(lineage),
        "splits": {name: fingerprint.digest(list(ids)) for name, ids in splits.items()},
        "exclusion_digest": exclusion_digest,
        "checker_revision": checker_revision(),
        "records": len(records),
    }
    return {**body, "receipt": fingerprint.digest(body)}


def verify(
    receipt: dict, shards: tuple[bytes, ...], lineage: dict,
    splits: dict[str, tuple[str, ...]], exclusion: dict, exclusion_digest: str,
) -> None:
    """Reject a clearance presented for anything other than what was checked."""
    current = check(shards, lineage, splits, exclusion, exclusion_digest)
    if receipt != current:
        changed = sorted(key for key in current if receipt.get(key) != current[key])
        raise Collision(f"reused or stale clearance: {', '.join(changed)} differ")
