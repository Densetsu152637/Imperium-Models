"""Check versioned exclusion data and bind clearance to precisely the checked inputs."""

import hashlib
import json
import sys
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
        # Physical JSONL rows are delimited by LF, including on Windows.
        for line in shard.decode("utf-8").split("\n"):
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


def require_exclusion(exclusion: dict, exclusion_digest: str) -> None:
    """Require the complete externally pinned seal with fingerprints only."""
    if exclusion.get("version") != seal.VERSION:
        raise Collision("unknown exclusion manifest version")
    if fingerprint.digest(exclusion) != exclusion_digest:
        raise Collision("exclusion manifest differs from the sealed exclusion digest")
    if set(exclusion) != {"version", "entries"} or not isinstance(exclusion["entries"], list):
        raise Collision("malformed sealed exclusion manifest")
    for entry in exclusion["entries"]:
        if set(entry) != {"family", "ancestry", "lines", "workflow"}:
            raise Collision("malformed sealed exclusion fingerprints")
        if not isinstance(entry["family"], str) or not provenance.SHA256.fullmatch(entry["family"]):
            raise Collision("invalid held-out family fingerprint")
        for field in ("ancestry", "lines", "workflow"):
            values = entry[field]
            if not isinstance(values, list) or not all(
                isinstance(value, str) and provenance.SHA256.fullmatch(value) for value in values
            ):
                raise Collision(f"invalid held-out {field} fingerprints")


def _require_model_binding(record: dict, entry: dict, split: str, model: provenance.ModelCorpus) -> None:
    binding = entry.get("material_binding")
    if not isinstance(binding, str) or hashlib.sha256(binding.encode()).hexdigest() != model.fingerprint:
        raise Collision("open model corpus material fingerprint differs")
    version, identifier, item, family = json.loads(binding)
    storage = item["storage"]
    declared_parents = storage["parts"] if storage["kind"] == "concatenate" else storage["inputs"]
    if (
        version != "princeps-material/1" or identifier != record["id"]
        or item["origin"] != record["category"] or item["family"] != record["family"]
        or family["partition"] != split or declared_parents != entry.get("parents")
        or item["transforms"] != entry["transforms"]
        or item["content"]["sha256"] != model.content_sha256
        or any(item[key] != getattr(model, key) for key in ("source", "revision", "licence"))
    ):
        raise Collision("open model corpus binding does not match record or lineage")


def _material(record: dict, entry: dict, split: str) -> provenance.Material:
    if record["category"] != provenance.OPEN_MODEL_CORPUS:
        if entry.get("model_corpus") is not None:
            raise Collision("ordinary corpus record carries an open model corpus identity")
        return provenance.Material(record["id"], record["category"], tuple(entry.get("parents", ())))
    declared = entry.get("model_corpus")
    if not declared:
        raise Collision("missing open model corpus identity")
    model = provenance.ModelCorpus(**declared)
    _require_model_binding(record, entry, split, model)
    if any(entry.get(key) != getattr(model, key) for key in ("source", "revision", "licence")):
        raise Collision("open model corpus lineage identity differs")
    if hashlib.sha256(record["content"].encode()).hexdigest() != model.content_sha256:
        raise Collision("open model corpus content digest differs")
    return provenance.Material(
        record["id"], record["category"], tuple(entry.get("parents", ())), model_corpus=model,
    )


def _observations(
    records: list[dict], lineage: dict, splits: dict[str, tuple[str, ...]],
    policy: provenance.ModelCorpusPolicy | None,
) -> dict[str, dict]:
    sources = {record["id"]: _source(record, lineage) for record in records}
    partition = {identifier: split for split, ids in splits.items() for identifier in ids}
    catalogue = {
        record["id"]: _material(record, lineage[record["id"]], partition[record["id"]])
        for record in records
    }
    observed = {}
    for split, identifiers in splits.items():
        pilot = "pilot_pretraining" if split == "training" else "pilot_development"
        for identifier in identifiers:
            material = catalogue[identifier]
            stage = pilot if material.category == provenance.OPEN_MODEL_CORPUS else "pretraining"
            provenance.admit(identifier, stage, catalogue, policy)
            observed[identifier] = seal.features(sources[identifier])
    return observed


def _require_disjoint(observed: dict[str, dict], splits: dict, exclusion: dict) -> None:
    held_index = seal.FeatureIndex()
    for position, entry in enumerate(exclusion["entries"]):
        held_index.add(str(position), entry)
    for identifier, record in observed.items():
        match = next(held_index.matches(record), None)
        if match:
            raise Collision(f"{identifier} overlaps a held-out source by {', '.join(match[1])}")
    development_index = seal.FeatureIndex()
    for identifier in splits["development"]:
        development_index.add(identifier, observed[identifier])
    for identifier in splits["training"]:
        match = next(development_index.matches(observed[identifier]), None)
        if match:
            other, reasons = match
            raise Collision(f"{identifier} and {other} straddle the splits by {', '.join(reasons)}")


def check(
    shards: tuple[bytes, ...], lineage: dict, splits: dict[str, tuple[str, ...]], exclusion: dict,
    exclusion_digest: str, model_policy: provenance.ModelCorpusPolicy | None = None,
) -> dict:
    """Clear exact inputs or raise. The receipt carries hashes and counts only."""
    require_exclusion(exclusion, exclusion_digest)
    records = _records(shards)
    if set(splits) != {"training", "development"}:
        raise Collision("both the training and development split manifests are required")
    assigned = [identifier for name in sorted(splits) for identifier in splits[name]]
    if sorted(assigned) != sorted(record["id"] for record in records):
        raise Collision("split manifests do not partition the shard records")
    _require_disjoint(_observations(records, lineage, splits, model_policy), splits, exclusion)
    body = {
        "shards": [hashlib.sha256(shard).hexdigest() for shard in shards],
        "lineage": fingerprint.digest(lineage),
        "splits": {name: fingerprint.digest(list(ids)) for name, ids in splits.items()},
        "exclusion_digest": exclusion_digest,
        "checker_revision": checker_revision(),
        "records": len(records),
    }
    if model_policy is not None:
        body["grant_sha256"] = model_policy.digest
    return {**body, "receipt": fingerprint.digest(body)}


def verify(
    receipt: dict, shards: tuple[bytes, ...], lineage: dict,
    splits: dict[str, tuple[str, ...]], exclusion: dict, exclusion_digest: str,
    model_policy: provenance.ModelCorpusPolicy | None = None,
) -> None:
    """Reject a clearance presented for anything other than what was checked."""
    current = check(shards, lineage, splits, exclusion, exclusion_digest, model_policy)
    if receipt != current:
        changed = sorted(key for key in current if receipt.get(key) != current[key])
        raise Collision(f"reused or stale clearance: {', '.join(changed)} differ")


def _protocol(request: dict) -> dict:
    if request["checker_revision"] != checker_revision():
        raise Collision("checker revision differs from the trusted pin")
    exclusion, exclusion_digest = request["exclusion"], request["exclusion_digest"]
    require_exclusion(exclusion, exclusion_digest)
    if request["action"] == "preflight":
        return {"checker_revision": request["checker_revision"]}
    policy = provenance.ModelCorpusPolicy(
        request["grants"].encode("utf-8"), request["grant_sha256"], request["now_unix"],
    )
    shards = tuple(shard.encode("utf-8") for shard in request["shards"])
    args = (shards, request["lineage"], request["splits"], exclusion, exclusion_digest, policy)
    if request["action"] == "build":
        receipt = check(*args)
    elif request["action"] == "verify":
        receipt = request["receipt"]
    else:
        raise Collision("unknown collision action")
    verify(receipt, *args)
    return receipt


if __name__ == "__main__":
    try:
        result = _protocol(json.load(sys.stdin.buffer))
    except (ValueError, TypeError, KeyError) as error:
        # Never echo input text, raw paths or private checker data through this boundary.
        if isinstance(error, (Collision, provenance.Ineligible, seal.MissingProvenance)):
            message = str(error)
        else:
            message = "malformed collision input"
        print(message, file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
