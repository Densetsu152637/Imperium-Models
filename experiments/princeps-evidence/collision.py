"""Check versioned exclusion data and bind clearance to precisely the checked inputs."""

import hashlib
import json
import sys
from dataclasses import dataclass
from graphlib import TopologicalSorter
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
CHECKER_SOURCES = ("collision.py", "fingerprint.py", "provenance.py", "seal.py")
_PINNED_SOURCES: dict[str, str] | None = globals().get("_PINNED_SOURCES")
RECORD_FIELDS = {"id", "family", "ancestry", "category", "content", "ops", "edges"}
SCOPES = {
    "training": ("training", ("pretraining", "pilot_pretraining")),
    "development": ("evaluation", ("development_evaluation", "pilot_development")),
}
ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


class Collision(ValueError):
    """A source overlaps held-out material or a clearance no longer applies."""


def _import_checker_module(name: str) -> ModuleType:
    if _PINNED_SOURCES is None:
        expected = HERE / f"{name}.py"
        spec = find_spec(name)
        if spec is None or not spec.origin or Path(spec.origin).resolve() != expected.resolve():
            raise Collision(f"checker module {name} has unexpected origin")
    return import_module(name)


fingerprint = _import_checker_module("fingerprint")
provenance = _import_checker_module("provenance")
seal = _import_checker_module("seal")
_LOADED_SOURCE = fingerprint.imported_source(
    sys._getframe().f_code, __file__, globals().get("_PINNED_SOURCE"),
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checker_revision() -> str:
    """Fingerprint the exact modules used by the checker."""
    if provenance.fingerprint is not fingerprint or seal.fingerprint is not fingerprint:
        raise Collision("checker modules use different fingerprint dependencies")
    loaded = {
        "collision.py": _LOADED_SOURCE,
        "fingerprint.py": fingerprint._LOADED_SOURCE,
        "provenance.py": provenance._LOADED_SOURCE,
        "seal.py": seal._LOADED_SOURCE,
    }
    parts = []
    for name in CHECKER_SOURCES:
        data = loaded[name]
        if _PINNED_SOURCES is None:
            try:
                current = (HERE / name).read_bytes()
            except OSError as error:
                raise Collision(f"checker source {name} is unavailable after import") from error
            if current != data:
                raise Collision(f"checker source {name} changed after import")
        normalized = data.replace(b"\r\n", b"\n")
        parts.append(f"{name} {_sha256(normalized)}")
    return fingerprint.digest(parts)


def _record_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise Collision("duplicate JSON field in shard record")
        fields[name] = value
    return fields


def _records(shards: tuple[bytes, ...]) -> list[dict]:
    records = []
    for shard in shards:
        # Physical JSONL rows are delimited by LF, including on Windows.
        for line in shard.decode("utf-8").split("\n"):
            if not line.strip():
                continue
            record = json.loads(line, object_pairs_hook=_record_fields)
            if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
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
        if not entry["lines"]:
            raise Collision("sealed exclusion has a lexical gap; reseal with exact content coverage")


@dataclass(frozen=True)
class _Declaration:
    item: dict
    family: dict
    parents: tuple[str, ...]


def _bound_record(
    record: dict, entry: dict, split: str, bindings: dict[str, str],
    policy: provenance.ModelCorpusPolicy,
) -> _Declaration:
    identifier = record["id"]
    version, declared_id, item, family, signed_parents = json.loads(entry["material_binding"])
    storage = item["storage"]
    if storage["kind"] == "concatenate":
        parents = storage["parts"]
    elif storage["kind"] == "file":
        parents = storage["inputs"]
    else:
        raise Collision("unknown bound storage")
    if (
        version != "princeps-material/2" or declared_id != identifier
        or item["origin"] != record["category"] or item["family"] != record["family"]
        or family["partition"] != split or parents != entry.get("parents")
        or signed_parents != [[parent, bindings.get(parent)] for parent in parents]
        or any(item[key] != entry.get(key) for key in ("source", "revision", "licence", "transforms"))
    ):
        raise Collision(f"{identifier}: material binding does not match record or lineage")
    _require_content_and_form(record, item)
    _require_grant(record, entry, split, bindings[identifier], policy)
    return _Declaration(item, family, tuple(parents))


def _require_content_and_form(record: dict, item: dict) -> None:
    text, pin, form = record["content"], item["content"], item["form"]
    content = text.encode()
    if (
        _sha256(content) != pin["sha256"] or len(content) != pin["bytes"]
        or len(text.removesuffix("\n").split("\n")) != pin["rows"]
    ):
        raise Collision(f"{record['id']}: bound content differs")
    if form["kind"] == "plain_text":
        ops, edges = list(map(list, seal.PLAIN_TEXT)), []
    elif form["kind"] == "workflow":
        ops, edges = [list(pair) for pair in sorted(form["ops"].items())], form["edges"]
    else:
        raise Collision("unknown bound record form")
    if record["ops"] != ops or record["edges"] != edges:
        raise Collision(f"{record['id']}: bound workflow or plain-text form differs")


def _require_grant(
    record: dict, entry: dict, split: str, binding: str, policy: provenance.ModelCorpusPolicy,
) -> None:
    purpose, allowed_stages = SCOPES[split]
    stage = entry["stage"]
    if entry["permission_use"] != purpose or stage not in allowed_stages:
        raise Collision(f"{record['id']}: permission use or stage differs from partition")
    if (
        not provenance.REVISION.fullmatch(entry["revision"])
        or entry["licence"] not in provenance.OPEN_LICENSES
        or entry["source"].strip().lower() in {"", "unknown", "unavailable"}
    ):
        raise Collision(f"{record['id']}: incomplete immutable source rights")
    category = record["category"]
    if category == provenance.OPEN_MODEL_CORPUS:
        model = provenance.ModelCorpus(**entry["model_corpus"])
        if (
            model.fingerprint != binding or model.content_sha256 != _sha256(record["content"].encode())
            or any(entry[key] != getattr(model, key) for key in ("source", "revision", "licence"))
        ):
            raise Collision(f"{record['id']}: open model corpus identity differs")
        policy.require(model, stage)
    elif category in {"independent_human", "independent_synthetic"} and "model_corpus" not in entry:
        policy.require_exact(binding, purpose, stage)
    else:
        raise Collision(f"{record['id']}: ineligible scoped category {category}")


def _own_lineage(item: dict, family: dict) -> set[str]:
    keys = {
        f"family:{item['family']}", f"source:{item['source']}",
        f"content:{item['content']['sha256']}",
    }
    for kind in ("repository", "template", "near_duplicate"):
        if family[kind] is not None:
            keys.add(f"{kind}:{family[kind]}")
    if item["storage"]["kind"] == "file":
        keys.add(f"local:{item['storage']['path'].translate(ASCII_LOWER)}")
    return keys


def _scoped_lineage(records: dict[str, dict], lineage: dict, partition: dict, policy: provenance.ModelCorpusPolicy) -> None:
    if set(lineage) != set(records):
        raise Collision("scoped lineage must describe exactly the records checked")
    stages: dict[str, str] = {}
    for identifier, split in partition.items():
        stage = lineage[identifier]["stage"]
        if stages.setdefault(split, stage) != stage:
            raise Collision(f"{split} split mixes permission stages")
    bindings = {identifier: _sha256(entry["material_binding"].encode()) for identifier, entry in lineage.items()}
    declared = {
        identifier: _bound_record(record, lineage[identifier], partition[identifier], bindings, policy)
        for identifier, record in records.items()
    }
    graph = TopologicalSorter({identifier: item.parents for identifier, item in declared.items()})
    ancestors: dict[str, set[str]] = {}
    keys_by_id: dict[str, set[str]] = {}
    for identifier in graph.static_order():
        item = declared[identifier]
        record = records[identifier]
        parents = item.parents
        inherited = set(parents).union(*(ancestors[parent] for parent in parents))
        keys = _own_lineage(item.item, item.family).union(*(keys_by_id[parent] for parent in parents))
        if sorted(inherited) != lineage[identifier]["inputs"] or sorted(keys) != record["ancestry"]:
            raise Collision(f"{identifier}: bound resolved ancestry differs")
        _require_derived(record, item, records, partition)
        ancestors[identifier], keys_by_id[identifier] = inherited, keys


def _require_derived(record: dict, item: _Declaration, records: dict[str, dict], partition: dict) -> None:
    identifier = record["id"]
    for parent in item.parents:
        source = records[parent]
        if partition[parent] != partition[identifier]:
            raise Collision(f"{identifier}: lineage crosses partitions")
        if source["category"] == provenance.OPEN_MODEL_CORPUS and record["category"] != provenance.OPEN_MODEL_CORPUS:
            raise Collision(f"{identifier}: transformation concealed open model corpus ancestry")
        if tuple(map(tuple, source["ops"])) != seal.PLAIN_TEXT and item.item["form"]["kind"] == "plain_text":
            raise Collision(f"{identifier}: transformation concealed a workflow graph")
    storage = item.item["storage"]
    if storage["kind"] == "concatenate":
        if record["category"] == provenance.OPEN_MODEL_CORPUS and not any(
            records[parent]["category"] == provenance.OPEN_MODEL_CORPUS for parent in item.parents
        ):
            raise Collision(f"{identifier}: concatenation changed open model corpus ancestry")
        separator = "\n" if storage["join"] == "line_feed" else ""
        if separator.join(records[parent]["content"] for parent in item.parents) != record["content"]:
            raise Collision(f"{identifier}: bound concatenation differs")


def _observations(
    records: list[dict], lineage: dict, splits: dict[str, tuple[str, ...]],
    policy: provenance.ModelCorpusPolicy | None,
) -> dict[str, dict]:
    by_id = {record["id"]: record for record in records}
    sources = {identifier: _source(record, lineage) for identifier, record in by_id.items()}
    partition = {identifier: split for split, ids in splits.items() for identifier in ids}
    if policy is not None:
        _scoped_lineage(by_id, lineage, partition, policy)
    else:
        catalogue = {
            identifier: provenance.Material(identifier, record["category"], tuple(lineage[identifier].get("parents", ())))
            for identifier, record in by_id.items()
        }
        for identifier in by_id:
            provenance.admit(identifier, "pretraining", catalogue)
    return {identifier: seal.features(source) for identifier, source in sources.items()}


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


def _tokenizer_approval(binding: str | None, policy: provenance.ModelCorpusPolicy) -> str:
    if not isinstance(binding, str):
        raise Collision("missing scoped tokenizer binding")
    version, file = json.loads(binding)
    if version != "princeps-tokenizer/1" or not provenance.SHA256.fullmatch(file["sha256"]):
        raise Collision("invalid scoped tokenizer binding")
    identity = _sha256(binding.encode())
    policy.require_exact(identity, "build", "tokenizer")
    return identity


def check(
    shards: tuple[bytes, ...], lineage: dict, splits: dict[str, tuple[str, ...]], exclusion: dict,
    exclusion_digest: str, model_policy: provenance.ModelCorpusPolicy | None = None,
    tokenizer_binding: str | None = None,
) -> dict:
    """Clear exact inputs or raise. The receipt carries hashes and counts only."""
    revision = checker_revision()
    require_exclusion(exclusion, exclusion_digest)
    records = _records(shards)
    if set(splits) != set(SCOPES):
        raise Collision("both the training and development split manifests are required")
    assigned = [identifier for name in sorted(splits) for identifier in splits[name]]
    if sorted(assigned) != sorted(record["id"] for record in records):
        raise Collision("split manifests do not partition the shard records")
    _require_disjoint(_observations(records, lineage, splits, model_policy), splits, exclusion)
    body = {
        "shards": [_sha256(shard) for shard in shards],
        "lineage": fingerprint.digest(lineage),
        "splits": {name: fingerprint.digest(list(ids)) for name, ids in splits.items()},
        "exclusion_digest": exclusion_digest,
        "checker_revision": revision,
        "records": len(records),
    }
    if model_policy is not None:
        body["grant_sha256"] = model_policy.digest
        body["tokenizer_binding_sha256"] = _tokenizer_approval(tokenizer_binding, model_policy)
    return {**body, "receipt": fingerprint.digest(body)}


def verify(
    receipt: dict, shards: tuple[bytes, ...], lineage: dict,
    splits: dict[str, tuple[str, ...]], exclusion: dict, exclusion_digest: str,
    model_policy: provenance.ModelCorpusPolicy | None = None,
    tokenizer_binding: str | None = None,
) -> None:
    """Reject a clearance presented for anything other than what was checked."""
    current = check(shards, lineage, splits, exclusion, exclusion_digest, model_policy, tokenizer_binding)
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
    args = (shards, request["lineage"], request["splits"], exclusion, exclusion_digest, policy, request["tokenizer_binding"])
    if request["action"] == "build":
        receipt = check(*args)
    elif request["action"] == "verify":
        receipt = request["receipt"]
    else:
        raise Collision("unknown collision action")
    verify(receipt, *args)
    return receipt


def main(request: dict) -> None:
    """Run the scoped checker protocol without disclosing input data."""
    try:
        result = _protocol(request)
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        if isinstance(error, (Collision, provenance.Ineligible, seal.MissingProvenance)):
            message = str(error)
        else:
            message = "malformed collision input"
        print(message, file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main(json.load(sys.stdin.buffer))
