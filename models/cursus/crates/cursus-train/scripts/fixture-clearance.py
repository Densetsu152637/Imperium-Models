"""Issue fictional ordinary and scoped receipts using the release collision checker."""
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[5] / "experiments" / "princeps-evidence"))
import collision
import fingerprint
import seal

D1, D2, D3 = (digit * 64 for digit in "123")
IDS = ((1, 2, 3, 4), (4, 6, 2), (5, 7, 8, 9, 6), (1, 11, 13))
REVISION = "a" * 40


def compact(value):
    """Serialize the shared Python/Rust wire representation."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha(value):
    """Hash bytes just as the checker hashes exact, presented objects."""
    return hashlib.sha256(value).hexdigest()


def ordinary_sources(records):
    """Describe the fixed fictional ordinary record tree independently of any Rust fixture."""
    lineage, sources = {}, []
    for record in records:
        identifier = record["id"]
        parent, archive = f"root-{identifier}", f"archive-{identifier}"
        origin = f"source-{identifier}"
        lineage[identifier] = {
            "source": origin, "transforms": ["assemble-v1"], "inputs": [parent, archive],
        }
        for name, ancestry in ((origin, [parent, archive]), (parent, []), (archive, [])):
            sources.append({
                "id": name, "revision": "fixture-1", "sha256": sha(name.encode()),
                "origin": "independent_synthetic", "rights": "cc0-1.0", "ancestry": ancestry,
                "transform": "assemble-v1", "provenance_sha256": D1, "clearance_sha256": D2,
            })
    return lineage, sources


def scoped_records(records, model_text):
    """Prepare a checker request with actual scope, rights, parent and tokenizer approvals."""
    lineage, sources, entries = {}, [], []
    inherited_keys = {}
    for index, record in enumerate(records):
        identifier = record["id"]
        source = f"source-{identifier}"
        kind = "open_model_corpus" if model_text and index == 2 else "independent_human"
        split = "development" if index == len(records) - 1 else "training"
        use, stage = ("evaluation", "pilot_development") if split == "development" else (
            "training", "pilot_pretraining",
        )
        parents = ["current"] if index == 2 else []
        content = record["content"].encode()
        path = f"fictional/{identifier}.txt"
        item = {
            "origin": kind, "source": source, "revision": REVISION, "licence": "CC0-1.0",
            "family": record["family"], "transforms": ["assemble-v1"],
            "storage": {"kind": "file", "path": path, "inputs": parents},
            "content": {"sha256": sha(content), "bytes": len(content), "rows": 1},
            "form": {"kind": "plain_text"},
        }
        family = {"partition": split, "repository": None, "template": None, "near_duplicate": None}
        parent_digests = [[parent, sha(lineage[parent]["material_binding"].encode())] for parent in parents]
        binding = compact(["princeps-material/2", identifier, item, family, parent_digests])
        identity = sha(binding.encode())
        keys = {f"family:{record['family']}", f"source:{source}", f"content:{sha(content)}", f"local:{path}"}
        keys.update(key for parent in parents for key in inherited_keys[parent])
        inherited_keys[identifier] = keys
        record.update({"category": kind, "ancestry": sorted(keys), "ops": [list(seal.PLAIN_TEXT[0])]})
        entry = {"fingerprint": identity, "permission_use": use, "stage": stage, "expires_unix": 100}
        lineage[identifier] = {
            "source": source, "revision": REVISION, "licence": "CC0-1.0",
            "transforms": item["transforms"], "parents": parents, "inputs": parents,
            "stage": stage, "permission_use": use, "material_binding": binding,
        }
        if kind == "open_model_corpus":
            metadata = {"source": source, "revision": REVISION, "licence": "CC0-1.0", "content_sha256": sha(content)}
            entry["model_corpus"] = metadata
            lineage[identifier]["model_corpus"] = {"fingerprint": identity, **metadata}
        entries.append(entry)
        sources.append({
            "id": source, "revision": REVISION, "sha256": sha(content),
            "origin": "open_model_written" if kind == "open_model_corpus" else "open_human_written",
            "rights": "cc0-1.0", "ancestry": [f"source-{parent}" for parent in parents],
            "transform": "assemble-v1", "provenance_sha256": identity, "clearance_sha256": D2,
        })
    tokenizer = compact(["princeps-tokenizer/1", {"sha256": D1}])
    entries.append({
        "fingerprint": sha(tokenizer.encode()), "permission_use": "build",
        "stage": "tokenizer", "expires_unix": 100,
    })
    grants = compact({"version": "princeps-long-context-grants/1", "entries": entries}).encode()
    policy = collision.provenance.ModelCorpusPolicy(grants, sha(grants), 1)
    for source in sources:
        source["clearance_sha256"] = policy.digest
    return lineage, sources, (policy, tokenizer)


def checked_fixture(mode):
    """Return independently generated input metadata and checker evidence."""
    records = json.loads((HERE.parents[1] / "fixtures" / "collision-v1.json").read_text(encoding="utf-8"))
    if mode == "ordinary":
        lineage, sources = ordinary_sources(records)
        scoped = ()
    else:
        lineage, sources, scoped = scoped_records(records, mode == "scoped-model")
    shards = tuple((json.dumps(record, ensure_ascii=True) + "\n").encode("ascii") for record in records)
    ids = [record["id"] for record in records]
    splits = {"training": tuple(ids[:-1]), "development": (ids[-1],)}
    held = seal.Source("reservoir", "held-world", ("root-reservoir",), "independent_synthetic",
                       "The reservoir marker measured twelve feet following the storm.",
                       (("step", "read-reservoir"),), ())
    exclusion = {"version": seal.VERSION, "entries": [seal.features(held)]}
    excluded = fingerprint.digest(exclusion)
    receipt = collision.check(shards, lineage, splits, exclusion, excluded, *scoped)
    collision.verify(receipt, shards, lineage, splits, exclusion, excluded, *scoped)
    record_shards, token_shards = [], []
    for index, identifier in enumerate(ids):
        partition = "development" if index == len(ids) - 1 else "train"
        record_sha = receipt["shards"][index]
        payload = struct.pack("<" + "I" * len(IDS[index]), *IDS[index])
        record_shards.append({
            "sha256": record_sha, "partition": partition, "source_ids": [lineage[identifier]["source"]],
            "record_ids": [identifier], "bytes": len(shards[index]),
        })
        token_shards.append({
            "sha256": sha(payload), "bytes": len(payload), "range": {"start": 0, "end": len(payload)},
            "partition": partition, "records": [record_sha], "tokenizer_sha256": D1,
            "builder_revision": "builder-1",
        })
    manifest = {
        "version": 1, "control_sha256": D3, "lineage_sha256": receipt["lineage"],
        "builder_revision": "builder-1", "sources": sources, "record_shards": record_shards,
        "tokenizer": {"sha256": D1, "vocabulary_sha256": D2, "merges_sha256": D3, "vocab": 16},
        "partitions": [{"partition": "train", "sha256": receipt["splits"]["training"]},
                       {"partition": "development", "sha256": receipt["splits"]["development"]}],
        "token_shards": token_shards,
    }
    binding = fingerprint.digest({"evidence_sha256": receipt["receipt"], "input": manifest})
    return {"receipt": receipt, "input": manifest, "checked_input_sha256": binding}


print(compact({mode: checked_fixture(mode) for mode in ("ordinary", "scoped-human", "scoped-model")}))
