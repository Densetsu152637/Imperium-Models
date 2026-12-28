"""Independent wire and exclusion oracle for invented hosted fixtures."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[7] / "experiments/princeps-evidence"))

import collision
import fingerprint
import seal


def utf8_hash(value: object) -> str:
    """Match the reference vocabulary's compact UTF-8 identity format."""
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def exclusion(confirmation: str) -> dict:
    """Prepare held-out fingerprints without passing any held-out text to the builder."""
    entries = [
        seal.features(seal.Source(
            "hidden-c", "confirmation", ("held-c",), "independent_human",
            confirmation, seal.PLAIN_TEXT, (),
        )),
        seal.features(seal.Source(
            "hidden-f", "final", ("held-f",), "independent_human",
            "Cardamom scales lie inside a painted copper drawer.", seal.PLAIN_TEXT, (),
        )),
        seal.features(seal.Source(
            "reserved-r", "reserved", ("reserved-r",), "ratio",
            "Polar quartz prisms serve as calibration targets.",
            (("first", "fictional-parse-r"), ("next", "fictional-score-r")),
            (("first", "next"),),
        )),
    ]
    value = {"version": seal.VERSION, "entries": entries}
    digest = fingerprint.digest(value)
    inventory = {
        "version": "princeps-pilot-exclusion-inventory/1",
        "seal_sha256": digest,
        "confirmation": [fingerprint.digest(entries[0])],
        "final": [fingerprint.digest(entries[1])],
        "reserved": [fingerprint.digest(entries[2])],
    }
    inventory_json = json.dumps(inventory, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return {
        "exclusion": value,
        "digest": digest,
        "inventory_json": inventory_json,
        "inventory_sha256": hashlib.sha256(inventory_json.encode()).hexdigest(),
    }


def compare(request: dict) -> dict:
    """Compute the expected wire pins with Python's serializer and ordinary checker."""
    manifest = request["input"]
    model = json.loads(request["tokenizer"])["model"]
    vocab = sorted(model["vocab"].items(), key=lambda pair: pair[1])
    expected_tokenizer = {
        "sha256": hashlib.sha256(request["tokenizer"].encode()).hexdigest(),
        "vocabulary_sha256": utf8_hash(vocab),
        "merges_sha256": utf8_hash(model["merges"]),
        "vocab": len(vocab),
    }
    output = {
        "tokenizer": expected_tokenizer,
        "checked": fingerprint.digest({
            "evidence_sha256": request["receipt"]["receipt"], "input": manifest,
        }),
        "golden": fingerprint.digest({
            "z": {"b": 2, "a": 1}, "input": {"a": ["é", "🦀", chr(127)]},
            "evidence_sha256": "fictional",
        }),
    }
    if request["ordinary"]:
        evidence = request["collision"]
        shards = tuple(text.encode() for text in evidence["record_shards"])
        args = (shards, evidence["lineage"], evidence["splits"], request["exclusion"],
                request["exclusion_sha256"])
        receipt = collision.check(*args)
        collision.verify(receipt, *args)
        output["ordinary"] = receipt
        output["ordinary_pin"] = fingerprint.digest({
            "evidence_sha256": receipt["receipt"], "input": manifest,
        })
    return output


request = json.load(sys.stdin)
result = exclusion(request["confirmation"]) if "confirmation" in request else compare(request)
print(json.dumps(result, ensure_ascii=True, separators=(",", ":")))
