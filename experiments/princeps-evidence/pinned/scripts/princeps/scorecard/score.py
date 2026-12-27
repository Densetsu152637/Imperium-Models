"""Replay a sealed Princeps comparison offline or fingerprint its inputs."""

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

from capture import Observation, parse_observation, parse_unit
from comparison import compare, verdict
from inputs import InvalidEvidence, array, fingerprint, load_record, mapping
from inputs import object_fields, require, timestamp
from manifest import VERSION, Manifest, Unit, parse_manifest, planned_units

SCORER_SOURCES = (
    "capture.py", "comparison.py", "inputs.py", "manifest.py",
    "metering.py", "quality.py", "score.py",
)


def scorer_fingerprint() -> str:
    """Fingerprint the versioned scorer implementation itself."""
    folder = Path(__file__).resolve().parent
    identity = []
    for name in SCORER_SOURCES:
        source = (folder / name).read_bytes().replace(b"\r\n", b"\n")
        identity.append(f"{name} {fingerprint(source)}\n")
    return fingerprint("".join(identity).encode("utf-8"))


def _reconcile(entries: object, inventory: dict, manifest: Manifest) -> dict[Unit, Observation]:
    rows = array(entries, "observations")
    planned = planned_units(manifest, len(rows))
    observed: dict[Unit, Observation] = {}
    namespaces = set()
    charged = set()
    for value in rows:
        unit = parse_unit(mapping(value, "observation").get("unit"))
        require(unit in planned, "outcome outside frozen run plan")
        require(unit not in observed, "duplicate final outcome")
        result = parse_observation(value, manifest, unit, inventory)
        require(result.namespace not in namespaces, "workload namespace was reused")
        require(charged.isdisjoint(result.charges), "same allocation charged to multiple workloads")
        namespaces.add(result.namespace)
        charged.update(result.charges)
        observed[unit] = result
    require(observed.keys() == planned, "missing outcome on a supported planned unit")
    require(namespaces == inventory.keys(), "unmatched audit workload inventory")
    return observed


def _records(paths: list[Path]) -> tuple[Manifest, dict[Unit, Observation]]:
    manifest_path, freeze_path, observations_path, audit_path = paths
    manifest_record, manifest_hash = load_record(manifest_path)
    freeze_record, _ = load_record(freeze_path)
    observed_record, observed_hash = load_record(observations_path)
    audit_record, _ = load_record(audit_path)
    freeze = object_fields(freeze_record, "schema manifest_sha256 scorer_sha256 at", "freeze")
    require(freeze["manifest_sha256"] == manifest_hash, "manifest differs from frozen receipt")
    require(freeze["scorer_sha256"] == scorer_fingerprint(), "scorer differs from frozen receipt")
    capture = object_fields(
        observed_record,
        "schema manifest_sha256 started_at finished_at observations",
        "observations",
    )
    audit = object_fields(
        audit_record, "schema capture_sha256 at recorder inventory", "capture audit"
    )
    require(all(record["schema"] == VERSION for record in (freeze, capture, audit)),
            "unknown evidence version")
    require(capture["manifest_sha256"] == manifest_hash, "capture used a different manifest")
    require(audit["capture_sha256"] == observed_hash, "capture differs from independent receipt")
    frozen = timestamp(freeze["at"], "freeze timestamp")
    started = timestamp(capture["started_at"], "start timestamp")
    finished = timestamp(capture["finished_at"], "finish timestamp")
    sealed = timestamp(audit["at"], "capture audit timestamp")
    require(frozen < started <= finished <= sealed, "capture did not follow the freeze")
    manifest = parse_manifest(manifest_record)
    require(audit["recorder"] == manifest.recorder, "independent capture recorder was substituted")
    records = _reconcile(capture["observations"], mapping(audit["inventory"], "audit inventory"),
                         manifest)
    span_ms = (finished - started) // timedelta(milliseconds=1)
    require(max(record.elapsed_ms for record in records.values()) <= span_ms,
            "capture span is shorter than a recorded workload")
    return manifest, records


def replay(paths: list[Path]) -> dict[str, object]:
    """Replay both modes and derive the primary protocol verdict from every rival."""
    manifest, records = _records(paths)
    primary = {rival: compare(manifest, records, rival, "primary") for rival in manifest.rivals}
    diagnostic = {
        rival: compare(manifest, records, rival, "shared_tools") for rival in manifest.rivals
    }
    return {
        "schema": VERSION,
        "evidence_kind": manifest.kind,
        "panels": {"general": list(manifest.panel), "visual": list(manifest.visual_panel)},
        "primary": primary,
        "shared_tools_diagnostic": diagnostic,
        "primary_verdict": verdict([entry["verdict"] for entry in primary.values()]),
    }


def main(argv: list[str] | None = None) -> int:
    """Print JSON for a valid replay, or return an error for invalid evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fingerprints = commands.add_parser("fingerprint")
    fingerprints.add_argument("file", type=Path, nargs="?")
    scoring = commands.add_parser("replay")
    scoring.add_argument("manifest", type=Path)
    scoring.add_argument("freeze", type=Path)
    scoring.add_argument("observations", type=Path)
    scoring.add_argument("audit", type=Path)
    scoring.add_argument("--require-pass", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "fingerprint":
            print(fingerprint(args.file.read_bytes()) if args.file else scorer_fingerprint())
            return 0
        result = replay([args.manifest, args.freeze, args.observations, args.audit])
        print(json.dumps(result, indent=2, sort_keys=True))
        return int(args.require_pass and result["primary_verdict"] != "pass")
    except (InvalidEvidence, OSError, UnicodeError, json.JSONDecodeError) as error:
        print(f"Invalid scorecard evidence: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
