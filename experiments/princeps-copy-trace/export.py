"""Run the same checks over each measured shape and compare only matched control pairs.

    python3 experiments/princeps-copy-trace/export.py [records.json]

Teacher-forced and generated traces are reported separately. A shape without a complete matched
control gets no comparison, and no report states anything about scaling or a trained gain.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from diagnose import diagnose
from fixtures import CONDITIONS, HERE, KINDS, Case, FixtureError, Record, load_cases, parse_record

SHAPES = ("dense-250m", "sparse-small", "deployment-candidate")
ROLES = ("control", "candidate")
ORIGINS = ("synthetic", "committed_trace")


def _tail(record: Record, result: dict) -> bytes:
    """The committed bytes after the literal: output the graded copy should not have changed."""
    return record.output[result["literal_end"]:record.committed]


def _literal(result: dict) -> str:
    return result["actual_hex"]


def _revisions(cases: dict[str, Case], results: dict[str, dict], records: dict[str, Record]) -> dict:
    counts = {"warranted": 0, "missed": 0, "unwarranted": 0, "unrelated_changes": 0}
    good = ("correct", "warranted_abstention")
    for case in cases.values():
        if case.revision_of is None:
            continue
        before, after = results[case.revision_of], results[case.id]
        base = cases[case.revision_of]
        if base.expected != case.expected:
            if before["verdict"] in good:
                counts["warranted" if after["verdict"] in good else "missed"] += 1
        elif _literal(before) != _literal(after):
            counts["unwarranted"] += 1
        if _tail(records[base.id], before) != _tail(records[case.id], after):
            counts["unrelated_changes"] += 1
    return counts


def _summary(cases: dict[str, Case], results: dict[str, dict], records: dict[str, Record]) -> dict:
    by_condition = {}
    for condition in CONDITIONS:
        verdicts = [results[c.id]["verdict"] for c in cases.values() if c.condition == condition]
        by_condition[condition] = {
            "cases": len(verdicts),
            "correct": verdicts.count("correct") + verdicts.count("warranted_abstention"),
            "abstentions": sum(v.endswith("abstention") for v in verdicts),
            "warranted_abstentions": verdicts.count("warranted_abstention"),
        }
    return {"conditions": by_condition, "revisions": _revisions(cases, results, records)}


def _arm(cases: dict[str, Case], raw_records: list[dict]) -> tuple[dict, dict]:
    records = {}
    for raw in raw_records:
        record = parse_record(raw)
        if record.case in records or record.case not in cases:
            raise FixtureError(f"{record.case}: duplicate or unknown record")
        records[record.case] = record
    return records, {name: diagnose(cases[name], record) for name, record in records.items()}


def export(cases: dict[str, Case], document: dict) -> dict:
    if document.get("origin") not in ORIGINS:
        raise FixtureError("state whether the records are synthetic or committed traces")
    arms: dict[tuple[str, str, str], tuple[dict, dict]] = {}
    for run in document["runs"]:
        key = (run["shape"], run["kind"], run["role"])
        if run["shape"] not in SHAPES or run["kind"] not in KINDS or run["role"] not in ROLES:
            raise FixtureError(f"unknown shape, kind or role: {key}")
        if key in arms:
            raise FixtureError(f"duplicate run: {key}")
        arms[key] = _arm(cases, document["record_sets"][run["records"]])

    shapes = {}
    for shape in SHAPES:
        shapes[shape] = {}
        for kind in KINDS:
            present = {role: arms[shape, kind, role] for role in ROLES if (shape, kind, role) in arms}
            if not present:
                continue
            missing = [f"no {role}" for role in ROLES if role not in present]
            missing += [f"{role} lacks {name}" for role, (records, _) in present.items()
                        for name in cases if name not in records]
            entry: dict = {
                "status": "incomplete" if missing else "compared",
                "missing": missing,
                "results": {role: list(results.values()) for role, (_, results) in present.items()},
            }
            if not missing:
                entry["summary"] = {role: _summary(cases, results, records)
                                    for role, (records, results) in present.items()}
                control, candidate = present["control"], present["candidate"]
                entry["unrelated_changes_from_control"] = [
                    name for name in cases
                    if _tail(control[0][name], control[1][name])
                    != _tail(candidate[0][name], candidate[1][name])
                ]
            shapes[shape][kind] = entry

    incomplete = [f"{shape}/{kind}" for shape in SHAPES for kind in KINDS
                  if any(kind in other for other in shapes.values())
                  and shapes[shape].get(kind, {}).get("status") != "compared"]
    return {
        "origin": document["origin"],
        "case_digests": {name: case.digest for name, case in cases.items()},
        "shapes": shapes,
        "scaling": {
            "claim": None,
            "comparison": "incomplete" if incomplete or not arms else "all_shapes_matched",
            "incomplete": incomplete,
        },
        "trained_gain": None,
    }


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else HERE / "records.json"
    report = export(load_cases(), json.loads(path.read_text(encoding="utf-8")))
    sys.stdout.buffer.write((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
