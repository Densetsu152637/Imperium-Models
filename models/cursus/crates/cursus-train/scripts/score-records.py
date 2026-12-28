
"""Grade committed decode traces and preserve the raw probe observations.

The batch takes independently interpreted trajectory actions and a checked world.
The caller retains immutable case, adapter and decode identities in its evaluation
receipt. This adapter runs after decode and supplies no model feedback.
"""
import importlib.util
import json
import sys
from pathlib import Path


def _existing_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def grade(document):
    fields = {"version", "decoded", "world", "turns", "receipt", "claim", "probes", "copy"}
    if set(document) != fields or document["version"] != 1:
        raise ValueError("decode evidence schema differs")
    probes = document["probes"]
    if set(probes) != {f"D{i}" for i in range(1, 8)}:
        raise ValueError("exactly the seven raw probe observations are required")

    decoded = document["decoded"]
    if set(decoded) != {"generated", "records"} or not decoded["generated"]:
        raise ValueError("missing committed decoder output")
    records = decoded["records"]
    if any(row["position"] != i for i, row in enumerate(records)):
        raise ValueError("decode positions are missing or unordered")
    if [row["next_id"] for row in records[-len(decoded["generated"]):]] != decoded["generated"]:
        raise ValueError("generated sequence differs from committed readout")

    experiments = Path(__file__).resolve().parents[5] / "experiments"
    scorer = _existing_module("cursus_trajectory_scorer", experiments / "princeps-evidence" / "scorer.py")
    task = scorer.task_from_world(document["world"])
    copy = document["copy"]
    if set(copy) != {"case", "prompt_text", "generated_text"} or len(copy["generated_text"]) != len(decoded["generated"]):
        raise ValueError("literal copy observation differs from the decoded extent")
    copy_root = experiments / "princeps-copy-trace"
    sys.path.insert(0, str(copy_root))
    try:
        fixtures = _existing_module("fixtures", copy_root / "fixtures.py")
        diagnose = _existing_module("cursus_copy_diagnostics", copy_root / "diagnose.py")
    finally:
        sys.path.pop(0)
    case = fixtures.parse_case(copy["case"])
    if copy["prompt_text"].encode("utf-8") != case.prefix:
        raise ValueError("literal copy prompt differs from the pinned case")
    committed_text = copy["prompt_text"] + "".join(copy["generated_text"])
    record = fixtures.parse_record({"case": case.id, "output": committed_text})
    return {
        "grade": scorer.grade(task, document["turns"], document["receipt"], document["claim"]),
        "diagnoses": scorer.diagnose(task, document["turns"], document["receipt"]),
        "raw_probes": probes,
        "copy_grade": diagnose.diagnose(case, record),
    }


if __name__ == "__main__":
    with Path(sys.argv[1]).open(encoding="utf-8") as source:
        result = grade(json.load(source))
    print(json.dumps(result, sort_keys=True))
