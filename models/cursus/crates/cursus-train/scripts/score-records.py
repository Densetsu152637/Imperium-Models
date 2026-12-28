
"""Score exact committed token transcripts against an independently pinned adapter.

The policy defines the world, case, token render/action vocabulary, run prompts and
probe assignments before decoding. The observation contains only committed token
transcripts. Both inputs must match independently supplied SHA-256 pins. Actions,
literal text, synthetic receipt and raw probes are derived from the same IDs.
This offline adapter neither grants access to cases nor executes model actions.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


_ROW = {"position", "observed_id", "next_id", "score_bits", "logical_passes"}
_POLICY = {"version", "case", "world", "vocabulary", "prompts", "turns", "probes", "copy_run"}
_COUNTS = {"D1": 3, "D2": 4, "D3": 2, "D4": 1, "D5": 2, "D6": 3, "D7": 2}


def _existing_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate observation or policy field")
    return value


def _read(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("input differs from its independently supplied pin")
    return json.loads(raw, object_pairs_hook=_unique_fields)


def _integers(values):
    return isinstance(values, list) and all(type(value) is int and value >= 0 for value in values)


def _commit(decoded, prompt, vocabulary):
    if set(decoded) != {"generated", "records"} or not _integers(decoded["generated"]):
        raise ValueError("invalid decoded transcript")
    generated = decoded["generated"]
    rows = decoded["records"]
    if not _integers(prompt) or not prompt or not generated or len(rows) != len(prompt) + len(generated) - 1:
        raise ValueError("run prompt, answer or readout extent differs")
    if any(set(row) != _ROW or row["position"] != i
           or not _integers(list(row.values())) or row["score_bits"] > 0xffffffff
           for i, row in enumerate(rows)):
        raise ValueError("malformed committed rows")
    if [row["observed_id"] for row in rows] != prompt + generated[:-1]:
        raise ValueError("the committed token stream differs from the pinned prompt and answer")
    if [row["next_id"] for row in rows[len(prompt) - 1:]] != generated:
        raise ValueError("the generated IDs differ from the committed readout")
    output = [vocabulary.get(str(token)) for token in generated]
    if any(item is None or set(item) != {"render", "action"} or not isinstance(item["render"], str)
           or (item["action"] is not None and not isinstance(item["action"], list))
           for item in output):
        raise ValueError("a committed token has no valid scoped interpretation")
    turn = [item["action"] for item in output if item["action"] is not None]
    writes = [action[1] for action in turn if len(action) >= 2 and action[0] == "write"
              and action[-1] != "rejected"]
    return {
        "ids": generated,
        "turn": turn,
        "render": "".join(item["render"] for item in output),
        "simulated_receipt": writes[-1] if writes else None,
    }


def _selected(names, records, minimum):
    if not isinstance(names, list) or len(names) < minimum or len(names) != len(set(names)):
        raise ValueError("incomplete or duplicate probe or trajectory assignments")
    return [{"run": name, **records[name]} for name in names]


def grade(policy, observation):
    """Score a pinned synthetic policy and exact decode transcripts, with no external actions."""
    if set(policy) != _POLICY or policy["version"] != 1:
        raise ValueError("evaluation policy schema differs")
    if set(observation) != {"version", "runs"} or observation["version"] != 1:
        raise ValueError("decode observation schema differs")
    if set(observation["runs"]) != set(policy["prompts"]) or set(policy["probes"]) != set(_COUNTS):
        raise ValueError("run or raw probe inventory differs")
    records = {
        name: _commit(decoded, policy["prompts"][name], policy["vocabulary"])
        for name, decoded in observation["runs"].items()
    }
    trajectory = _selected(policy["turns"], records, 2)
    raw_probes = {
        name: _selected(policy["probes"][name], records, count) for name, count in _COUNTS.items()
    }
    turns = [record["turn"] for record in trajectory]
    receipt = trajectory[-1]["simulated_receipt"]

    experiments = Path(__file__).resolve().parents[5] / "experiments"
    scorer = _existing_module("cursus_trajectory_scorer", experiments / "princeps-evidence" / "scorer.py")
    task = scorer.task_from_world(policy["world"])

    copy_root = experiments / "princeps-copy-trace"
    sys.path.insert(0, str(copy_root))
    try:
        fixtures = _existing_module("fixtures", copy_root / "fixtures.py")
        diagnose = _existing_module("cursus_copy_diagnostics", copy_root / "diagnose.py")
    finally:
        sys.path.pop(0)
    case = fixtures.parse_case(policy["case"])
    committed_text = case.prefix.decode("utf-8") + records[policy["copy_run"]]["render"]
    record = fixtures.parse_record({"case": case.id, "output": committed_text})
    return {
        "grade": scorer.grade(task, turns, receipt, False),
        "diagnoses": scorer.diagnose(task, turns, receipt),
        "copy_grade": diagnose.diagnose(case, record),
        "raw_probes": raw_probes,
    }


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: score-records.py POLICY POLICY_SHA256 OBSERVATION OBSERVATION_SHA256")
    result = grade(_read(sys.argv[1],sys.argv[2]), _read(sys.argv[3],sys.argv[4]))
    print(json.dumps(result,sort_keys=True))
