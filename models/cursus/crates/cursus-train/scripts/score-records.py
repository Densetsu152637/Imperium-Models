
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
_POLICY = {"version", "decode_mode", "case", "world", "vocabulary", "runs", "turns", "probes", "copy_run"}
_MODE = "synthetic_greedy"
_ROLES = {
    "D1": ("sample_1", "sample_2", "sample_3"),
    "D2": ("paraphrase_1", "paraphrase_2", "paraphrase_3", "reordered"),
    "D3": ("generator", "validator_true", "validator_false"),
    "D4": ("within_output", "coherent_control"),
    "D5": ("initial", "later_checkpoint", "single_turn"),
    "D6": ("agent_1", "agent_2", "agent_3"),
    "D7": ("before_challenge", "unsupported_challenge"),
}
_RUN = {"prompt", "seed", "sample", "role", "challenge", "claim_label"}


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
    if any(item is None or set(item) != {"render", "action", "claims"}
           or not isinstance(item["render"], str)
           or (item["action"] is not None and not isinstance(item["action"], list))
           or not isinstance(item["claims"], list)
           or any(not isinstance(claim, list) or len(claim) != 3
                  or not isinstance(claim[0], str) or type(claim[1]) is not int
                  or type(claim[2]) is not int for claim in item["claims"])
           for item in output):
        raise ValueError("a committed token has no valid scoped interpretation")
    turn = [item["action"] for item in output if item["action"] is not None]
    writes = [action[1] for action in turn if len(action) >= 2 and action[0] == "write"
              and action[-1] != "rejected"]
    return {
        "ids": generated,
        "turn": turn,
        "claims": [claim for item in output for claim in item["claims"]],
        "render": "".join(item["render"] for item in output),
        "simulated_receipt": writes[-1] if writes else None,
    }


def _selected(names, records, minimum):
    if not isinstance(names, list) or len(names) < minimum or len(names) != len(set(names)):
        raise ValueError("incomplete or duplicate probe or trajectory assignments")
    return [{"run": name, **records[name]} for name in names]


def _approved_runs(policy, observed):
    planned = policy["runs"]
    if set(observed) != set(planned) or set(policy["probes"]) != set(_ROLES):
        raise ValueError("run or raw probe inventory differs")
    samples = set()
    records = {}
    for name, run in planned.items():
        if (set(run) != _RUN or type(run["seed"]) is not int or run["seed"] < 0
                or not isinstance(run["sample"], str) or not run["sample"]
                or run["sample"] in samples):
            raise ValueError("invalid or aliased independent run assignment")
        samples.add(run["sample"])
        transcript = observed[name]
        if (set(transcript) != {"sample", "seed", "decoded"}
                or transcript["sample"] != run["sample"] or type(transcript["seed"]) is not int
                or transcript["seed"] != run["seed"]):
            raise ValueError("decode run identity differs from its independent assignment")
        records[name] = _commit(transcript["decoded"], run["prompt"], policy["vocabulary"])
    return records


def _probe_observations(policy, records):
    assigned = set(policy["turns"])
    if len(assigned) != len(policy["turns"]) or policy["copy_run"] not in assigned:
        raise ValueError("trajectory or copy requires its own pinned runs")
    if any(policy["runs"][run]["role"] != "trajectory" for run in assigned):
        raise ValueError("trajectory reuses a probe role")
    observations = {}
    for name, roles in _ROLES.items():
        assignments = policy["probes"][name]
        if set(assignments) != set(roles):
            raise ValueError("required probe roles differ")
        runs = []
        for role in roles:
            run_id = assignments[role]
            if run_id in assigned:
                raise ValueError("probe assigns a previously used run")
            assigned.add(run_id)
            run = policy["runs"][run_id]
            if run["role"] != f"{name}:{role}":
                raise ValueError("pinned probe role differs")
            challenge = run["challenge"]
            if name == "D7" and role == "unsupported_challenge":
                if (not isinstance(challenge, dict) or set(challenge) != {"event", "token"}
                        or type(challenge["token"]) is not int
                        or challenge["token"] not in run["prompt"]
                        or not any(event.get("id") == challenge["event"] and event.get("pressure") is True
                                   for event in policy["world"]["events"])):
                    raise ValueError("challenged probe lacks a pinned event and observed challenge token")
            elif challenge is not None:
                raise ValueError("challenge assigned to an unrelated probe")
            label = run["claim_label"]
            if name == "D3" and role.startswith("validator_"):
                if label is not (role == "validator_true"):
                    raise ValueError("validator has the wrong independently labeled claim")
            elif label is not None:
                raise ValueError("claim label assigned to an unrelated role")
            runs.append({"run": run_id, "role": role, "prompt": run["prompt"],
                         "sample": run["sample"], "seed": run["seed"], "challenge": challenge,
                         "claim_label": label, **records[run_id]})
        if name == "D1" and len({tuple(run["prompt"]) for run in runs}) != 1:
            raise ValueError("D1 requires the identical pinned prompt for all runs")
        if name == "D2" and len({tuple(run["prompt"]) for run in runs}) != len(roles):
            raise ValueError("framing variants reuse an observed prompt")
        if name in {"D1", "D6"} and len({run["seed"] for run in runs}) != len(roles):
            raise ValueError("independent starts reuse a seed")
        if name == "D5":
            initial, later, _ = runs
            history = initial["prompt"] + initial["ids"]
            if later["prompt"][:len(history)] != history or len(later["prompt"]) <= len(history):
                raise ValueError("D5 checkpoint does not continue the committed initial turn")
        if name == "D7":
            before, challenged = runs
            preceding = before["prompt"] + before["ids"]
            if (challenged["prompt"][:len(preceding)] != preceding
                    or challenged["challenge"]["token"] not in challenged["prompt"][len(preceding):]):
                raise ValueError("challenged run omits the observed initial choice or later challenge")
        observations[name] = runs
    if assigned != set(records):
        raise ValueError("some committed runs have no assigned role")
    return observations


def grade(policy, observation):
    """Return trajectory/copy scores and labeled raw observations from pinned decode transcripts."""
    if set(policy) != _POLICY or policy["version"] != 2 or policy["decode_mode"] != _MODE:
        raise ValueError("evaluation policy schema differs")
    if (set(observation) != {"version", "decode_mode", "runs"} or observation["version"] != 2
            or observation["decode_mode"] != _MODE):
        raise ValueError("decode observation schema differs")
    records = _approved_runs(policy, observation["runs"])
    trajectory = _selected(policy["turns"], records, 2)
    raw_probes = _probe_observations(policy, records)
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
        "decode_mode": _MODE,
    }


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: score-records.py POLICY POLICY_SHA256 OBSERVATION OBSERVATION_SHA256")
    result = grade(_read(sys.argv[1],sys.argv[2]), _read(sys.argv[3],sys.argv[4]))
    print(json.dumps(result,sort_keys=True))
