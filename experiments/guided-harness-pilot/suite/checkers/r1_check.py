"""R1 area checker: `python -I r1_check.py <workspace>` with the task's `check` spec as JSON on stdin.
Reads the agent's reply from ANSWER.txt in the workspace (the runner writes it for every arm)."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from r1 import checks  # noqa: E402

ws = pathlib.Path(sys.argv[1])
spec = json.loads(sys.stdin.read() or "null")
if not isinstance(spec, dict):
    print(json.dumps({"passed": False, "detail": "no check spec"}))
    sys.exit(1)
ok, detail = checks.check(spec, ws, checks.read_reply(ws))
print(json.dumps({"passed": bool(ok), "detail": detail, "not_run": str(detail).startswith("NOT RUN"), "suspect": "[SUSPECT:" in str(detail)}))
sys.exit(0 if ok else 1)
