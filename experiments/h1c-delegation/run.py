"""Runs H1c through Imperium's headless agent loop and checks each result.

Each task:
1. Its workspace is written into a fresh scratch folder.
2. One `imperium run --headless --json` turn runs there under the chosen harness.
3. The checker decides pass or fail from the workspace and the final reply.
4. One record is appended to `results/<arm>.jsonl`. Runs resume, so tasks already recorded are
   skipped.

**Sandbox only.** These tasks edit files and run tests, which plan mode refuses, so the agent
must run in the R1 headless sandbox (the user's sandbox-only rule). The runner refuses to start
without both of these:
- `--imperium-args`: the flags that put the run in the sandbox. Imperium Implementation is
  building the sandbox and will give the exact flags.
- `--checker-sandbox`: a command prefix that runs the checker's test commands sandboxed. The
  multi-file-fix and refactor checks run the agent's code.

Neither has a default, and neither may be empty.

Arms:
- `stock`: the native loop, with no `--harness`.
- `std_default`: `--harness std:default`.
- `emperor`: `--harness emperor`.

Example (flags illustrative until the sandbox lands):
  python run.py --arm emperor --split dev --imperium imperium.exe \\
    --root-model http://127.0.0.1:8099/v1 --model-id qwen3.5-4b \\
    --imperium-args "--sandbox ..." --checker-sandbox "<sandbox prefix>"
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from check import check, prefixed, write
from families import build

HERE = Path(__file__).parent


def split_args(s: str) -> list[str]:
    """Shell-style words; on Windows backslashes stay, so `C:\\tools\\sb.exe` survives."""
    words = shlex.split(s, posix=os.name != "nt")
    return [w[1:-1] if len(w) > 1 and w[0] == w[-1] and w[0] in "\"'" else w for w in words]
ARMS = {"stock": None, "std_default": "std:default", "emperor": "emperor"}
TIMEOUT_S = 900


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run H1c through Imperium and check the results.")
    p.add_argument("--arm", choices=list(ARMS), required=True)
    p.add_argument("--split", choices=["dev", "held"], default="dev")
    p.add_argument("--imperium", required=True, help="the imperium executable")
    p.add_argument("--root-model", required=True, help="an OpenAI-compatible endpoint")
    p.add_argument("--model-id", required=True)
    p.add_argument("--context-tokens", type=int, default=16384)
    p.add_argument("--thinking", choices=["on", "off"], default="off")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--imperium-args", required=True, help="the flags that put the run in the sandbox")
    p.add_argument("--checker-sandbox", required=True, help="command prefix that runs the checker's tests sandboxed")
    p.add_argument("--only", nargs="*", help="task ids to run")
    p.add_argument("--out", type=Path, default=HERE / "results")
    return p


def command(a, harness: str | None, ws: Path, task_file: Path) -> list[str]:
    cmd = [a.imperium, "run", "--headless", "--json", "--root-model", a.root_model, "--model-id", a.model_id,
           "--workspace", str(ws), "--task", str(task_file), "--local", "--thinking", a.thinking,
           "--context-tokens", str(a.context_tokens), "--timeout-s", str(TIMEOUT_S),
           "--flag", f"max_steps={a.max_steps}"]
    if harness:
        cmd += ["--harness", harness]
    return cmd + split_args(a.imperium_args)


def settings(a) -> dict:
    try:
        version = subprocess.run([a.imperium, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        version = None
    here = sorted(HERE.glob("*.py"))
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in here)).hexdigest()
    return {"arm": a.arm, "harness": ARMS[a.arm], "split": a.split, "imperium": a.imperium,
            "imperium_version": version, "root_model": a.root_model, "model_id": a.model_id,
            "context_tokens": a.context_tokens, "thinking": a.thinking, "max_steps": a.max_steps,
            "imperium_args": a.imperium_args, "checker_sandbox": a.checker_sandbox,
            "suite_sha256": digest}


def run_one(a, task, sandbox) -> dict:
    scratch = Path(tempfile.mkdtemp(prefix="h1c-"))
    ws = scratch / "workspace"
    ws.mkdir()
    write(ws, task.files)
    task_file = scratch / "task.json"
    task_file.write_text(json.dumps({"id": task.id, "prompt": task.prompt}), encoding="utf-8")
    start = time.monotonic()
    record = {"id": task.id, "family": task.family, "arm": a.arm}
    try:
        p = subprocess.run(command(a, ARMS[a.arm], ws, task_file), capture_output=True, text=True,
                           encoding="utf-8", timeout=TIMEOUT_S + 120)
        try:
            j = json.loads(p.stdout)
        except json.JSONDecodeError:
            j = {"exit_reason": "no_json"}
        total = (j.get("ledger") or {}).get("total")
        # Tokens are null when Imperium reported no ledger, never 0: summarize counts them apart.
        record |= {"exit_code": p.returncode, "exit_reason": j.get("exit_reason"), "error": j.get("error"),
                   "prompt_hash": j.get("prompt_hash"), "engine": j.get("engine"),
                   "prompt_tokens": total.get("prompt_tokens") if total else None,
                   "completion_tokens": total.get("completion_tokens") if total else None,
                   "model_calls": total.get("model_calls") if total else None}
        reply = j.get("final_reply") or ""
        # A run that did not complete is a fail, never scored as an answer.
        result = None
        if p.returncode == 0 and j.get("exit_reason") == "completed":
            try:
                result = check(task, ws, reply, sandbox, scratch=scratch)
            except Exception as e:  # a checker fault fails this task and the run goes on
                record["checker_error"] = f"{type(e).__name__}: {e}"
    except subprocess.TimeoutExpired:
        record |= {"exit_code": None, "exit_reason": "outer_timeout", "prompt_tokens": None,
                   "completion_tokens": None, "model_calls": None}
        result = None
    except OSError as e:
        record |= {"exit_code": None, "exit_reason": "not_started", "error": str(e), "prompt_tokens": None,
                   "completion_tokens": None, "model_calls": None}
        result = None
    finally:
        record["wall_s"] = round(time.monotonic() - start, 1)
    shutil.rmtree(scratch, ignore_errors=True)
    record["passed"] = bool(result and result["passed"])
    record["checks"] = result["checks"] if result else []
    return record


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if not a.imperium_args.strip() or not a.checker_sandbox.strip():
        print("run: --imperium-args and --checker-sandbox must name the sandbox (sandbox-only rule)", file=sys.stderr)
        return 2
    sandbox = prefixed(split_args(a.checker_sandbox))
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"{a.arm}-{a.split}.jsonl"
    (a.out / f"{a.arm}-{a.split}.settings.json").write_text(json.dumps(settings(a), indent=2) + "\n", encoding="utf-8")
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    tasks = [t for t in build(held=a.split == "held") if t.id not in done and (not a.only or t.id in a.only)]
    for task in tasks:
        record = run_one(a, task, sandbox)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{task.id} {'pass' if record['passed'] else 'FAIL'} ({record.get('exit_reason')}, {record['wall_s']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
