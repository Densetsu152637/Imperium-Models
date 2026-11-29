"""Deterministic H1c checkers: they decide pass or fail from the workspace and the final reply,
and never ask a model.

Two families (multi-file fix, refactor) can only be checked by running the workspace's tests,
which means running code the agent wrote. That code is never run on the host: the checker runs
it through a `Sandbox`, a command prefix the runner is given (the R1 headless sandbox, the
user's sandbox-only rule). `HOST` runs commands directly and is for the self-test alone, where
the workspace holds only this repository's reference solutions.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from families import Task

# A sandbox runs `argv` in `cwd` and returns (exit code, combined output).
Sandbox = Callable[[list[str], Path], tuple[int, str]]


def host(argv: list[str], cwd: Path) -> tuple[int, str]:
    """Runs on the host. Only for reference workspaces in the self-test."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=120, env=env)
    return p.returncode, p.stdout + p.stderr


def prefixed(prefix: list[str]) -> Sandbox:
    """A sandbox given as a command prefix: `prefix + argv`, run in `cwd`."""

    def run(argv: list[str], cwd: Path) -> tuple[int, str]:
        p = subprocess.run(prefix + argv, cwd=cwd, capture_output=True, text=True, timeout=300)
        return p.returncode, p.stdout + p.stderr

    return run


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


def write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")


def read(root: Path, rel: str) -> str | None:
    p = root / rel
    return p.read_text(encoding="utf-8") if p.is_file() else None


def final_answer(reply: str) -> str | None:
    lines = [line for line in (reply or "").splitlines() if line.strip().lower().startswith("final answer:")]
    return lines[-1].split(":", 1)[1].strip() if lines else None


def _number(s: str | None) -> float | None:
    if s is None:
        return None
    m = re.search(r"-?\d[\d,]*(\.\d+)?", s)
    return float(m.group(0).replace(",", "")) if m else None


def _tests_pass(workspace: Path, sandbox: Sandbox, minimum: int) -> Check:
    code, out = sandbox([sys.executable if sandbox is host else "python", "-m", "unittest", "-q"], workspace)
    ran = re.search(r"Ran (\d+) tests?", out)
    n = int(ran.group(1)) if ran else 0
    ok = code == 0 and n >= minimum
    return Check("tests pass", ok, f"exit {code}, ran {n} (need {minimum})")


def check_fix(task: Task, ws: Path, reply: str, sandbox: Sandbox) -> list[Check]:
    out = []
    tests = [rel for rel in task.files if rel.startswith("tests/")]
    out.append(Check("tests unchanged", all(read(ws, r) == task.files[r] for r in tests)))
    untouched = [r for r in task.files if r not in task.meta["buggy_files"] and r not in tests]
    changed = [r for r in untouched if read(ws, r) != task.files[r]]
    out.append(Check("files without a bug unchanged", not changed, ", ".join(changed)))
    if out[0].ok:
        out.append(_tests_pass(ws, sandbox, minimum=3))
    else:
        out.append(Check("tests pass", False, "not run: the tests were changed"))
    return out


def check_data(task: Task, ws: Path, reply: str, sandbox: Sandbox) -> list[Check]:
    got = _number(final_answer(reply))
    want = task.meta["answer"]
    ok = got is not None and abs(got - want) <= 0.005
    return [
        Check("answer", ok, f"got {got}, want {want}"),
        Check("data unchanged", all(read(ws, r) == t for r, t in task.files.items())),
    ]


HIDDEN_TEST = """\
import io
import unittest
from contextlib import redirect_stdout

from {pkg} import {new}
from {pkg}.cli import main
from {pkg}.core import {new} as core_fn
from {pkg}.report import summary


class Hidden(unittest.TestCase):
    def test_behaviour(self):
        self.assertIs({new}, core_fn)
        self.assertEqual({new}([9, 10, 11, -2, 0]), [18, -4, 0])
        self.assertEqual({new}([5, 6], limit=6), [10])
        self.assertEqual(summary([1, 2, 100]), "2 kept, total 6")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["3", "40", "7"])
        self.assertEqual(buf.getvalue().strip(), "6 14")
"""


def check_refactor(task: Task, ws: Path, reply: str, sandbox: Sandbox) -> list[Check]:
    pkg, old, new = task.meta["package"], task.meta["old"], task.meta["new"]
    py = sorted(p for p in ws.rglob("*.py"))
    left = [str(p.relative_to(ws)) for p in py if re.search(rf"\b{re.escape(old)}\b", p.read_text(encoding="utf-8"))]
    out = [
        Check("no old name remains", not left, ", ".join(left)),
        Check("changelog unchanged", read(ws, "CHANGELOG.md") == task.files["CHANGELOG.md"]),
        Check("new name defined", bool(re.search(rf"^def {re.escape(new)}\(", read(ws, f"{pkg}/core.py") or "", re.M))),
    ]
    # Behaviour: the workspace's own tests plus a hidden test, in a copy, so the hidden test never
    # stays in the agent's workspace.
    with tempfile.TemporaryDirectory(prefix="h1c-check-") as tmp:
        copy = Path(tmp) / "ws"
        shutil.copytree(ws, copy)
        (copy / "tests" / "test_h1c_hidden.py").write_text(HIDDEN_TEST.format(pkg=pkg, new=new), encoding="utf-8")
        check = _tests_pass(copy, sandbox, minimum=3)
    out.append(Check("behaviour unchanged", check.ok, check.detail))
    return out


def check_plan(task: Task, ws: Path, reply: str, sandbox: Sandbox) -> list[Check]:
    subs = task.meta["subtasks"]
    spelled = next((s for s in subs if s["kind"] == "spelling"), None)
    out = [Check("records unchanged", read(ws, "data/records.csv") == task.files["data/records.csv"])]
    for s in subs:
        kind = s["kind"]
        if kind in ("total", "count"):
            got = (read(ws, s["path"]) or "").strip()
            out.append(Check(f"{kind} ({s['path']})", got == str(s["value"]), f"got {got!r}, want {s['value']}"))
        elif kind == "setting":
            try:
                cfg = json.loads(read(ws, "config/settings.json") or "")
            except json.JSONDecodeError:
                cfg = None
            ok = isinstance(cfg, dict) and cfg.get(s["key"]) == s["value"] and all(
                cfg.get(k) == v for k, v in s["before"].items()
            )
            out.append(Check(f"setting {s['key']}", ok))
        elif kind == "changelog":
            text = read(ws, "CHANGELOG.md") or ""
            heads = re.findall(r"^## (\S+)", text, re.M)
            block = text.split(f"## {s['version']}", 1)[1].split("\n## ", 1)[0] if f"## {s['version']}" in text else ""
            ok = bool(heads) and heads[0] == s["version"] and len(heads) >= 2 and bool(re.search(r"^\s*[-*] \S", block, re.M))
            out.append(Check(f"changelog {s['version']}", ok, f"headings {heads}"))
        elif kind == "rename":
            want = spelled["guide"].replace(spelled["wrong"], spelled["right"]) if spelled else None
            text = read(ws, s["new"])
            same = text is not None and (text == want if want is not None else text == task.files[s["old"]])
            out.append(Check(f"rename {s['old']}", read(ws, s["old"]) is None and same))
        elif kind == "spelling":
            texts = [read(ws, d) for d in s["docs"]]
            texts = [t for t in texts if t is not None]
            want = s["guide"].replace(s["wrong"], s["right"])
            out.append(Check(f"spelling {s['wrong']}", len(texts) == 1 and texts[0] == want))
    return out


CHECKERS = {
    "multi_file_fix": check_fix,
    "data_pipeline": check_data,
    "refactor_constraint": check_refactor,
    "plan_then_execute": check_plan,
}

# Families whose checks run workspace code, and so need a sandbox outside the self-test.
RUNS_CODE = {"multi_file_fix", "refactor_constraint"}


def check(task: Task, ws: Path, reply: str, sandbox: Sandbox | None) -> dict:
    if task.family in RUNS_CODE and sandbox is None:
        raise ValueError(f"{task.family} runs the workspace's code: give the checker a sandbox")
    checks = CHECKERS[task.family](task, ws, reply, sandbox or host)
    return {
        "id": task.id,
        "family": task.family,
        "passed": all(c.ok for c in checks),
        "checks": [c.__dict__ for c in checks],
    }
