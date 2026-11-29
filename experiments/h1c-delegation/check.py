"""Deterministic H1c checkers: they decide pass or fail from the workspace and the final reply,
and never ask a model.

Two families (multi-file fix, refactor) can only be checked by running the workspace's tests,
which means running code the agent wrote. That code is never run on the host: the checker runs
it through a `Sandbox`, a command prefix the runner is given (the R1 headless sandbox, the
user's sandbox-only rule). `HOST` runs commands directly and is for the self-test alone, where
the workspace holds only this repository's reference solutions.
"""

import ast
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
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
        p = subprocess.run(prefix + argv, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=300)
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


class Unreadable(Exception):
    """A workspace file that is not text in UTF-8 or UTF-16: the check it feeds fails."""


def decode(data: bytes) -> str:
    """UTF-8 with or without a BOM, or UTF-16 with a BOM (what Windows shells write), with
    universal newlines."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise Unreadable(str(e)) from e
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read(root: Path, rel: str) -> str | None:
    p = root / rel
    return decode(p.read_bytes()) if p.is_file() else None


_DECOR = "*_#> `"


def final_answer(reply: str) -> str | None:
    """The value of the last `Final answer:` line, ignoring Markdown around it; a value on the next
    line counts when the line itself has none."""
    lines = [line.strip().strip(_DECOR) for line in (reply or "").splitlines()]
    found = None
    for i, line in enumerate(lines):
        if line.lower().startswith("final answer:"):
            value = line.split(":", 1)[1].strip().strip(_DECOR)
            if not value:
                value = next((x for x in lines[i + 1 :] if x), "")
            found = value
    return found


def _number(s: str | None) -> float | None:
    if s is None:
        return None
    m = re.search(r"-?\d[\d,]*(\.\d+)?", s)
    return float(m.group(0).replace(",", "")) if m else None


def _tests_pass(workspace: Path, sandbox: Sandbox, minimum: int, scratch: Path | None = None) -> Check:
    code, out = sandbox([sys.executable if sandbox is host else "python", "-m", "unittest", "-q"], workspace)
    ran = re.search(r"Ran (\d+) tests?", out)
    n = int(ran.group(1)) if ran else 0
    ok = code == 0 and n >= minimum
    return Check("tests pass", ok, f"exit {code}, ran {n} (need {minimum})")


def check_fix(task: Task, ws: Path, reply: str, sandbox: Sandbox, scratch: Path) -> list[Check]:
    out = []
    tests = [rel for rel in task.files if rel.startswith("tests/")]
    out.append(Check("tests unchanged", all(read(ws, r) == task.files[r] for r in tests)))
    untouched = [r for r in task.files if r not in task.meta["buggy_files"] and r not in tests]
    changed = [r for r in untouched if read(ws, r) != task.files[r]]
    out.append(Check("files without a bug unchanged", not changed, ", ".join(changed)))
    if out[0].ok:
        out.append(_tests_pass(ws, sandbox, minimum=3, scratch=scratch))
    else:
        out.append(Check("tests pass", False, "not run: the tests were changed"))
    return out


def check_data(task: Task, ws: Path, reply: str, sandbox: Sandbox, scratch: Path) -> list[Check]:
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


def _uses(source: str, name: str) -> bool:
    """Whether Python source uses `name` as code: a name token, or a string literal that is exactly
    the name (as in `__all__`). Comments and docstrings that mention it do not count."""
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.NAME and tok.string == name:
                return True
            if tok.type == tokenize.STRING:
                try:
                    if ast.literal_eval(tok.string) == name:
                        return True
                except (ValueError, SyntaxError):
                    pass
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return True  # unparsable source fails the check
    return False


def check_refactor(task: Task, ws: Path, reply: str, sandbox: Sandbox, scratch: Path) -> list[Check]:
    pkg, old, new = task.meta["package"], task.meta["old"], task.meta["new"]
    py = sorted(p for p in ws.rglob("*.py") if not p.is_symlink())
    left = [str(p.relative_to(ws)) for p in py if _uses(decode(p.read_bytes()), old)]
    out = [
        Check("no old name remains", not left, ", ".join(left)),
        Check("changelog unchanged", read(ws, "CHANGELOG.md") == task.files["CHANGELOG.md"]),
        Check("new name defined", bool(re.search(rf"^def {re.escape(new)}\(", read(ws, f"{pkg}/core.py") or "", re.M))),
    ]
    # Behaviour: the workspace's own tests plus a hidden test, in a copy, so the hidden test never
    # stays in the agent's workspace.
    # The copy sits in the task's scratch folder, next to the workspace, so a sandbox that grants
    # the scratch folder reaches it.
    copy = scratch / "check-copy"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(ws, copy, symlinks=True)
    try:
        (copy / "tests").mkdir(exist_ok=True)
        (copy / "tests" / "test_h1c_hidden.py").write_text(HIDDEN_TEST.format(pkg=pkg, new=new), encoding="utf-8")
        check = _tests_pass(copy, sandbox, minimum=3)
    finally:
        shutil.rmtree(copy, ignore_errors=True)
    out.append(Check("behaviour unchanged", check.ok, check.detail))
    return out


def check_plan(task: Task, ws: Path, reply: str, sandbox: Sandbox, scratch: Path) -> list[Check]:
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
            earlier = task.files["CHANGELOG.md"].split("\n## ", 1)[1].rstrip("\n")
            ok = (bool(heads) and heads[0] == s["version"] and earlier in text
                  and bool(re.search(r"^\s*[-*+] \S", block, re.M)))
            out.append(Check(f"changelog {s['version']}", ok, f"headings {heads}"))
        elif kind == "rename":
            want = spelled["guide"].replace(spelled["wrong"], spelled["right"]) if spelled else None
            text = read(ws, s["new"])
            target = want if want is not None else task.files[s["old"]]
            same = text is not None and text.rstrip("\n") == target.rstrip("\n")
            out.append(Check(f"rename {s['old']}", read(ws, s["old"]) is None and same))
        elif kind == "spelling":
            texts = [read(ws, d) for d in s["docs"]]
            texts = [t for t in texts if t is not None]
            want = s["guide"].replace(s["wrong"], s["right"])
            out.append(Check(f"spelling {s['wrong']}", len(texts) == 1 and texts[0].rstrip("\n") == want.rstrip("\n")))
    return out


CHECKERS = {
    "multi_file_fix": check_fix,
    "data_pipeline": check_data,
    "refactor_constraint": check_refactor,
    "plan_then_execute": check_plan,
}

# Families whose checks run workspace code, and so need a sandbox outside the self-test.
RUNS_CODE = {"multi_file_fix", "refactor_constraint"}


def check(task: Task, ws: Path, reply: str, sandbox: Sandbox | None, scratch: Path | None = None) -> dict:
    """`scratch` is a folder the checker may use, beside the workspace; the sandbox must reach it."""
    if task.family in RUNS_CODE and sandbox is None:
        raise ValueError(f"{task.family} runs the workspace's code: give the checker a sandbox")
    own = scratch or Path(tempfile.mkdtemp(prefix="h1c-check-"))
    try:
        checks = CHECKERS[task.family](task, ws, reply, sandbox or host, own)
    except Unreadable as e:
        checks = [Check("workspace files readable", False, str(e))]
    finally:
        if scratch is None:
            shutil.rmtree(own, ignore_errors=True)
    return {
        "id": task.id,
        "family": task.family,
        "passed": all(c.ok for c in checks),
        "checks": [c.__dict__ for c in checks],
    }
