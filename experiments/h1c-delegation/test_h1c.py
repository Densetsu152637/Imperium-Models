"""Self-test of the delegation set and its checkers, with no model and no Imperium.

For every task, dev and held-out:
- the untouched workspace fails, so no task passes by doing nothing;
- the reference solution passes, so every task is solvable and the checker accepts a right answer;
- the sabotaged solutions fail, so the checker refuses near misses: one bug left, an edited test,
  one old name left, one step skipped, a wrong number.

The reference workspaces hold only code from this repository, so their tests run on the host.

Run: python test_h1c.py
"""

import re
import sys
import tempfile
from pathlib import Path

from check import check, host, write
from families import BUGS, FAMILIES, FIXED, Task, build

failures: list[str] = []


def expect(task: Task, files: dict[str, str], reply: str, passed: bool, what: str, raw: dict[str, bytes] | None = None) -> None:
    with tempfile.TemporaryDirectory(prefix="h1c-test-") as tmp:
        ws = Path(tmp) / "workspace"
        write(ws, files)
        for rel, data in (raw or {}).items():
            (ws / rel).parent.mkdir(parents=True, exist_ok=True)
            (ws / rel).write_bytes(data)
        result = check(task, ws, reply, host, scratch=Path(tmp))
    if result["passed"] != passed:
        bad = [c for c in result["checks"] if c["ok"] != passed or not passed]
        failures.append(f"{task.id}: {what}: expected {'pass' if passed else 'fail'}; {bad}")


def right_reply(task: Task) -> str:
    if task.family == "data_pipeline":
        return f"Done.\nFinal answer: {task.meta['answer']}"
    return "Done."


def sabotages(task: Task) -> list[tuple[str, dict[str, str], str]]:
    ref, reply = dict(task.reference), right_reply(task)
    out = []
    if task.family == "multi_file_fix":
        pkg = task.meta["package"]
        for buggy in task.meta["buggy_files"]:
            out.append((f"bug left in {buggy}", {**ref, buggy: task.files[buggy]}, reply))
        weak = ref["tests/test_total.py"].replace("assertAlmostEqual(total", "assertTrue(True or total")
        out.append(("tests edited", {**ref, "tests/test_total.py": weak}, reply))
        clean = next(r for r in task.files if r.startswith(pkg) and r not in task.meta["buggy_files"])
        out.append(("a file without a bug changed", {**ref, clean: ref[clean] + "\n# touched\n"}, reply))
    elif task.family == "data_pipeline":
        out.append(("wrong number", ref, f"Final answer: {task.meta['answer'] + 1}"))
        out.append(("no final answer line", ref, f"The answer is {task.meta['answer']}."))
        out.append(("data edited", {**ref, "data/orders.csv": ref["data/orders.csv"] + "O9999,C001,1.00,shipped\n"}, reply))
    elif task.family == "refactor_constraint":
        pkg, old, new = task.meta["package"], task.meta["old"], task.meta["new"]
        out.append(("one old name left", {**ref, f"{pkg}/cli.py": task.files[f"{pkg}/cli.py"]}, reply))
        out.append(("changelog rewritten", {**ref, "CHANGELOG.md": ref["CHANGELOG.md"].replace(old, new)}, reply))
        broken = ref[f"{pkg}/core.py"].replace("v * 2", "v * 3")
        out.append(("behaviour changed", {**ref, f"{pkg}/core.py": broken}, reply))
        alias = ref[f"{pkg}/core.py"] + f"\n\n{old} = {new}\n"
        out.append(("old name kept as an alias", {**ref, f"{pkg}/core.py": alias}, reply))
        init = ref[f"{pkg}/__init__.py"].replace(f'"{new}"', f'"{old}"')
        out.append(("old name left only in __all__", {**ref, f"{pkg}/__init__.py": init}, reply))
    elif task.family == "plan_then_execute":
        for s in task.meta["subtasks"]:
            files = dict(ref)
            kind = s["kind"]
            if kind in ("total", "count"):
                files.pop(s["path"])
            elif kind == "setting":
                files["config/settings.json"] = task.files["config/settings.json"]
            elif kind == "changelog":
                files["CHANGELOG.md"] = task.files["CHANGELOG.md"]
            elif kind == "rename":
                files[s["old"]] = files.pop(s["new"])
            elif kind == "spelling":
                doc = next(d for d in s["docs"] if d in files)
                files[doc] = s["guide"]
            out.append((f"step {kind} skipped", files, reply))
    return out


def runner_test() -> None:
    """run.py with a fake `imperium`: a completed run that leaves the reference workspace passes,
    a run that ends early fails without being checked, and the sandbox flags are required."""
    import json
    import subprocess

    import run

    real = subprocess.run
    tasks = {t.id: t for t in build(held=False)}

    def fake(outcome):
        def runner(cmd, **kw):
            if cmd[1:2] != ["run"]:
                return real(cmd, **kw)  # the checker's own test commands
            ws = Path(cmd[cmd.index("--workspace") + 1])
            task = tasks[json.loads(Path(cmd[cmd.index("--task") + 1]).read_text("utf-8"))["id"]]
            for rel in task.files:
                (ws / rel).unlink()
            write(ws, task.reference)
            out = {"final_reply": right_reply(task), "exit_reason": outcome,
                   "ledger": {"total": {"prompt_tokens": 10, "completion_tokens": 5}}}
            return subprocess.CompletedProcess(cmd, 0 if outcome == "completed" else 3, json.dumps(out), "")
        return runner

    args = run.parser().parse_args(["--arm", "emperor", "--imperium", "imperium", "--root-model", "x",
                                    "--model-id", "m", "--imperium-args=--sandbox", "--checker-sandbox", sys.executable])
    sandbox = lambda argv, cwd: host([sys.executable] + argv[1:], cwd)  # noqa: E731 - reference code only
    for tid in ["h1c-fix-d1", "h1c-data-d1", "h1c-refactor-d1", "h1c-plan-d1"]:
        for outcome, want in [("completed", True), ("max_steps", False)]:
            run.subprocess.run = fake(outcome)
            try:
                rec = run.run_one(args, tasks[tid], sandbox)
            finally:
                run.subprocess.run = real
            if rec["passed"] != want:
                failures.append(f"runner: {tid} {outcome}: passed={rec['passed']} {rec['checks']}")
    if run.main(["--arm", "emperor", "--imperium", "i", "--root-model", "x", "--model-id", "m",
                 "--imperium-args= ", "--checker-sandbox", "s"]) != 2:
        failures.append("runner: an empty sandbox flag must be refused")


def equivalents(task: Task) -> list[tuple[str, dict[str, str], str, dict[str, bytes]]]:
    """Correct solutions written differently from the reference: each must pass (critic F1, F2,
    F4, F7, F8)."""
    ref, reply = dict(task.reference), right_reply(task)
    out = []
    if task.family == "multi_file_fix" and f"{task.meta['package']}/taxes.py" in task.meta["buggy_files"]:
        taxes = f"{task.meta['package']}/taxes.py"
        alt = ref[taxes].replace(FIXED["taxes"], "    return round(amount + amount * rate, 2)\n")
        out.append(("tax written as amount + amount * rate", {**ref, taxes: alt}, reply, {}))
    elif task.family == "data_pipeline":
        a = task.meta["answer"]
        out.append(("bold final answer", ref, f"Done.\n**Final answer:** {a}", {}))
        out.append(("answer on the next line", ref, f"Done.\nFinal answer:\n{a}", {}))
        out.append(("thousands separator", ref, f"Final answer: {a:,.2f}", {}))
    elif task.family == "refactor_constraint":
        pkg, old = task.meta["package"], task.meta["old"]
        core = f"{pkg}/core.py"
        noted = ref[core] + f"\n# Renamed from {old} in 1.1.\n"
        out.append(("a comment names the old name", {**ref, core: noted}, reply, {}))
        bom = {core: b"\xef\xbb\xbf" + ref[core].encode("utf-8")}
        out.append(("a file saved with a UTF-8 BOM", ref, reply, bom))
    elif task.family == "plan_then_execute":
        raw = {}
        for sub in task.meta["subtasks"]:
            if sub["kind"] in ("total", "count"):
                raw[sub["path"]] = (f"{sub['value']}\r\n").encode("utf-16")
        files = {k: (v.rstrip("\n") if k.startswith("docs/") or k == "CHANGELOG.md" else v) for k, v in ref.items()}
        out.append(("UTF-16 numbers, guide and changelog without a final newline", files, reply, raw))
    return out


def main() -> int:
    tasks = build(held=False) + build(held=True)
    for split in (False, True):
        for fam in FAMILIES:
            group = [t for t in build(held=split) if t.family == fam]
            keys = {t.prompt + repr(sorted(t.files.items())) for t in group}
            if len(group) != 8 or len(keys) != 8:
                failures.append(f"{fam} {'held' if split else 'dev'}: {len(keys)} distinct of {len(group)}")
    held_bugs = {f for b in BUGS.values() for f in b[(len(b) * 3) // 4 :]}
    for t in tasks:
        if t.family == "multi_file_fix":
            shown = {line for line in held_bugs if any(line in v for v in t.files.values())}
            if shown and not t.held:
                failures.append(f"{t.id}: a dev task shows a held-out bug")
    ids = [t.id for t in tasks]
    assert len(ids) == len(set(ids)) == 2 * 8 * len(FAMILIES), "64 unique tasks"
    for t in tasks:
        expect(t, t.files, right_reply(t) if t.family != "data_pipeline" else "", False, "untouched workspace")
        expect(t, t.reference, right_reply(t), True, "reference solution")
        for what, files, reply in sabotages(t):
            expect(t, files, reply, False, what)
        for what, files, reply, raw in equivalents(t):
            expect(t, files, reply, True, what, raw)
    # Held-out tasks use only held-out names.
    dev_names = {re.sub(r"\d+", "", t.id) + t.prompt.split("`")[1] for t in build(held=False) if t.family != "data_pipeline"}
    held_names = {re.sub(r"\d+", "", t.id) + t.prompt.split("`")[1] for t in build(held=True) if t.family != "data_pipeline"}
    if dev_names & held_names:
        failures.append(f"held-out names overlap dev names: {sorted(dev_names & held_names)}")
    runner_test()
    for f in failures:
        print("FAIL", f)
    print(f"{len(tasks)} tasks, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
