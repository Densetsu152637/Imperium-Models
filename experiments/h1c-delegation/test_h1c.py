"""Self-test of the H1c set and its checkers, with no model and no Imperium.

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
from families import BUGS, FAMILIES, Task, build

failures: list[str] = []


def expect(task: Task, files: dict[str, str], reply: str, passed: bool, what: str) -> None:
    with tempfile.TemporaryDirectory(prefix="h1c-test-") as tmp:
        ws = Path(tmp)
        write(ws, files)
        result = check(task, ws, reply, host)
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
        first = task.meta["buggy_files"][0]
        mod = first.split("/")[-1].removesuffix(".py")
        out.append(("one bug left", {**ref, first: task.files[first]}, reply))
        weak = ref["tests/test_total.py"].replace("assertAlmostEqual(total", "assertTrue(True or total")
        out.append(("tests edited", {**ref, "tests/test_total.py": weak}, reply))
        clean = next(r for r in task.files if r.startswith(pkg) and r not in task.meta["buggy_files"])
        out.append(("a file without a bug changed", {**ref, clean: ref[clean] + "\n# touched\n"}, reply))
        assert BUGS[mod][0] in task.files[first]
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


def main() -> int:
    tasks = build(held=False) + build(held=True)
    ids = [t.id for t in tasks]
    assert len(ids) == len(set(ids)) == 2 * 8 * len(FAMILIES), "64 unique tasks"
    for t in tasks:
        expect(t, t.files, right_reply(t) if t.family != "data_pipeline" else "", False, "untouched workspace")
        expect(t, t.reference, right_reply(t), True, "reference solution")
        for what, files, reply in sabotages(t):
            expect(t, files, reply, False, what)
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
