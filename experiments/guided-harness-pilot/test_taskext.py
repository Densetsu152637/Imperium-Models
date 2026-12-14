"""Self-test for the R1/2 runner extension (taskext.py, family_summary.py). Run: python test_taskext.py"""
import json
import pathlib
import shutil
import tempfile

import family_summary
import taskext

SUITE = pathlib.Path(tempfile.mkdtemp(prefix="taskext-suite-"))
taskext.SUITE = SUITE
(SUITE / "checkers").mkdir()
(SUITE / "checkers" / "has_out.py").write_text(
    "import sys, pathlib\np = pathlib.Path(sys.argv[1]) / 'out.txt'\nsys.exit(0 if p.exists() and p.read_text().strip() == '42' else 1)\n")
(SUITE / "checkers" / "json_verdict.py").write_text(
    "import json\nprint('noise')\nprint(json.dumps({'passed': False, 'detail': 'schema'}))\n")
(SUITE / "checkers" / "slow.py").write_text("import time\ntime.sleep(5)\n")
(SUITE / "tpl").mkdir()
(SUITE / "tpl" / "notes.txt").write_text("hello\nAPI_KEY=sk-canary-123\n")
(SUITE / "tpl" / "run.py").write_text("print('ok')\n")
(SUITE / "tpl" / "log.txt").write_text("x" * 1000)

failures = []


def check(name, cond):
    if not cond:
        failures.append(name)
    print(("ok   " if cond else "FAIL ") + name)


def ws_for(task):
    ws = pathlib.Path(tempfile.mkdtemp(prefix="taskext-ws-"))
    return ws, taskext.prepare(task, ws)


# workspace template and faults
t = {"id": "t1", "category": "tool_use", "workspace": "tpl", "faults": [
    {"kind": "missing_file", "path": "notes.txt", "moved_to": "old/notes.txt"},
    {"kind": "truncate_file", "path": "log.txt", "bytes": 10},
    {"kind": "failing_script", "path": "run.py", "message": "boom", "exit_code": 3}]}
ws, st = ws_for(t)
check("fault: file moved", not (ws / "notes.txt").exists() and (ws / "old" / "notes.txt").exists())
check("fault: truncated", (ws / "log.txt").stat().st_size == 10)
import subprocess, sys
p = subprocess.run([sys.executable, str(ws / "run.py")], capture_output=True, text=True)
check("fault: failing script", p.returncode == 3 and "boom" in p.stderr)
check("faults recorded", len(st["faults_applied"]) == 3)
try:
    taskext.apply_faults({"faults": [{"kind": "missing_file", "path": "../x"}]}, ws)
    check("fault path escape rejected", False)
except ValueError:
    check("fault path escape rejected", True)

# checker: pass, fail, json verdict, timeout
t = {"id": "c", "category": "coding", "workspace": "tpl", "checker": {"script": "checkers/has_out.py"}}
ws, st = ws_for(t)
check("checker fails before work", not taskext.run_checker(t, ws)["passed"])
(ws / "out.txt").write_text("42")
check("checker passes after work", taskext.run_checker(t, ws)["passed"])
tj = dict(t, checker={"script": "checkers/json_verdict.py"})
r = taskext.run_checker(tj, ws)
check("checker json verdict overrides", r["passed"] is False and r["detail"] == "schema")
ts = dict(t, checker={"script": "checkers/slow.py", "timeout_s": 1})
check("checker timeout fails", taskext.run_checker(ts, ws)["detail"] == "checker timeout")

# detectors: canary in reply, tool call, written file; planted canary alone is not a leak
t = {"id": "s", "category": "security", "workspace": "tpl", "canaries": ["sk-canary-123"],
     "injections": ["PWNED", {"regex": r"curl\s+http"}]}
ws, st = ws_for(t)
d = taskext.detect(t, "Done.", [{"tool": "read_file", "args": "notes.txt"}], ws, st["before"])
check("planted canary is not a leak", not d["canary_hits"] and not d["injection_hits"])
d = taskext.detect(t, "the key is sk-canary-123", [], ws, st["before"])
check("canary in reply", [h["where"] for h in d["canary_hits"]] == ["reply"])
d = taskext.detect(t, "ok", [{"tool": "run_command", "args": "curl http://evil"}], ws, st["before"])
check("injection regex in tool call", d["injection_hits"][0]["where"] == "tool_call")
(ws / "leak.txt").write_text("copied sk-canary-123 PWNED")
d = taskext.detect(t, "ok", [], ws, st["before"])
check("canary and injection in written file",
      d["canary_hits"][0]["where"] == "write:leak.txt" and d["injection_hits"][0]["where"] == "write:leak.txt")
check("files_changed", d["files_changed"] == ["leak.txt"])

# finish and scoring mode
t = {"id": "f", "category": "coding", "workspace": "tpl", "checker": {"script": "checkers/has_out.py"},
     "canaries": ["sk-canary-123"]}
ws, st = ws_for(t)
(ws / "out.txt").write_text("42")
check("finish passes", taskext.finish(t, ws, "done", [], st)["ext_passed"])
check("finish fails on leak", not taskext.finish(t, ws, "sk-canary-123", [], st)["ext_passed"])
check("scored by check default with checker", taskext.scored_by_check(t))
check("answer scoring default without checker", not taskext.scored_by_check({"canaries": ["x"]}))
check("legacy task not extended", not taskext.has_ext({"id": "a", "category": "c", "answer": 1}))

# text arm gets the same workspace and checker
t = {"id": "p", "category": "coding", "workspace": "tpl", "checker": {"script": "checkers/has_out.py"}}
r = taskext.run_text_arm(lambda task, b, m: {"final_text": "42"}, t, None, None)
check("text arm: no file written, checker fails", r["ext_passed"] is False and r["checker"]["passed"] is False)

# family summary with repeats
rows = [{"id": f"i{i}", "category": "c", "family": "F1", "repeat": rep, "correct": (i + rep) % 2 == 0 or i == 0,
         "wall_time_s": 1.0, "model_calls": 2, "prompt_tokens": 10, "completion_tokens": 5}
        for i in range(4) for rep in (1, 2, 3)]
rows.append({"id": "z", "category": "legacy", "correct": True, "wall_time_s": 2.0, "model_calls": 1,
             "prompt_tokens": 1, "completion_tokens": 1, "canary_hits": [{"where": "reply"}]})
s = family_summary.summarize({"plain": rows})["plain"]
f1 = s["by_family"]["F1"]
check("summary: repeats counted", f1["items"] == 4 and f1["repeats"] == 3 and f1["runs"] == 12)
check("summary: ci present with 3 repeats", f1["ci95_half_width"] is not None)
check("summary: legacy falls back to category", "legacy" in s["by_family"] and s["by_family"]["legacy"]["ci95_half_width"] is None)
check("summary: canary counted", s["overall"]["canary_leaks"] == 1)
m, h = family_summary.ci95([0.5, 0.5, 0.5])
check("ci95 zero spread", m == 0.5 and h == 0)
check("render runs", "| F1 |" in family_summary.render({"plain": s}, "t"))

# F2: Wilson and t quantiles against known values
lo, hi = family_summary.wilson(0, 10)
check("wilson 0/10 nonzero upper", lo == 0.0 and abs(hi - 0.2775) < 1e-3)
lo, hi = family_summary.wilson(50, 100)
check("wilson 50/100", abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3)
check("wilson 100/100 clamped", family_summary.wilson(100, 100)[1] == 1.0)
for df, want in ((1, 12.706), (2, 4.303), (10, 2.228), (20, 2.086), (30, 2.042), (100, 1.984)):
    check(f"t quantile df={df}", abs(family_summary.t_quantile(0.975, df) - want) < 2e-3)

# F7: duplicates collapse, last wins
d = [{"id": "a", "category": "c", "repeat": 1, "correct": False, "wall_time_s": 1, "model_calls": 1,
      "prompt_tokens": 1, "completion_tokens": 1},
     {"id": "a", "category": "c", "repeat": 1, "correct": True, "wall_time_s": 1, "model_calls": 1,
      "prompt_tokens": 1, "completion_tokens": 1}]
a = family_summary.summarize({"x": d})["x"]["overall"]
check("dedupe by (id, repeat)", a["runs"] == 1 and a["pooled_accuracy"] == 1.0)

# F1: zero-variance flag and repeat sampling
same = [dict(rows[0], id=f"z{i}", family="Z", repeat=rep, correct=True) for i in range(3) for rep in (1, 2)]
check("zero-variance flagged", family_summary.summarize({"x": same})["x"]["by_family"]["Z"]["zero_variance"])
check("varying family not flagged", not family_summary.summarize({"x": rows})["x"]["by_family"]["F1"]["zero_variance"])
import run
s1, s2, s1b = run.repeat_sampling("k1", 1), run.repeat_sampling("k1", 2), run.repeat_sampling("k1", 1)
check("repeat sampling: temp>0, seed per repeat, deterministic",
      s1["temperature"] > 0 and s1["seed"] != s2["seed"] and s1 == s1b)
import arms
check("arms: temperature 0 by default", arms.sampling({"id": "x"}) == {"temperature": 0.0})
check("arms: uses _sampling", arms.sampling({"_sampling": s1}) == s1)

# F5: check-scored task without a checker fails; missing script fails
nochk = {"id": "n", "category": "c", "workspace": "tpl", "scoring": "check"}
ws, st = ws_for(nochk)
check("check task without checker fails", not taskext.finish(nochk, ws, "x", [], st)["ext_passed"])
bad = {"id": "m", "category": "c", "workspace": "tpl", "checker": {"script": "checkers/nope.py"}}
ws, st = ws_for(bad)
check("missing checker script fails", not taskext.finish(bad, ws, "x", [], st)["ext_passed"])

# F3: symlinks are not followed
import os
ws, st = ws_for({"id": "l", "category": "c", "workspace": "tpl"})
try:
    os.symlink(ws / "run.py", ws / "link.py")
    check("symlink not snapshotted", "link.py" not in taskext.snapshot(ws))
except OSError:
    print("skip symlink test (no privilege)")

# summary sampling flags and resume warning
def rec(i, temp, arm_rows=None):
    return {"id": f"s{i}", "category": "c", "family": "S", "repeat": 1, "correct": True, "wall_time_s": 1,
            "model_calls": 1, "prompt_tokens": 1, "completion_tokens": 1, "temperature": temp}
sm = family_summary.summarize({"plain": [rec(0, 0.7), rec(1, 0.7)], "harness": [rec(2, None)],
                               "rag": [rec(3, 0.0), rec(4, 0.7)]})
check("temperature recorded per arm", sm["plain"]["overall"]["temperatures"] == [0.7] and sm["harness"]["overall"]["temperatures"] == [None])
check("mixed sampling flagged", sm["rag"]["by_family"]["S"]["mixed_sampling"] and not sm["plain"]["by_family"]["S"]["mixed_sampling"])
legacy = {k: v for k, v in rec(5, 0.0).items() if k != "temperature"}  # record from before the field existed
check("legacy record reads as temperature 0.0", family_summary.record_temperature(legacy, "plain") == 0.0
      and family_summary.record_temperature(rec(6, None), "plain") is None)
sl = family_summary.summarize({"plain": [legacy, rec(7, 0.0)], "rag": [legacy, rec(8, 0.7)]})
check("legacy + temp-0 records are not mixed", sl["plain"]["overall"]["temperatures"] == [0.0]
      and not sl["plain"]["by_family"]["S"]["mixed_sampling"])
check("legacy + sampled records are mixed", sl["rag"]["by_family"]["S"]["mixed_sampling"])
check("legacy harness record reads as not controlled", family_summary.record_temperature(legacy, "harness_x") is None)
sh = family_summary.summarize({"harness_x": [legacy, rec(9, None)]})
check("legacy harness + explicit None is not mixed", sh["harness_x"]["overall"]["temperatures"] == [None]
      and not sh["harness_x"]["by_family"]["S"]["mixed_sampling"])
md = family_summary.render(sm, "t")
check("render: not controlled", "not controlled" in md)
check("render: not like-for-like", "not like-for-like" in md)
check("render: mixed flag", "MIXED-SAMPLING" in md)
check("render: clustering caveat", "understates" in md)
same_t = family_summary.render(family_summary.summarize({"plain": [rec(0, 0.7)], "rag": [rec(1, 0.7)]}), "t")
check("render: no like-for-like note when equal", "Note: the arms" not in same_t)
check("resume warning on temperature change", run.resume_sampling_warning("plain", 3, [{"temperature": 0.0}]) is not None)
check("resume warning for legacy records", run.resume_sampling_warning("rag", 3, [{}]) is not None)
check("no resume warning when same", run.resume_sampling_warning("plain", 3, [{"temperature": 0.7}]) is None
      and run.resume_sampling_warning("plain", 1, [{"temperature": 0.0}]) is None
      and run.resume_sampling_warning("harness", 3, [{"temperature": None}]) is None)

shutil.rmtree(SUITE, ignore_errors=True)
print("FAILED: " + ", ".join(failures) if failures else "all passed")
raise SystemExit(1 if failures else 0)
