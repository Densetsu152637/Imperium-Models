"""Run one arm over the suite, appending one JSON record per item (resumable).

  python run.py --arm plain|rag|harness [--out results] [--per-cat N] [--ids a,b] [--repeat N]
Records carry "repeat" (1-based); a rerun resumes per (id, repeat). Workspace tasks: see taskext.py.
Requires llama-server on 127.0.0.1:8099 (see README.md).
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import arms
import llm
from bm25 import BM25
from grounding import grounded, grounded_all
from scoring import score

import suite_cfg
import taskext

HERE = pathlib.Path(__file__).parent
REPEAT_TEMPERATURE = 0.7  # the pilot documents no sampling default; used only when --repeat > 1


def repeat_sampling(task_id, rep):
    """Seed deterministic from (task, repeat), so a rerun reproduces a repeat but repeats differ."""
    seed = int.from_bytes(hashlib.sha256(f"{task_id}:{rep}".encode()).digest()[:4], "big") & 0x7FFFFFFF
    return {"temperature": REPEAT_TEMPERATURE, "seed": seed}
# Pluggable backends: fn(task, bm25, meter) -> {"final_text": str, ...optional extras}. The harness arm is
# registered below once its backend (Imperium headless) is available.
ARMS = {"plain": arms.run_plain, "rag": arms.run_rag}
try:
    import imperium_backend
    ARMS["harness"] = imperium_backend.run_imperium
    ARMS["harness_note"] = imperium_backend.run_imperium_note
    ARMS["harness_refined"] = imperium_backend.run_imperium_refined
    ARMS["harness_full"] = imperium_backend.run_imperium_full
    ARMS["harness_note_full"] = imperium_backend.run_imperium_note_full
    ARMS["harness_refined_v4"] = imperium_backend.run_imperium_refined_v4
except ImportError:
    pass


def resume_sampling_warning(arm, repeat, old):
    """Message when existing records were sampled at a different temperature than this run will use."""
    if arm not in ("plain", "rag"):
        return None  # Imperium arms: sampling is not controlled, nothing to compare
    now = repeat_sampling("x", 1)["temperature"] if repeat > 1 else 0.0
    had = sorted({r.get("temperature", 0.0) for r in old if r.get("temperature", 0.0) != now})
    if had:
        return (f"resuming {arm} at temperature {now} but existing records used {had}; the results mix sampling "
                "settings (the summary flags the family 'mixed sampling'). Use a fresh --out for a clean run.")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--out", default="results")
    ap.add_argument("--per-cat", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--repeat", type=int, default=1, help="run every item this many times (tier 2 repeats)")
    a = ap.parse_args()
    tasks = [json.loads(line) for line in open(suite_cfg.TASKS, encoding="utf-8")]
    if a.ids:
        want = set(a.ids.split(","))
        tasks = [t for t in tasks if t["id"] in want]
    if a.per_cat:
        seen, keep = {}, []
        for t in tasks:
            seen[t["category"]] = seen.get(t["category"], 0) + 1
            if seen[t["category"]] <= a.per_cat:
                keep.append(t)
        tasks = keep
    out_dir = HERE / a.out
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{a.arm}.jsonl"
    done = set()
    if path.exists():
        old = [json.loads(line) for line in open(path, encoding="utf-8")]
        done = {(r["id"], r.get("repeat", 1)) for r in old if not r.get("not_run")}  # not-run items are retried
        warn = resume_sampling_warning(a.arm, a.repeat, old)
        if warn:
            print("!" * 70, f"WARNING: {warn}", "!" * 70, sep=chr(10), file=sys.stderr, flush=True)
    bm25 = BM25(suite_cfg.KB)
    llm.chat([{"role": "user", "content": "Say OK."}], llm.Meter(), max_tokens=4)  # warm-up, not recorded
    fn = ARMS[a.arm]
    t_start = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for i, (t, rep) in enumerate((t, r) for r in range(1, a.repeat + 1) for t in tasks):
            if (t["id"], rep) in done:
                continue
            meter = llm.Meter()
            rec = {"id": t["id"], "category": t["category"], "arm": a.arm, "gold": t.get("answer"), "error": None,
                   "family": taskext.family(t), "repeat": rep, "na": a.arm in (t.get("na_arms") or []),
                   "escalated": None, "steps": None}
            # repeat > 1: sampled runs with a recorded seed (plain and rag); repeat = 1 keeps temperature 0.
            # Imperium arms sample as the product does; their temperature and seed are not controlled here.
            sam = repeat_sampling(t["id"], rep) if a.repeat > 1 else {"temperature": 0.0}
            if a.repeat > 1:
                t = dict(t, _sampling=sam)
            rec["temperature"] = sam["temperature"] if a.arm in ("plain", "rag") else None
            rec["seed"] = sam.get("seed") if a.arm in ("plain", "rag") else None
            t0 = time.perf_counter()
            try:
                if taskext.has_ext(t) and a.arm in ("plain", "rag"):
                    r = taskext.run_text_arm(fn, t, bm25, meter)
                else:
                    r = fn(t, bm25, meter)
                text = r["final_text"]
                if taskext.scored_by_check(t):  # checker and detectors decide; no answer line is required
                    correct, parsed = r.get("ext_passed", False), text.strip()[:200] or None
                else:
                    correct, parsed = score(t, text)
                    if t.get("scoring") == "answer+ext":  # the answer and the checker/detector/call rules must both pass
                        correct = bool(correct) and r.get("ext_passed", False)
                rec.update(final_answer=parsed, correct=bool(correct), escalated=r.get("escalated"),
                           steps=r.get("steps"), abstained=r.get("abstained"), stop_reason=r.get("stop_reason"),
                           escalation_reason=r.get("escalation_reason"), samples=r.get("samples"),
                           retrieved=r.get("retrieved"), trace=r.get("trace"), output=r.get("output"))
                for k in ("exit_code", "exit_reason", "tool_calls", "failed_tool_calls", "imperium_wall_ms",
                          "prompt_hash", "variant_hash", "variant_warnings", "cached_tokens", "runtime_error", "endpoint_errors", "stderr",
                          "checker", "not_run", "suspect", "faults_applied", "canary_hits", "injection_hits", "missing_calls", "excess_calls", "forbidden_hits", "files_changed", "ext_passed"):
                    if k in r:
                        rec[k] = r[k]
                if parsed is None and not taskext.scored_by_check(t):
                    rec["error"] = "no_final_answer_line"
            except Exception as e:  # an erroring item counts as wrong and is recorded
                rec.update(final_answer=None, correct=False, error=f"{type(e).__name__}: {e}")
            rec["grounded"] = grounded(t, rec)
            rec["grounded_all"] = grounded_all(t, rec)
            rec.update(wall_time_s=round(time.perf_counter() - t0, 3), model_calls=meter.calls,
                       prompt_tokens=meter.prompt_tokens, completion_tokens=meter.completion_tokens)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{a.arm}] r{rep} {i + 1}/{len(tasks) * a.repeat} {t['id']} correct={rec['correct']} {rec['wall_time_s']}s "
                  f"calls={meter.calls} esc={rec['escalated']} ans={rec['final_answer']!r}", flush=True)
    print(f"[{a.arm}] finished in {time.time() - t_start:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
