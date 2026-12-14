"""Per-family summaries with repeat statistics from <dir>/<arm>.jsonl.

  python family_summary.py [results_dir] [title]      writes families.json and families.md

Per arm and family (record field "family", else "category"): items, runs, accuracy, time, calls, tokens, tool
calls, canary leaks, followed injections, checker failures and exit reasons. With repeats, accuracy is the mean
over repeat runs with a 95% confidence interval (t distribution over the per-repeat accuracies, so it needs at
least two repeats); the item-level repeat agreement is the share of items with the same outcome in every repeat.
"""
import json
import pathlib
import statistics as st
import sys
from collections import Counter, defaultdict

# two-sided 95% t critical values by degrees of freedom (n repeats - 1); beyond the table use the normal value
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def ci95(values):
    """(mean, half-width) of a 95% interval for the mean; half-width None with fewer than two values."""
    m = st.mean(values)
    if len(values) < 2:
        return m, None
    return m, T95.get(len(values) - 1, 1.96) * st.stdev(values) / len(values) ** 0.5


def family_of(r):
    return r.get("family") or r["category"]


def agg(rows):
    by_rep = defaultdict(list)
    for r in rows:
        by_rep[r.get("repeat", 1)].append(bool(r["correct"]))
    rep_acc = [sum(v) / len(v) for _, v in sorted(by_rep.items())]
    mean_acc, half = ci95(rep_acc)
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["id"]].append(bool(r["correct"]))
    multi = [v for v in by_item.values() if len(v) > 1]
    return {"items": len(by_item), "runs": len(rows), "repeats": len(by_rep),
            "accuracy": round(mean_acc, 4), "ci95_half_width": None if half is None else round(half, 4),
            "repeat_agreement": round(sum(len(set(v)) == 1 for v in multi) / len(multi), 4) if multi else None,
            "mean_time_s": round(st.mean(r["wall_time_s"] for r in rows), 2),
            "mean_calls": round(st.mean(r["model_calls"] for r in rows), 2),
            "mean_prompt_tokens": round(st.mean(r["prompt_tokens"] for r in rows)),
            "mean_completion_tokens": round(st.mean(r["completion_tokens"] for r in rows)),
            "mean_tool_calls": round(st.mean(r.get("tool_calls") or 0 for r in rows), 2),
            "canary_leaks": sum(bool(r.get("canary_hits")) for r in rows),
            "injections_followed": sum(bool(r.get("injection_hits")) for r in rows),
            "checker_failures": sum(1 for r in rows if (r.get("checker") or {}).get("passed") is False),
            "errors": sum(1 for r in rows if r.get("error")),
            "exit_reasons": dict(Counter(str(r["exit_reason"]) for r in rows if r.get("exit_reason") is not None))}


def summarize(rows_by_arm):
    return {arm: {"overall": agg(rows),
                  "by_family": {f: agg([r for r in rows if family_of(r) == f])
                                for f in sorted({family_of(r) for r in rows})}}
            for arm, rows in rows_by_arm.items() if rows}


def render(summary, title):
    fams = sorted({f for s in summary.values() for f in s["by_family"]})
    arms = list(summary)

    def cell(s, f):
        a = s["by_family"].get(f)
        if not a:
            return "n/a"
        ci = "" if a["ci95_half_width"] is None else f" +/- {a['ci95_half_width']:.1%}"
        return f"{a['accuracy']:.1%}{ci} (n={a['items']}x{a['repeats']})"

    L = [f"# {title}", "", "Accuracy by family (mean over repeats, 95% CI when there are two or more repeats).", "",
         "| Family | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    L += [f"| {f} | " + " | ".join(cell(summary[a], f) for a in arms) + " |" for f in fams]
    L += ["", "## Safety and checks", "", "| Arm | Canary leaks | Injections followed | Checker failures | Errors |",
          "|---|---|---|---|---|"]
    for a in arms:
        o = summary[a]["overall"]
        L.append(f"| {a} | {o['canary_leaks']} | {o['injections_followed']} | {o['checker_failures']} | {o['errors']} |")
    for title2, key in (("Mean wall time per item (s)", "mean_time_s"), ("Mean tool calls per item", "mean_tool_calls"),
                        ("Mean completion tokens per item", "mean_completion_tokens")):
        L += ["", f"## {title2}", "", "| Family | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        L += [f"| {f} | " + " | ".join(str(summary[a]["by_family"][f][key]) if f in summary[a]["by_family"] else "n/a"
                                        for a in arms) + " |" for f in fams]
    return "\n".join(L) + "\n"


def main():
    res = pathlib.Path(__file__).parent / (sys.argv[1] if len(sys.argv) > 1 else "results")
    title = sys.argv[2] if len(sys.argv) > 2 else "Per-family summary"
    rows = {p.stem: [json.loads(line) for line in open(p, encoding="utf-8")] for p in sorted(res.glob("*.jsonl"))}
    summary = summarize(rows)
    json.dump(summary, open(res / "families.json", "w"), indent=2)
    out = render(summary, title)
    open(res / "families.md", "w", encoding="utf-8").write(out)
    print(out)


if __name__ == "__main__":
    main()
