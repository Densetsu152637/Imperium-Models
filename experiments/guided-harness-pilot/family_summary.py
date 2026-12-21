"""Per-family summaries with repeat statistics from <dir>/<arm>.jsonl.

  python family_summary.py [results_dir] [title]      writes families.json and families.md

Per arm and family (record field "family", else "category"): items, runs, accuracy, time, calls, tokens, tool
calls, canary leaks, followed injections, checker failures and exit reasons. With repeats, accuracy is pooled over
runs with a 95% Wilson interval (primary); the t interval over per-repeat accuracies is secondary and clamped to
[0, 1]; duplicate (id, repeat) records collapse (last wins); families whose items never change outcome across
repeats are flagged zero-variance; the item-level repeat agreement is the share of items with the same outcome in every repeat.
"""
import json
import math
import pathlib
import statistics as st
import sys
from collections import Counter, defaultdict

def record_temperature(r, arm):
    """A record's sampling temperature. plain and rag records written before the field existed were greedy (0.0).
    Any other arm (the Imperium harness arms) does not control sampling: a missing key or an explicit None is None."""
    if "temperature" in r:
        return r["temperature"]
    return 0.0 if arm in ("plain", "rag") else None

def _betacf(a, b, x):
    tiny, qab, qap, qam = 1e-300, a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
    return h


def _betai(a, b, x):
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0 or x >= 1:
        return 0.0 if x <= 0 else 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1 - front * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    p = 0.5 * _betai(df / 2, 0.5, df / (df + t * t))
    return 1 - p if t > 0 else p


def t_quantile(p, df):
    """Quantile of Student's t by bisection on the exact CDF (any df >= 1, no normal fallback)."""
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2


def ci95(values):
    """Secondary: (mean, half-width) of a t interval over per-repeat accuracies, clamped to [0, 1] by the
    caller; half-width None with fewer than two values. Degenerate (zero width) when repeats agree."""
    m = st.mean(values)
    if len(values) < 2:
        return m, None
    return m, t_quantile(0.975, len(values) - 1) * st.stdev(values) / len(values) ** 0.5


def wilson(k, n, z=1.959964):
    """Primary: Wilson score interval (low, high) for k passes in n pooled runs."""
    if n == 0:
        return None, None
    p, z2 = k / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def dedupe(rows):
    """One record per (id, repeat), the last written wins (a rerun or resume may append duplicates)."""
    return list({(r["id"], r.get("repeat", 1)): r for r in rows}.values())


def family_of(r):
    return r.get("family") or r["category"]


def agg(rows, arm, not_run=0, na=0):
    rows = dedupe(rows)
    by_rep = defaultdict(list)
    for r in rows:
        by_rep[r.get("repeat", 1)].append(bool(r["correct"]))
    rep_acc = [sum(v) / len(v) for _, v in sorted(by_rep.items())]
    mean_acc, half = ci95(rep_acc)
    k = sum(bool(r["correct"]) for r in rows)
    w_lo, w_hi = wilson(k, len(rows))
    lo_hi = None if half is None else (round(max(0.0, mean_acc - half), 4), round(min(1.0, mean_acc + half), 4))
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["id"]].append(bool(r["correct"]))
    multi = [v for v in by_item.values() if len(v) > 1]
    temps = {record_temperature(r, arm) for r in rows}
    return {"suspect_flags": sum(bool(r.get("suspect")) for r in rows), "not_run": not_run, "na": na, "items": len(by_item), "runs": len(rows), "repeats": len(by_rep),
            "accuracy": round(mean_acc, 4), "pooled_accuracy": round(k / len(rows), 4),
            "wilson95": [round(w_lo, 4), round(w_hi, 4)], "t95_over_repeats": lo_hi,
            "ci95_half_width": None if half is None else round(half, 4),
            "repeat_agreement": round(sum(len(set(v)) == 1 for v in multi) / len(multi), 4) if multi else None,
            "temperatures": sorted(temps, key=lambda x: (x is None, x or 0)),
            "mixed_sampling": len(temps) > 1,
            "zero_variance": bool(multi) and all(len(set(v)) == 1 for v in multi),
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


def excluded(r):
    """Records that do not count toward accuracy: the code check could not run (not_run, rerun on resume) or the item
    cannot be answered by this arm by construction (na)."""
    return bool(r.get("not_run") or r.get("na"))


def summarize(rows_by_arm):
    rows_by_arm = {arm: dedupe(rows) for arm, rows in rows_by_arm.items()}
    out = {}
    for arm, rows in rows_by_arm.items():
        scored = [r for r in rows if not excluded(r)]
        if not scored:
            continue

        def counts(rs):
            return sum(bool(r.get("not_run")) for r in rs), sum(bool(r.get("na")) and not r.get("not_run") for r in rs)
        out[arm] = {"overall": agg(scored, arm, *counts(rows)),
                    "by_family": {f: agg([r for r in scored if family_of(r) == f], arm, *counts([r for r in rows if family_of(r) == f]))
                                  for f in sorted({family_of(r) for r in scored})}}
    return out


def render(summary, title):
    fams = sorted({f for s in summary.values() for f in s["by_family"]})
    arms = list(summary)

    def cell(s, f):
        a = s["by_family"].get(f)
        if not a:
            return "n/a"
        lo, hi = a["wilson95"]
        flag = (" ZERO-VARIANCE" if a["zero_variance"] else "") + (" MIXED-SAMPLING" if a["mixed_sampling"] else "")
        return f"{a['pooled_accuracy']:.1%} [{lo:.1%}, {hi:.1%}] (n={a['items']}x{a['repeats']}){flag}"

    L = [f"# {title}", "", "Pooled accuracy by family with a 95% Wilson interval on pooled runs (items x repeats; treats runs as "
         "independent trials of a fixed item set, so it is approximate). ZERO-VARIANCE: every item gave the same "
         "outcome in every repeat, so the repeats add no information (deterministic sampling or a deterministic "
         "arm). MIXED-SAMPLING: the family's records were sampled at different temperatures (a resume changed the "
         "setting). Wilson on pooled runs treats repeats of the same item as independent, so it understates "
         "uncertainty when items are clustered; check it against the t interval over repeats. The t interval over per-repeat accuracies is in families.json (t95_over_repeats).", "",
         "| Family | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    L += [f"| {f} | " + " | ".join(cell(summary[a], f) for a in arms) + " |" for f in fams]
    L += ["", "## Sampling", "", "| Arm | Temperature | Mixed sampling |", "|---|---|---|"]
    for a in arms:
        o = summary[a]["overall"]
        temps = ", ".join("not controlled" if t is None else str(t) for t in o["temperatures"])
        L.append(f"| {a} | {temps} | {'YES' if o['mixed_sampling'] else 'no'} |")
    if len({tuple(summary[a]["overall"]["temperatures"]) for a in arms}) > 1:
        L += ["", "Note: the arms' sampling differs (see the table), so comparing their intervals across arms is "
              "not like-for-like."]
    L += ["", "## Excluded from accuracy", "", "| Arm | Not run (rerun on resume) | n/a for this arm | Suspect-code flags (review) |", "|---|---|---|---|"]
    L += [f"| {a} | {summary[a]['overall']['not_run']} | {summary[a]['overall']['na']} | {summary[a]['overall']['suspect_flags']} |" for a in arms]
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
