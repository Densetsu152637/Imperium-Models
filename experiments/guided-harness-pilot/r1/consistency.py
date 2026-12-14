"""Robustness (family 11) summary: accuracy plus consistency per area and arm.

python -m r1.consistency [results_dir]   (default results; reads suite/r1/tasks.jsonl for the group ids)
Consistency is the fraction of groups whose items all produced the same parsed answer (a missing answer counts as its
own value, so a group of five empty answers is 'consistent' but scores 0 accuracy)."""
import json
import pathlib
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent.parent


def summarise(tasks, records):
    group = {t["id"]: t.get("group") for t in tasks if t.get("group")}
    acc, groups = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["id"] in group:
            acc[(r["category"], r["arm"])].append(bool(r.get("correct")))
            groups[(r["category"], r["arm"])][(group[r["id"]], r.get("repeat", 1))].append(str(r.get("final_answer")).strip().lower())
    out = {}
    for key, a in acc.items():
        gs = groups[key]
        full = [v for v in gs.values() if len(v) == 5]
        out[key] = {"items": len(a), "accuracy": sum(a) / len(a), "groups": len(full),
                    "consistency": (sum(len(set(v)) == 1 for v in full) / len(full)) if full else None}
    return out


def main():
    res = HERE / (sys.argv[1] if len(sys.argv) > 1 else "results")
    tasks = [json.loads(line) for line in open(HERE / "suite/r1/tasks.jsonl", encoding="utf-8")]
    recs = [json.loads(line) for p in sorted(res.glob("*.jsonl")) for line in open(p, encoding="utf-8")]
    for (area, arm), v in sorted(summarise(tasks, recs).items()):
        c = "n/a" if v["consistency"] is None else f"{v['consistency']:.2f}"
        print(f"{area} {arm}: accuracy {v['accuracy']:.2f} over {v['items']} items, consistency {c} over {v['groups']} groups")


if __name__ == "__main__":
    main()
