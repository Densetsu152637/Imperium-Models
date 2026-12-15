"""Summarises delegation-set results: the pass rate per arm and family, tokens per pass, and time per pass.

Acceptance: Emperor's pass rate on this set is at least `std:default`'s, with fewer
tokens per pass. Noise is the spread between two repeat runs of `std:default`; put the second
run in a separate `--out` folder and summarise both.

Run: python summarize.py [results folder]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(folder: Path) -> dict:
    out = {}
    for path in sorted(folder.glob("*.jsonl")):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_family = defaultdict(list)
        for r in records:
            by_family[r["family"]].append(r)
        passes = [r for r in records if r["passed"]]
        known = [r for r in records if r.get("prompt_tokens") is not None and r.get("completion_tokens") is not None]
        unknown = len(records) - len(known)
        tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in known)
        wall = sum(r.get("wall_s", 0) for r in records)
        out[path.stem] = {
            "tasks": len(records),
            "passed": len(passes),
            "pass_rate": round(len(passes) / len(records), 3) if records else None,
            # Null when any run reported no tokens: a hung arm must not look cheap.
            "tokens_per_pass": round(tokens / len(passes)) if passes and not unknown else None,
            "runs_without_tokens": unknown,
            "seconds_per_pass": round(wall / len(passes), 1) if passes else None,
            "not_completed": sum(1 for r in records if r.get("exit_reason") != "completed"),
            "families": {f: f"{sum(r['passed'] for r in rs)}/{len(rs)}" for f, rs in sorted(by_family.items())},
        }
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
    print(json.dumps(summarize(folder), indent=2))
