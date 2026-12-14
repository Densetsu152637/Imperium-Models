"""Build every registered area: python -m r1.build [--out DIR] [--areas K01,K02] [--no-validate]"""
import argparse
import hashlib
import json
import pathlib
import shutil
import sys

from . import core

HERE = pathlib.Path(__file__).resolve().parent.parent
FAMILY_MODULES = ["fam_knowledge", "fam_reasoning", "fam_coding", "fam_codebase", "fam_design", "fam_agentic", "fam_data", "fam_misc"]


def load():
    import importlib
    for m in FAMILY_MODULES:
        importlib.import_module(f"r1.{m}")


def build(only=None):
    load()
    core.Ctx.used_names.clear()
    tasks = {}
    for a in sorted(core.REGISTRY.values(), key=lambda a: (a.family, a.id)):
        if only and a.id not in only:
            continue
        tasks[a.id] = core.build_area(a)
    return tasks


def _one(args):
    a, t = args
    try:
        return a.validate(t) if a.validate else []
    except Exception as e:  # a validator that cannot parse an item is a failure
        return [f"{t['id']}: validator error {type(e).__name__}: {e}"]


def validate(tasks, workers=8):
    errs, jobs = [], []
    for aid, ts in tasks.items():
        a = core.REGISTRY[aid]
        if len(ts) != a.n:
            errs.append(f"{aid}: {len(ts)} items, expected {a.n}")
        if len(ts) < 20 and not a.judged:
            errs.append(f"{aid}: fewer than 20 items")
        ids = [t["id"] for t in ts]
        if len(set(ids)) != len(ids):
            errs.append(f"{aid}: duplicate item ids")
        jobs += [(a, t) for t in ts]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(_one, jobs):
            errs += r
    return errs


def write(tasks, out):
    out = pathlib.Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "ws").mkdir(parents=True)
    kb, rows, judged, manifest = [], [], [], {}
    for aid, ts in tasks.items():
        a = core.REGISTRY[aid]
        for t in ts:
            t = dict(t)
            for j, tx in enumerate(t.pop("_kb", [])):
                kb.append({"id": f"{t['id']}-f{j:02d}", "text": tx, "topic": f"{aid.lower()}.md"})
            rep = t.pop("_replay", None)
            if rep:
                (out / "replay").mkdir(exist_ok=True)
                (out / "replay" / f"{t['id']}.replay.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + chr(10), encoding="utf-8", newline=chr(10))
            for rel, txt in (t.pop("_ws", {}) or {}).items():
                p = out / "ws" / t["id"] / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt, encoding="utf-8", newline="\n")
            (judged if a.judged else rows).append(t)
        manifest[aid] = {"family": a.family, "name": a.name, "scoring": a.scoring, "items": len(ts),
                         "judged": a.judged}
    for name, data in (("tasks.jsonl", rows), ("judged.jsonl", judged), ("kb.jsonl", kb)):
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    from . import fam_codebase
    if fam_codebase.REPO:
        for rel, txt in fam_codebase.REPO.items():
            q = out / "repo" / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(txt, encoding="utf-8", newline=chr(10))
    digest = hashlib.sha256()
    for name in ("tasks.jsonl", "judged.jsonl", "kb.jsonl"):
        digest.update((out / name).read_bytes())
    for sub in ("ws", "repo", "replay"):  # workspaces, the codebase copy and the replay recordings are part of the suite
        for p in sorted((out / sub).rglob("*")) if (out / sub).exists() else []:
            if p.is_file():
                digest.update(p.relative_to(out).as_posix().encode() + b"|" + p.read_bytes())
    summary = {"seed": core.SEED, "areas": manifest, "items": len(rows), "judged_items": len(judged),
               "kb_facts": len(kb), "codebase": fam_codebase.REPO_INFO, "sha256": digest.hexdigest()}
    (out / "manifest.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "suite" / "r1"))
    ap.add_argument("--areas", default="")
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args()
    only = set(a.areas.split(",")) if a.areas else None
    tasks = build(only)
    errs = [] if a.no_validate else validate(tasks)
    for e in errs[:40]:
        print("INVALID", e)
    if errs:
        print(f"{len(errs)} validation problems", file=sys.stderr)
        sys.exit(1)
    s = write(tasks, a.out)
    print(f"{len(s['areas'])} areas, {s['items']} items (+{s['judged_items']} judged), {s['kb_facts']} facts, sha {s['sha256'][:12]}")


if __name__ == "__main__":
    main()
