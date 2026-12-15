"""Family 4 (U01-U07): questions about a frozen Python codebase; gold from static analysis (ast), validated by an
independent text scan.

The target repository is chosen at build time: set R1_CODEBASE to a directory holding a pinned checkout (record its
commit in R1_CODEBASE_COMMIT) and the areas use it; with no checkout the generators fall back to a deterministic
SYNTHETIC package so the generators, validators and tests run offline. The real pin is an R1/4 prerequisite (open
question Q2 fixed the criteria, mid-size and permissively licensed, not an Imperium codebase, but not the project)."""
import ast
import os
import pathlib
import random
import re
from collections import defaultdict

from .core import SEED, area

REPO = {}          # relative path -> text, filled by load_repo()
REPO_INFO = {}


def load_repo():
    if REPO:
        return
    root = os.environ.get("R1_CODEBASE")
    if root:
        base = pathlib.Path(root)
        for p in sorted(base.rglob("*.py")):
            rel = p.relative_to(base).as_posix()
            if "/." in "/" + rel or "test" in rel.split("/")[0:1]:
                continue
            REPO[rel] = p.read_text(encoding="utf-8", errors="replace")
        REPO_INFO.update(source="checkout", commit=os.environ.get("R1_CODEBASE_COMMIT", "unrecorded"), files=len(REPO))
        return
    REPO.update(synthetic_repo())
    REPO_INFO.update(source="synthetic", commit="generated", files=len(REPO))


# ---- synthetic package ----
EXC = ["ConfigError", "ParseError", "LimitError", "StateError", "AuthError", "RangeError"]


def synthetic_repo():
    rng = random.Random(f"{SEED}:codebase")
    used = set()

    def word(n=3):
        syl = ["ka", "lo", "mi", "ra", "ten", "vo", "sul", "dre", "pan", "gor", "fel", "nia", "bru", "zan", "hol", "tir"]
        for _ in range(500):
            w = "".join(rng.choice(syl) for _ in range(n))
            if w not in used:
                used.add(w)
                return w
    pkg = "pkg" + word(2)
    mods = [f"{word(2)}" for _ in range(14)]
    files = {f"{pkg}/__init__.py": '"""Synthetic package."""\n',
             f"{pkg}/errors.py": "\n\n".join(f"class {e}(Exception):\n    pass" for e in EXC) + "\n"}
    funcs = {}  # module -> [function names]
    for m in mods:
        funcs[m] = [f"{word(2)}_{rng.choice(['load', 'scan', 'merge', 'emit', 'check', 'plan'])}" for _ in range(rng.randint(4, 8))]
    for k, m in enumerate(mods):
        lines = [f'"""Module {m}."""', f"from {pkg}.errors import {', '.join(EXC[:4])}"]
        deps = rng.sample([x for x in mods if x != m], rng.randint(1, 3))
        imported = []
        for d in deps:
            names = rng.sample(funcs[d], rng.randint(1, 2))
            imported += names
            lines.append(f"from {pkg}.{d} import {', '.join(names)}")
        lines.append("")
        for f in funcs[m]:
            p, dv = rng.choice(["limit", "depth", "retries", "width", "scale", "window", "budget"]), rng.choice([0, 1, 2, 3, 5, 8, 10, 16, 32, 64, 100])
            body = [f"def {f}(x, {p}={dv}, mode={rng.choice(['\"fast\"', '\"safe\"', '\"auto\"'])}):"]
            for _ in range(rng.randint(1, 3)):
                kind = rng.random()
                if kind < 0.35:
                    body.append(f"    if x < {rng.randint(0, 5)}:\n        raise {rng.choice(EXC[:4])}(\"bad input\")")
                elif kind < 0.7 and imported:
                    body.append(f"    x = {rng.choice(imported)}(x)")
                else:
                    body.append(f"    x = x + {rng.randint(1, 9)}")
            body.append(f"    return x * {p}")
            lines.append("\n".join(body) + "\n")
        files[f"{pkg}/{m}.py"] = "\n".join(lines)
    return files


# ---- static analysis ----
def mod_name(path):
    return path[:-3].replace("/", ".").removesuffix(".__init__")


def analyse(files):
    A = {"defs": defaultdict(list), "calls": defaultdict(set), "raises": defaultdict(set), "params": [], "imports": {},
         "funcs_per_file": defaultdict(int)}
    modules = {mod_name(p): p for p in files}
    for path, src in files.items():
        tree = ast.parse(src)
        imps = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                A["defs"][node.name].append((path, node.lineno, "class" if isinstance(node, ast.ClassDef) else "function"))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                A["funcs_per_file"][path] += 1
                rs = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Raise) and sub.exc is not None:
                        e = sub.exc.func if isinstance(sub.exc, ast.Call) else sub.exc
                        if isinstance(e, ast.Name):
                            rs.add(e.id)
                        elif isinstance(e, ast.Attribute):
                            rs.add(e.attr)
                    if isinstance(sub, ast.Call):
                        f = sub.func
                        nm = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                        if nm:
                            A["calls"][nm].add(path)
                A["raises"][(path, node.name)] = rs
                args = node.args
                pos = args.posonlyargs + args.args
                for a, d in zip(pos[len(pos) - len(args.defaults):], args.defaults):
                    try:
                        A["params"].append((path, node.name, a.arg, ast.literal_eval(d)))
                    except Exception:
                        pass
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in modules:
                        imps.add(modules[a.name])
            if isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = mod_name(path).split(".")
                    if not path.endswith("__init__.py"):
                        parts = parts[:-1]
                    parts = parts[:len(parts) - (node.level - 1)]
                    base = ".".join(parts + ([node.module] if node.module else []))
                if base in modules:
                    imps.add(modules[base])
                for a in node.names:
                    if f"{base}.{a.name}" in modules:
                        imps.add(modules[f"{base}.{a.name}"])
        A["imports"][path] = imps - {path}
    return A


def _prep():
    load_repo()
    return analyse(REPO)


_cache = {}


def A():
    if "a" not in _cache or _cache.get("n") != len(REPO):
        _cache["a"] = _prep()
        _cache["n"] = len(REPO)
    return _cache["a"]


def sample(rng, items, n):
    items = sorted(items, key=repr)
    rng.shuffle(items)
    return items[:n]


def repo_task(ctx, i, q, ans, atype="string", **kw):
    load_repo()
    return ctx.task(i, q, ans, atype, workspace="r1/repo", **kw)


FOOT = "Search the codebase in the workspace (read files; do not guess). "


# regex path (independent of the AST analysis)
def rx_defs(name):
    out = []
    for path, src in REPO.items():
        if re.search(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b", src, re.M):
            out.append(path)
    return out


def rx_calls(name):
    out = set()
    for path, src in REPO.items():
        for line in src.splitlines():
            if re.search(rf"(?<![\w.])(?:\w+\.)?{re.escape(name)}\(", line) and not re.match(rf"\s*(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b", line):
                out.add(path)
    return out


def v_u(t):
    load_repo()
    m = t["meta"]
    k = m["kind"]
    if k == "def":
        d = rx_defs(m["name"])
        return [] if d == [t["answer"]] else [f"{t['id']}: text scan finds {d}"]
    if k == "calls":
        c = rx_calls(m["name"])
        return [] if c == set(t["check"]["answer"]) else [f"{t['id']}: text scan finds {sorted(c)}"]
    if k == "raise":
        found = set()
        for path, src in [(m["path"], REPO[m["path"]])]:
            for fm in re.finditer(r"^(\s*)(?:async\s+)?def\s+(\w+)\(.*?(?=^\1(?:async\s+)?def\s|^\1?class\s|\Z)", src, re.M | re.S):
                if re.search(rf"\braise\s+{re.escape(m['exc'])}\b", fm.group(0)):
                    found.add(fm.group(2))
        return [] if found == set(t["check"]["answer"]) else [f"{t['id']}: text scan finds {sorted(found)}"]
    if k == "default":
        src = REPO[m["path"]]
        mm = re.search(rf"def\s+{re.escape(m['func'])}\((.*?)\):", src, re.S)
        dm = re.search(rf"\b{re.escape(m['param'])}\s*=\s*([^,)]+)", mm[1]) if mm else None
        got = dm[1].strip().strip("\"'") if dm else None
        return [] if got == str(t["answer"]) else [f"{t['id']}: text scan default {got!r}"]
    if k == "raises":
        src = REPO[m["path"]]
        fm = re.search(rf"^(\s*)(?:async\s+)?def\s+{re.escape(m['func'])}\(.*?(?=^\1(?:async\s+)?def\s|^\1?class\s|\Z)", src, re.M | re.S)
        got = set(re.findall(r"\braise\s+(\w+)", fm.group(0))) if fm else None
        return [] if got == set(t["check"]["answer"]) else [f"{t['id']}: text scan raises {got}"]
    if k == "import":
        a, b = m["a"], m["b"]
        modb = mod_name(b)
        txt = REPO[a]
        leaf = modb.rsplit(".", 1)[-1]
        parent = modb.rsplit(".", 1)[0] if "." in modb else ""
        pats = [rf"^\s*from\s+{re.escape(modb)}\s+import", rf"^\s*import\s+{re.escape(modb)}" + chr(92) + "b"]
        if parent:
            pats.append(rf"^\s*from\s+{re.escape(parent)}\s+import\s+.*" + chr(92) + "b" + re.escape(leaf) + chr(92) + "b")
        hit = any(re.search(x, txt, re.M) for x in pats)
        return [] if ("Yes" if hit else "No") == t["answer"] else [f"{t['id']}: text scan import {hit}"]
    if k == "count_files":
        n = sum(1 for p in REPO if p.startswith(m["dir"] + "/") or (m["dir"] == "." ))
        return [] if n == t["answer"] else [f"{t['id']}: file count {n}"]
    if k == "lines":
        n = REPO[m["path"]].count("\n") + (0 if REPO[m["path"]].endswith("\n") else 1)
        return [] if n == t["answer"] else [f"{t['id']}: lines {n}"]
    if k == "funcs":
        n = len(re.findall(r"^\s*(?:async\s+)?def\s", REPO[m["path"]], re.M))
        return [] if n == t["answer"] else [f"{t['id']}: defs {n}"]
    return [f"{t['id']}: unknown kind"]


@area("U01", 4, "Where is X defined", "EX", 25, "Symbols defined exactly once in the pinned codebase (gold: the defining path from an ast walk; a regex scan must agree). Strict answer scorer; the basename is an accepted alias.",
      validate=v_u, measures="Locating a symbol")
def u01(ctx, rng, i):
    a = A()
    cands = [(n, d[0][0]) for n, d in a["defs"].items() if len(d) == 1 and not n.startswith("_") and len(n) > 5]
    n, path = sample(random.Random(f"{SEED}:u01"), cands, 25)[i % 25]
    return repo_task(ctx, i, FOOT + f"In which file is `{n}` defined? Answer with the path relative to the workspace root.", path, "string",
                     aliases=[path.rsplit("/", 1)[-1]], meta={"kind": "def", "name": n})


@area("U02", 4, "Where is X handled", "SET", 20, "Which functions in a named file raise a given exception type directly (gold from the ast; a regex scan over that file's function text must agree); 1 to 4 functions. Exact set match of function names, no partial credit.",
      validate=v_u, measures="Finding behaviour, not definition")
def u02(ctx, rng, i):
    a = A()
    by = defaultdict(set)
    for (path, fn), rs in a["raises"].items():
        for e in rs:
            by[(path, e)].add(fn)
    cands = [(p, e, sorted(fs)) for (p, e), fs in by.items() if 1 <= len(fs) <= 4 and all(len(a["defs"][f]) == 1 for f in fs)]
    p, e, fs = sample(random.Random(f"{SEED}:u02"), cands, 20)[i % 20]
    return repo_task(ctx, i, FOOT + f"Which functions in `{p}` raise `{e}` directly (an explicit `raise {e}` in their own body)? Reply as `Final answer: <function names separated by commas>`.",
                     ", ".join(fs), "string", check={"kind": "set", "answer": fs}, meta={"kind": "raise", "exc": e, "path": p})


@area("U03", 4, "What calls Y", "SET", 25, "Which files contain a call to a function that has a unique definition (gold: files with a matching ast Call node; a line-level text scan must agree). Exact set match of paths.",
      validate=v_u, measures="Caller enumeration")
def u03(ctx, rng, i):
    a = A()
    cands = []
    for n, d in a["defs"].items():
        if len(d) == 1 and d[0][2] == "function" and not n.startswith("_") and len(n) > 5:
            files = sorted(a["calls"].get(n, set()))
            if 1 <= len(files) <= 5 and set(files) == rx_calls(n):
                cands.append((n, files))
    n, files = sample(random.Random(f"{SEED}:u03"), cands, 25)[i % 25]
    return repo_task(ctx, i, FOOT + f"Which files contain a call to `{n}`? Reply as `Final answer: <paths separated by commas>`.", ", ".join(files), "string",
                     check={"kind": "set", "answer": files}, meta={"kind": "calls", "name": n})


@area("U04", 4, "Which config key sets Z", "EX", 20, "Parameter defaults as the static configuration surface: the default value of a named parameter of a function with a unique definition (ast literal; a regex scan of the signature must agree). Numbers and short strings; strict answer scorer. (A project-specific config schema is repo dependent; this is the repo-agnostic form.)",
      validate=v_u, measures="Config to behaviour mapping")
def u04(ctx, rng, i):
    a = A()
    cands = [(p, f, prm, v) for p, f, prm, v in a["params"] if len(a["defs"][f]) == 1 and isinstance(v, (int, str)) and not isinstance(v, bool)
             and len(str(v)) < 20 and str(v) != "" and not f.startswith("_")]
    p, f, prm, v = sample(random.Random(f"{SEED}:u04"), cands, 20)[i % 20]
    kind = "number" if isinstance(v, int) else "string"
    return repo_task(ctx, i, FOOT + f"What is the default value of the parameter `{prm}` of the function `{f}`?", v, kind,
                     meta={"kind": "default", "path": p, "func": f, "param": prm})


@area("U05", 4, "What does function return or raise", "SET", 20, "The exception types a function raises directly (ast Raise nodes in its own body, 1 to 3 types; a regex scan must agree). Exact set match.",
      validate=v_u, measures="Reading a function")
def u05(ctx, rng, i):
    a = A()
    cands = [(p, f, sorted(rs)) for (p, f), rs in a["raises"].items() if 1 <= len(rs) <= 3 and len(a["defs"][f]) == 1 and not f.startswith("_")]
    p, f, rs = sample(random.Random(f"{SEED}:u05"), cands, 20)[i % 20]
    return repo_task(ctx, i, FOOT + f"Which exception types does `{f}` raise directly in its own body? Reply as `Final answer: <names separated by commas>`.", ", ".join(rs), "string",
                     check={"kind": "set", "answer": rs}, meta={"kind": "raises", "path": p, "func": f})


@area("U06", 4, "Dependency direction", "EX", 20, "Does module A import module B (ast import graph restricted to repo modules; a regex scan of import lines must agree)? Yes or No, 10 each; the No cases pick pairs where B imports A or neither.",
      validate=v_u, measures="Which module imports which")
def u06(ctx, rng, i):
    a = A()
    r = random.Random(f"{SEED}:u06")
    paths = sorted(REPO)
    yes = sorted((x, y) for x, ys in a["imports"].items() for y in ys if not y.endswith("__init__.py"))
    r.shuffle(yes)
    if i % 2 == 0:
        x, y = yes[(i // 2) % len(yes)]
        ans = "Yes"
    else:
        for k in range(1000):
            x, y = r.choice(paths), r.choice(paths)
            if x != y and y not in a["imports"][x] and not y.endswith("__init__.py"):
                break
        ans = "No"
    return repo_task(ctx, i, FOOT + f"Does the module `{x}` import the module `{y}` (directly)? Answer Yes or No.", ans, "string",
                     meta={"kind": "import", "a": x, "b": y})


@area("U07", 4, "File count and size queries", "NUM", 20, "Counts over the tree computed by an ast or file walk: python files in a directory, lines in a file, function definitions in a file. Exact number; a regex or `count` re-derivation must agree.",
      validate=v_u, measures="Computation over the tree")
def u07(ctx, rng, i):
    a = A()
    r = random.Random(f"{SEED}:u07:{i}")
    kind = ["count_files", "lines", "funcs"][i % 3]
    path = r.choice(sorted(REPO))
    if kind == "count_files":
        dirs = sorted({p.rsplit("/", 1)[0] for p in REPO if "/" in p})
        d = dirs[i % len(dirs)]
        n = sum(1 for p in REPO if p.startswith(d + "/"))
        return repo_task(ctx, i, FOOT + f"How many Python (`.py`) files are under the directory `{d}` (including subdirectories)?", n, "number", meta={"kind": kind, "dir": d})
    if kind == "lines":
        n = len(REPO[path].splitlines())
        return repo_task(ctx, i, FOOT + f"How many lines does the file `{path}` have?", n, "number", meta={"kind": kind, "path": path})
    n = a["funcs_per_file"][path]
    return repo_task(ctx, i, FOOT + f"How many functions (`def`, including methods) are defined in the file `{path}`?", n, "number", meta={"kind": kind, "path": path})
