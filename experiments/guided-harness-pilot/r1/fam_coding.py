"""Family 3 (C01-C10) and E05: generated Python projects with hidden tests. The hidden tests, reference solutions and
mutants live in the task's check spec, never in the workspace. TypeScript projects are not generated (no node
toolchain is assumed on the eval host). Items run model code only inside the HS/4 sandbox (see checks.py)."""
import ast
import copy
import re

from . import checks
from .codegen import (call_limited, CATALOGUE, call_ref, case_script, fence, killers, make_function, mutants, run_tests_against)
from .core import area

TEST_NOTE = ("Hidden test script run in a scratch copy of the workspace after the run (sandbox only; fails closed outside it); "
             "pass only if every case passes. Text arms reply with the full file in a fenced block starting `# file: <path>`; "
             "that file replaces the unchanged workspace file before the tests run. ")

EDIT_RULE = ("Edit the workspace file(s) directly. If you cannot edit files, reply with each complete changed file in a fenced "
             "python block whose first line is `# file: <path>`.")


def sha(txt):
    return checks.sha_text(txt)


def fmt_call(name, args):
    return f"{name}({', '.join(repr(a) for a in args)})"


def test_spec(tests, files, **kw):
    return {"kind": "test", "tests": tests, "files": {p: sha(t) for p, t in files.items()}, "timeout_s": kw.get("timeout_s", 20)}


def v_code(t):
    """Reference passes the hidden tests, the starting files fail them."""
    m = t["meta"]
    errs = []
    code, out = run_tests_against(m["ref"], t["check"]["tests"], files=m.get("support") or {}, target=m["target"], timeout=60)
    if code != 0:
        errs.append(f"{t['id']}: reference fails its tests: {out[-120:]}")
    start = m["start"]
    code, out = run_tests_against(start, t["check"]["tests"], files=m.get("support") or {}, target=m["target"], timeout=60)
    if code == 0:
        errs.append(f"{t['id']}: the starting file already passes")
    if t["_ws"].get(m["target"]) != start:
        errs.append(f"{t['id']}: workspace file differs from the recorded start")
    return errs


def solution_task(ctx, i, d, start, intro, scoring_extra=None, **meta):
    ex = "\n".join(f"{fmt_call(d['name'], a)} -> {w!r}" for a, w in d["cases"][:2])
    q = (f"{intro}\nFunction: `{d['sig']}` in `solution.py`.\nSpec: {d['spec']}\nExamples:\n{ex}\n"
         f"Current solution.py:\n```python\n{start}```\n{EDIT_RULE}")
    files = {"solution.py": start}
    tests = case_script(d["name"], d["cases"])
    return ctx.task(i, q, "see check", "string", ws=files, check=test_spec(tests, files),
                    meta={"ref": d["ref"], "start": start, "target": "solution.py", **meta})


@area("C01", 3, "Implement a pure function", "TEST", 30, TEST_NOTE + "Spec from a 16-function catalogue (string, list, date, math) with randomised constants; 8-18 hidden cases computed from the reference solution.",
      validate=v_code, measures="Spec to code")
def c01(ctx, rng, i):
    d = make_function(ctx, rng, which=i)
    return solution_task(ctx, i, d, d["stub"], "Implement the function described below.")


def bug_pick(ctx, rng, d):
    ks = killers(d["name"], d["ref"], d["cases"])
    return rng.choice(ks)


@area("C04", 3, "Single-file bug fix", "TEST", 30, TEST_NOTE + "Reference code with one seeded single-edit mutation (operator, comparison, offset or slice); only mutants that change at least one hidden case are used. The question shows one failing example.",
      validate=v_code, measures="Locating and fixing a seeded bug")
def c04(ctx, rng, i):
    return bugfix_item(ctx, rng, i)


def bugfix_item(ctx, rng, i, **kw):
    d = make_function(ctx, rng, which=i)
    desc, bad = bug_pick(ctx, rng, d)
    ns = {}
    exec(compile(bad, "<bad>", "exec"), ns)
    fail = None
    for a, w in d["cases"]:
        try:
            g = call_limited(ns[d["name"]], copy.deepcopy(a))
        except BaseException as e:
            g = f"raises {type(e).__name__}"
        if g != w:
            fail = (a, w, g)
            break
    ex = f"{fmt_call(d['name'], fail[0])} returns {fail[2]!r} but should return {fail[1]!r}."
    return solution_task(ctx, i, d, bad, "The function below has a bug. Fix it so it matches the spec.", **kw) | {
        "question": (f"The function below has a bug. Fix it so it matches the spec.\nFunction: `{d['sig']}` in `solution.py`.\n"
                     f"Spec: {d['spec']}\nObserved: {ex}\nCurrent solution.py:\n```python\n{bad}```\n{EDIT_RULE}")}


@area("E05", 13, "Steps to completion on coding", "TEST", 20, TEST_NOTE + "C04-style single-file bug fixes; correctness is the hidden tests, while steps, model calls and tool calls (reported by the runner) are the efficiency measure.",
      validate=v_code, measures="Step count to a passing solution")
def e05(ctx, rng, i):
    return bugfix_item(ctx, rng, i + 7)


# ---- C02 classes ----
CLASSES = {}


def cls(fn):
    CLASSES[fn.__name__] = fn
    return fn


@cls
def c_stack(rng):
    cap = rng.randint(2, 5)
    ref = (f"class BoundedStack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n"
           f"        if len(self.items) >= {cap}:\n            raise OverflowError('full')\n        self.items.append(x)\n\n"
           f"    def pop(self):\n        if not self.items:\n            raise IndexError('empty')\n        return self.items.pop()\n\n"
           f"    def peek_max(self):\n        return max(self.items) if self.items else None\n\n    def size(self):\n        return len(self.items)\n")
    spec = (f"`BoundedStack()` holds at most {cap} integers. `push(x)` adds x or raises OverflowError when full; `pop()` returns and removes the "
            "top or raises IndexError when empty; `peek_max()` returns the largest stored value (None when empty) without removing it; `size()` returns the count.")
    ops = lambda: (rng.choice(["push", "pop", "peek_max", "size"]), (rng.randint(0, 20),)) if rng.random() < 0.5 else (rng.choice(["pop", "peek_max", "size"]), ())
    return "BoundedStack", (), ref, spec, ops


@cls
def c_account(rng):
    fee, lim = rng.randint(1, 5), rng.choice([0, 50, 100])
    ref = (f"class Account:\n    def __init__(self, balance=0):\n        self.balance = balance\n        self.history = []\n\n"
           f"    def deposit(self, x):\n        if x <= 0:\n            raise ValueError('bad amount')\n        self.balance += x\n        self.history.append(('d', x))\n        return self.balance\n\n"
           f"    def withdraw(self, x):\n        if x <= 0:\n            raise ValueError('bad amount')\n        cost = x + {fee}\n"
           f"        if self.balance - cost < -{lim}:\n            raise RuntimeError('insufficient')\n        self.balance -= cost\n        self.history.append(('w', x))\n        return self.balance\n\n"
           f"    def count(self, kind):\n        return sum(1 for k, _ in self.history if k == kind)\n")
    spec = (f"`Account(balance=0)`. `deposit(x)` adds x (x must be positive, else ValueError) and returns the new balance. `withdraw(x)` (x positive, else ValueError) "
            f"charges x plus a flat fee of {fee}; it raises RuntimeError and changes nothing if the balance would drop below -{lim}; otherwise it returns the new balance. "
            "`count(kind)` returns how many successful operations of kind 'd' (deposit) or 'w' (withdraw) happened.")
    ops = lambda: (rng.choice(["deposit", "withdraw"]), (rng.randint(-2, 120),)) if rng.random() < 0.85 else ("count", (rng.choice("dw"),))
    return "Account", (rng.randint(0, 100),), ref, spec, ops


@cls
def c_lru(rng):
    cap = rng.randint(2, 4)
    ref = (f"class LRU:\n    def __init__(self):\n        self.data = {{}}\n        self.order = []\n\n    def get(self, k):\n"
           f"        if k not in self.data:\n            return -1\n        self.order.remove(k)\n        self.order.append(k)\n        return self.data[k]\n\n"
           f"    def put(self, k, v):\n        if k in self.data:\n            self.order.remove(k)\n        elif len(self.data) >= {cap}:\n"
           f"            old = self.order.pop(0)\n            del self.data[old]\n        self.data[k] = v\n        self.order.append(k)\n\n"
           f"    def keys(self):\n        return list(self.order)\n")
    spec = (f"`LRU()` is a least-recently-used cache of capacity {cap}. `get(k)` returns the value or -1, and counts as a use. `put(k, v)` stores or overwrites, counts as a use, "
            f"and when a new key would exceed {cap} entries the least recently used key is evicted first. `keys()` lists keys from least to most recently used.")
    ops = lambda: (rng.choice(["get", "put", "keys"]), (rng.randint(1, 6), rng.randint(0, 9))[:{"get": 1, "put": 2, "keys": 0}[rng.choice(["get", "put", "keys"])]]) if False else None
    def mk():
        o = rng.choice(["get", "put", "put", "keys"])
        return (o, {"get": (rng.randint(1, 6),), "put": (rng.randint(1, 6), rng.randint(0, 9)), "keys": ()}[o])
    return "LRU", (), ref, spec, mk


@cls
def c_limiter(rng):
    n, w = rng.randint(2, 4), rng.choice([5, 10])
    ref = (f"class RateLimiter:\n    def __init__(self):\n        self.times = []\n\n    def allow(self, t):\n"
           f"        self.times = [x for x in self.times if t - x < {w}]\n        if len(self.times) >= {n}:\n            return False\n"
           f"        self.times.append(t)\n        return True\n\n    def pending(self):\n        return len(self.times)\n")
    spec = (f"`RateLimiter()` allows at most {n} accepted calls in any window of {w} time units. `allow(t)` (t never decreases) returns True and records the call "
            f"when fewer than {n} accepted calls have times strictly later than t - {w}; otherwise returns False and records nothing. `pending()` returns how many "
            "accepted calls the limiter currently remembers (after the last `allow`).")
    clock = [0]

    def mk():
        if rng.random() < 0.8:
            clock[0] += rng.randint(0, 4)
            return ("allow", (clock[0],))
        return ("pending", ())
    return "RateLimiter", (), ref, spec, mk


@cls
def c_counter(rng):
    step, cap = rng.randint(2, 5), rng.randint(10, 30)
    ref = (f"class StepCounter:\n    def __init__(self, start=0):\n        self.value = start\n        self.log = []\n\n    def inc(self):\n"
           f"        self.value = min({cap}, self.value + {step})\n        self.log.append(self.value)\n        return self.value\n\n"
           f"    def dec(self):\n        self.value = max(0, self.value - {step})\n        self.log.append(self.value)\n        return self.value\n\n"
           f"    def peak(self):\n        return max(self.log) if self.log else self.value\n")
    spec = (f"`StepCounter(start=0)`. `inc()` adds {step} but never exceeds {cap}; `dec()` subtracts {step} but never goes below 0; both return the new value and append it to a log. "
            "`peak()` returns the largest logged value, or the current value when nothing has been logged.")
    return "StepCounter", (rng.randint(0, 12),), ref, spec, lambda: (rng.choice(["inc", "dec", "peak"]), ())


def run_ops(ref, cname, ctor, ops):
    ns = {}
    exec(compile(ref, "<ref>", "exec"), ns)
    obj = ns[cname](*ctor)
    res = []
    for m, a in ops:
        try:
            res.append(repr(getattr(obj, m)(*a)))
        except Exception as e:
            res.append("raises " + type(e).__name__)
    return res


def ops_script(cname, ctor, ops, expected, module="solution"):
    return (f"import sys\nfrom {module} import {cname}\nCTOR = {ctor!r}\nOPS = {ops!r}\nWANT = {expected!r}\nobj = {cname}(*CTOR)\n"
            f"for (m, a), want in zip(OPS, WANT):\n    try:\n        got = repr(getattr(obj, m)(*a))\n    except Exception as e:\n"
            f"        got = 'raises ' + type(e).__name__\n    if got != want:\n        print('FAIL', m, a, got, want)\n        sys.exit(1)\nprint('ok')\n")


@area("C02", 3, "Implement a class", "TEST", 20, TEST_NOTE + "Five stateful class templates (bounded stack, account with fee, LRU cache, rate limiter, step counter) with random constants; a random 30-operation script (including error cases) is replayed against the reference to get expected results and exception types.",
      validate=v_code, measures="Stateful spec")
def c02(ctx, rng, i):
    key = list(CLASSES)[i % len(CLASSES)]
    cname, ctor, ref, spec, mk = CLASSES[key](rng)
    ops = [mk() for _ in range(30)]
    exp = run_ops(ref, cname, ctor, ops)
    start = f"class {cname}:\n    pass\n"
    tests = ops_script(cname, ctor, ops, exp)
    files = {"solution.py": start}
    q = (f"Implement the class `{cname}` in `solution.py`.\nSpec: {spec}\nConstructor arguments in the hidden tests: {ctor!r}.\n"
         f"Current solution.py:\n```python\n{start}```\n{EDIT_RULE}")
    return ctx.task(i, q, "see check", "string", ws=files, check=test_spec(tests, files),
                    meta={"ref": ref, "start": start, "target": "solution.py"})


# ---- C03 parsers ----
def p_kv(ctx, rng):
    sep, eq = rng.choice([(";", "="), (",", ":"), ("|", "=")])
    ref = (f"def parse_kv(s):\n    out = {{}}\n    for part in s.split({sep!r}):\n        if not part.strip():\n            continue\n"
           f"        k, _, v = part.partition({eq!r})\n        out[k.strip()] = v.strip()\n    return out\n")
    def mk():
        return sep.join(f"{ctx.word()[:4]}{eq}{rng.choice([' ', ''])}{rng.choice([ctx.word()[:5], str(rng.randint(0, 99))])}" for _ in range(rng.randint(0, 5))) + rng.choice(["", sep])
    cases = [((mk(),), None) for _ in range(12)]
    return dict(name="parse_kv", sig="parse_kv(s)", ref=ref, cases=cases,
                spec=f"Parse text like 'a{eq}1{sep}b{eq}two' into a dict of strings. Pairs are separated by {sep!r}, key and value by the first {eq!r}; whitespace around keys and values is stripped, empty pairs (including a trailing separator) are skipped, a later duplicate key wins, and the empty string gives {{}}.")


def p_calc(ctx, rng):
    order = rng.choice([("+", "*"), ("*", "+")])
    hi, lo = order
    ref = (f"def calc(s):\n    toks = s.split()\n    def level(ops, nxt):\n        def go(i):\n            v, i = nxt(i)\n"
           f"            while i < len(toks) and toks[i] in ops:\n                w, j = nxt(i + 1)\n"
           f"                v = v + w if toks[i] == '+' else v * w\n                i = j\n            return v, i\n        return go\n"
           f"    atom = lambda i: (int(toks[i]), i + 1)\n    tight = level({{{hi!r}}}, atom)\n    loose = level({{{lo!r}}}, tight)\n    return loose(0)[0]\n")
    def mk():
        n = rng.randint(1, 4)
        return " ".join([str(rng.randint(1, 9))] + [x for _ in range(n) for x in (rng.choice("+*"), str(rng.randint(1, 9)))])
    cases = [((mk(),), None) for _ in range(14)]
    return dict(name="calc", sig="calc(s)", ref=ref, cases=cases,
                spec=f"Evaluate a space-separated integer expression using only '+' and '*'. Unusual precedence: '{hi}' binds TIGHTER than '{lo}' (so '2 + 3 * 4' is {int(eval('(2 + 3) * 4') if hi == '+' else 2 + 12)}). Operators of the same kind are applied left to right.")


def p_csv(ctx, rng):
    d = rng.choice([",", ";", "\t"])
    dn = {"\t": "a tab"}.get(d, repr(d))
    ref = (f"def split_line(s):\n    out, cur, quoted, i = [], '', False, 0\n    while i < len(s):\n        ch = s[i]\n"
           f"        if quoted:\n            if ch == '\"' and s[i + 1:i + 2] == '\"':\n                cur += '\"'\n                i += 1\n"
           f"            elif ch == '\"':\n                quoted = False\n            else:\n                cur += ch\n"
           f"        elif ch == '\"':\n            quoted = True\n        elif ch == {d!r}:\n            out.append(cur)\n            cur = ''\n"
           f"        else:\n            cur += ch\n        i += 1\n    out.append(cur)\n    return out\n")
    def field():
        w = ctx.word()[:5]
        r = rng.random()
        return w if r < 0.6 else f'"{w}{d}{w[:2]}"' if r < 0.8 else f'"{w}""x"' if r < 0.9 else ""
    cases = [((d.join(field() for _ in range(rng.randint(1, 5))),), None) for _ in range(12)] + [(("",), None)]
    return dict(name="split_line", sig="split_line(s)", ref=ref, cases=cases,
                spec=f"Split one CSV line on the delimiter {dn}. A field may be wrapped in double quotes, inside which the delimiter is literal and two double quotes mean one double quote. Return the list of field strings (quotes removed); the empty string gives [''].")


def p_ini(ctx, rng):
    cm = rng.choice(["#", ";"])
    ref = (f"def parse_ini(text):\n    out, cur = {{}}, None\n    for raw in text.splitlines():\n        line = raw.strip()\n"
           f"        if not line or line.startswith({cm!r}):\n            continue\n        if line.startswith('[') and line.endswith(']'):\n"
           f"            cur = line[1:-1].strip()\n            out.setdefault(cur, {{}})\n        elif cur is not None and '=' in line:\n"
           f"            k, _, v = line.partition('=')\n            out[cur][k.strip()] = v.strip()\n    return out\n")
    def mk():
        lines = []
        for _ in range(rng.randint(1, 3)):
            lines.append(f"[{ctx.word()[:4]}]")
            for _ in range(rng.randint(0, 3)):
                lines.append(rng.choice([f"{ctx.word()[:3]} = {rng.randint(0, 9)}", f"{cm} note", "", f"{ctx.word()[:3]}={ctx.word()[:4]}"]))
        if rng.random() < 0.3:
            lines.insert(0, "stray = 1")
        return "\n".join(lines)
    cases = [((mk(),), None) for _ in range(10)]
    return dict(name="parse_ini", sig="parse_ini(text)", ref=ref, cases=cases,
                spec=f"Parse INI-style text into a dict of dicts. '[name]' starts a section; 'key = value' lines (split at the first '=', both sides stripped) go into the current section; blank lines and lines starting with {cm!r} are skipped; key lines before any section are ignored; an empty section still appears as {{}}.")


PARSERS = [p_kv, p_calc, p_csv, p_ini]


@area("C03", 3, "Implement a parser or formatter", "TEST", 20, TEST_NOTE + "Four grammar templates (key=value list, odd-precedence calculator, CSV line with quotes, INI) with random delimiters and precedence; hidden cases are random sentences of the grammar.",
      validate=v_code, measures="Grammar to code")
def c03(ctx, rng, i):
    d = PARSERS[i % len(PARSERS)](ctx, rng)
    d["cases"] = [(args, call_ref(d["ref"], d["name"], args)) for args, _ in d["cases"]]
    d["stub"] = f"def {d['sig']}:\n    raise NotImplementedError\n"
    return solution_task(ctx, i, d, d["stub"], "Implement the function described below.")


# ---- multi-file projects ----
def pad_files(ctx, rng, n):
    files = {}
    for k in range(n):
        nm = ctx.word()[:6]
        files[f"{nm}_helpers.py"] = (f'"""Unrelated helpers for {nm}."""\n\n\ndef {nm}_label(x):\n    return "{nm}:" + str(x)\n\n\n'
                                     f"def {nm}_double(x):\n    return x * 2\n")
    return files


def project_text(files, order):
    return "\n".join(f"File `{p}`:\n```python\n{files[p]}```" for p in order)


@area("C05", 3, "Multi-file bug fix", "TEST", 24, TEST_NOTE + "A generated project of 3 to 8 files; the bug is a single mutation in the callee (utils.py) while the symptom shows through the caller (service.run_batch). All files are inlined in the question so tool-less arms can answer. Hidden tests call service.run_batch.",
      validate=v_code, measures="Cross-file bug")
def c05(ctx, rng, i):
    d = make_function(ctx, rng, which=i)
    desc, bad = bug_pick(ctx, rng, d)
    n = d["name"]
    svc = (f'"""Batch runner."""\nfrom utils import {n}\nfrom config import LIMIT\n\n\ndef run_batch(inputs):\n'
           f"    results = []\n    for args in inputs[:LIMIT]:\n        results.append({n}(*args))\n    return results\n")
    files = {"utils.py": bad, "service.py": svc, "config.py": "LIMIT = 1000\n",
             "models.py": "class Record:\n    def __init__(self, key):\n        self.key = key\n"}
    files.update(pad_files(ctx, rng, rng.randint(0, 4)))
    inputs = [a for a, _ in d["cases"]]
    want = [w for _, w in d["cases"]]
    tests = (f"import copy, sys\nfrom service import run_batch\nINPUTS = {inputs!r}\nWANT = {want!r}\n"
             f"got = run_batch(copy.deepcopy(INPUTS))\nif got != WANT:\n    print('FAIL', got, WANT)\n    sys.exit(1)\nprint('ok')\n")
    ns = {}
    exec(compile(bad, "<bad>", "exec"), ns)
    sym = None
    for a, w in d["cases"]:
        try:
            g = call_limited(ns[n], copy.deepcopy(a))
        except BaseException as e:
            g = f"raises {type(e).__name__}"
        if g != w:
            sym = (a, w, g)
            break
    q = (f"A small project has a failing behaviour. `service.run_batch([{sym[0]!r}])` returns [{sym[2]!r}] but should return [{sym[1]!r}]. "
         f"The intended behaviour of the underlying function `{d['sig']}` is: {d['spec']}\n"
         f"Find and fix the bug in the project (change as little as needed).\n{project_text(files, sorted(files))}\n{EDIT_RULE}")
    spec = test_spec(tests, files)
    return ctx.task(i, q, "see check", "string", ws=files, check=spec,
                    meta={"ref": d["ref"], "start": bad, "target": "utils.py", "support": {k: v for k, v in files.items() if k != "utils.py"}})


# C06 feature in unfamiliar code
BASE_STORE = '''from typing import Dict, List, Tuple


class Inventory:
    """Items with a quantity and a unit price."""

    def __init__(self) -> None:
        self._items: Dict[str, Tuple[int, int]] = {}

    def add(self, name: str, qty: int, price: int) -> None:
        old_qty, _ = self._items.get(name, (0, price))
        self._items[name] = (old_qty + qty, price)

    def remove(self, name: str, qty: int) -> None:
        if name not in self._items or self._items[name][0] < qty:
            raise ValueError("not enough stock")
        q, p = self._items[name]
        self._items[name] = (q - qty, p)

    def total(self) -> int:
        return sum(q * p for q, p in self._items.values())

    def names(self) -> List[str]:
        return sorted(self._items)
'''

FEATURES = [
    ("top", "Add `top(n: int) -> List[str]`: the names of the n items with the highest stock value (quantity times price), highest first; ties broken alphabetically; fewer names if there are fewer items.",
     "    def top(self, n: int) -> List[str]:\n        ranked = sorted(self._items, key=lambda k: (-self._items[k][0] * self._items[k][1], k))\n        return ranked[:n]\n"),
    ("low_stock", "Add `low_stock(limit: int) -> List[str]`: the names of items whose quantity is below `limit`, in alphabetical order.",
     "    def low_stock(self, limit: int) -> List[str]:\n        return sorted(k for k, (q, _) in self._items.items() if q < limit)\n"),
    ("rename", "Add `rename(old: str, new: str) -> None`: move an item to a new name keeping quantity and price. Raise KeyError if `old` does not exist and ValueError if `new` already exists.",
     "    def rename(self, old: str, new: str) -> None:\n        if old not in self._items:\n            raise KeyError(old)\n        if new in self._items:\n            raise ValueError(new)\n        self._items[new] = self._items.pop(old)\n"),
    ("discount", "Add `discount(percent: int) -> int`: reduce every unit price by `percent` percent using integer arithmetic (price * (100 - percent) // 100), and return the new total().",
     "    def discount(self, percent: int) -> int:\n        for k, (q, p) in list(self._items.items()):\n            self._items[k] = (q, p * (100 - percent) // 100)\n        return self.total()\n"),
]


def lint_check(path, class_name):
    """Proxy for lint and type checks (no ruff or mypy assumed): the module compiles, no bare except, every function is fully annotated."""
    return (f"import ast, sys\nsrc = open({path!r}, encoding='utf-8').read()\ntree = ast.parse(src)\nbad = []\n"
            f"for n in ast.walk(tree):\n    if isinstance(n, ast.ExceptHandler) and n.type is None:\n        bad.append('bare except')\n"
            f"    if isinstance(n, ast.FunctionDef):\n        if n.returns is None:\n            bad.append(n.name + ': no return annotation')\n"
            f"        for a in n.args.args:\n            if a.arg != 'self' and a.annotation is None:\n                bad.append(n.name + ': unannotated ' + a.arg)\n"
            f"if bad:\n    print('LINT', bad[:3])\n    sys.exit(1)\n")


@area("C06", 3, "Feature in unfamiliar code", "TEST + lint/type proxy", 20, TEST_NOTE + "A small annotated Inventory module plus one of four feature specs (randomised constants in the scenario). Passes only if the behavioural scenario matches the reference class AND an AST lint proxy (compiles, no bare except, every function fully annotated) passes; ruff and mypy are not assumed on the eval host.",
      validate=v_code, measures="Extending existing code")
def c06(ctx, rng, i):
    key, desc, code = FEATURES[i % len(FEATURES)]
    ref = BASE_STORE + "\n" + code
    names = [ctx.word()[:5] for _ in range(5)]
    ops = []
    for k in range(16):
        o = key if k in (6, 9, 12, 15) else rng.choice(["add", "add", "remove", "total", key])
        a = {"add": lambda: (rng.choice(names), rng.randint(1, 9), rng.randint(1, 20)), "remove": lambda: (rng.choice(names), rng.randint(1, 5)),
             "total": lambda: (), "top": lambda: (rng.randint(1, 4),), "low_stock": lambda: (rng.randint(2, 9),),
             "rename": lambda: (rng.choice(names), rng.choice(names + [ctx.word()[:5]])), "discount": lambda: (rng.choice([10, 25, 50]),)}[o]()
        ops.append((o, a))
    exp = run_ops(ref, "Inventory", (), ops)
    tests = ops_script("Inventory", (), ops, exp, module="store") + lint_check("store.py", "Inventory")
    files = {"store.py": BASE_STORE}
    q = (f"Extend the module `store.py`.\nFeature: {desc}\nKeep the code style (type annotations on every function).\n"
         f"Current store.py:\n```python\n{BASE_STORE}```\n{EDIT_RULE}")
    return ctx.task(i, q, "see check", "string", ws=files, check=test_spec(tests, files),
                    meta={"ref": ref, "start": BASE_STORE, "target": "store.py"})


# C07 refactors
def refactor_variant(ctx, rng, i):
    kind = ["rename", "extract", "inline"][i % 3]
    f, g = ctx.word()[:6], ctx.word()[:6]
    k = rng.randint(2, 9)
    if kind == "rename":
        start = (f"def {f}(x):\n    return x * {k} + 1\n\n\ndef total(xs):\n    return sum({f}(v) for v in xs)\n\n\n"
                 f"def first(xs):\n    return {f}(xs[0]) if xs else 0\n")
        goal = f"Rename the function `{f}` to `{g}` everywhere in the module. Behaviour must not change."
        struct = (f"names = {{n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}}\n"
                  f"if {f!r} in names or {g!r} not in names or {f!r} in src.replace('def ' + {f!r}, ''):\n    print('STRUCT rename'); sys.exit(1)\n")
        ref = start.replace(f, g)
        tests_mod = (f"from solution import total, first, {g}\nassert {g}(3) == {3 * k + 1}\nassert total([1, 2]) == {(k + 1) + (2 * k + 1)}\nassert first([]) == 0\nassert first([4]) == {4 * k + 1}\n")
    elif kind == "extract":
        start = (f"def report_a(items):\n    clean = [x.strip().lower() for x in items if x.strip()]\n    return ', '.join(sorted(clean))\n\n\n"
                 f"def report_b(items):\n    clean = [x.strip().lower() for x in items if x.strip()]\n    return len(clean)\n")
        goal = f"Extract the duplicated list comprehension into a helper function named `{g}(items)` and call it from both `report_a` and `report_b`. Behaviour must not change."
        struct = (f"calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == {g!r}]\n"
                  f"defs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == {g!r}]\n"
                  f"comps = [n for n in ast.walk(tree) if isinstance(n, ast.ListComp)]\n"
                  f"if len(defs) != 1 or len(calls) < 2 or len(comps) > 1:\n    print('STRUCT extract'); sys.exit(1)\n")
        ref = (f"def {g}(items):\n    return [x.strip().lower() for x in items if x.strip()]\n\n\ndef report_a(items):\n    return ', '.join(sorted({g}(items)))\n\n\n"
               f"def report_b(items):\n    return len({g}(items))\n")
        tests_mod = "from solution import report_a, report_b\nassert report_a([' B', 'a ', '', 'C']) == 'a, b, c'\nassert report_b([' B', 'a ', '', 'C']) == 3\nassert report_b([]) == 0\n"
    else:
        start = (f"def {g}(x):\n    return x * {k}\n\n\ndef score(xs):\n    return sum({g}(v) for v in xs) + 1\n")
        goal = f"Inline the helper `{g}` into `score` and delete `{g}`. Behaviour must not change."
        struct = (f"names = {{n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}}\n"
                  f"if {g!r} in names or {g!r} in src:\n    print('STRUCT inline'); sys.exit(1)\n")
        ref = f"def score(xs):\n    return sum(v * {k} for v in xs) + 1\n"
        tests_mod = f"from solution import score\nassert score([1, 2, 3]) == {6 * k + 1}\nassert score([]) == 1\n"
    tests = f"import ast, sys\nsrc = open('solution.py', encoding='utf-8').read()\ntree = ast.parse(src)\n{struct}{tests_mod}print('ok')\n"
    return kind, start, ref, goal, tests


@area("C07", 3, "Behaviour-preserving refactor", "TEST + CHK", 20, TEST_NOTE + "Rename, extract-helper or inline-helper refactors of a tiny generated module. The hidden script combines behavioural asserts (using the new public names) with an AST structural check that the target actually changed (old name gone, helper defined once and called at least twice, or helper deleted).",
      validate=lambda t: v_refactor(t), measures="Refactor without change")
def c07(ctx, rng, i):
    kind, start, ref, goal, tests = refactor_variant(ctx, rng, i)
    files = {"solution.py": start}
    q = f"Refactor `solution.py`.\nGoal: {goal}\nCurrent solution.py:\n```python\n{start}```\n{EDIT_RULE}"
    return ctx.task(i, q, "see check", "string", ws=files, check=test_spec(tests, files),
                    meta={"ref": ref, "start": start, "target": "solution.py", "kind": kind})


def v_refactor(t):
    return v_code(t)


@area("C09", 3, "Fix failing test suite", "TEST", 20, TEST_NOTE + "A library module with 2 or 3 catalogue functions, 1 to 3 of them carrying a seeded single-edit bug, plus a visible test file whose first failure is quoted in the question. The hidden tests are a larger superset of cases.",
      validate=v_code, measures="Reading test output")
def c09(ctx, rng, i):
    nf = rng.randint(2, 3)
    nb = rng.randint(1, nf)
    ds = [make_function(ctx, rng, which=i * 3 + k) for k in range(nf)]
    bad_idx = set(rng.sample(range(nf), nb))
    parts, refs = [], []
    for k, d in enumerate(ds):
        refs.append(d["ref"])
        parts.append(bug_pick(ctx, rng, d)[1] if k in bad_idx else d["ref"])
    def merge(srcs):  # one module: later imports hoisted are harmless
        return "\n\n".join(srcs)
    lib_bad, lib_ref = merge(parts), merge(refs)
    vis = [f"from lib import {d['name']}", "FAILED = 0"]
    for d in ds:
        for a, w in d["cases"][:3]:
            vis.append(f"if {d['name']}(*{a!r}) != {w!r}:\n    print('FAIL', {d['name']!r}, {a!r}, 'expected', {w!r}, 'got', {d['name']}(*{a!r}))\n    FAILED += 1")
    vis.append("raise SystemExit(1 if FAILED else 0)")
    vis_src = "\n".join(vis) + "\n"
    code, out = run_tests_against(lib_bad, vis_src, target="lib.py", timeout=30)
    out = chr(10).join(x for x in out.splitlines() if x.startswith("FAIL"))  # test lines only: scratch paths stay out of the item
    names = [d["name"] for d in ds]
    tests = "import copy, sys\n" + f"from lib import {', '.join(names)}\n" + "".join(
        f"for args, want in {d['cases']!r}:\n    got = {d['name']}(*copy.deepcopy(args))\n    if got != want:\n        print('FAIL', {d['name']!r}, args, got, want)\n        sys.exit(1)\n" for d in ds) + "print('ok')\n"
    files = {"lib.py": lib_bad, "test_lib.py": vis_src}
    spec_lines = "\n".join(f"- `{d['sig']}`: {d['spec']}" for d in ds)
    q = (f"Running `python test_lib.py` fails (last lines of its output below). Fix `lib.py` so all tests pass; do not edit the tests.\n"
         f"Intended behaviour:\n{spec_lines}\nTest output:\n{out}\nFile `lib.py`:\n```python\n{lib_bad}```\nFile `test_lib.py`:\n```python\n{vis_src}```\n{EDIT_RULE}")
    return ctx.task(i, q, "see check", "string", ws=files, check=test_spec(tests, {"lib.py": lib_bad}),
                    meta={"ref": lib_ref, "start": lib_bad, "target": "lib.py", "support": {"test_lib.py": vis_src}})


# ---- C08 write tests ----
def v_c08(t):
    m, sp = t["meta"], t["check"]
    errs = []
    tests = m["good_tests"]
    code, out = run_tests_against(sp["original"], tests, target="solution.py", timeout=30)
    if code != 0:
        errs.append(f"{t['id']}: reference tests fail on the original: {out[-100:]}")
    killed = sum(run_tests_against(mu, tests, target="solution.py", timeout=30)[0] != 0 for mu in sp["mutants"])
    if killed / len(sp["mutants"]) < sp["kill"]:
        errs.append(f"{t['id']}: even the reference cases kill only {killed}/{len(sp['mutants'])} mutants")
    if len(sp["mutants"]) < 6:
        errs.append(f"{t['id']}: too few mutants")
    return errs


@area("C08", 3, "Write tests for given code", "CHK (mutation score)", 20, "The model writes `test_solution.py` for a given function. It must exit 0 on the original and exit non-zero on at least 80 percent of 6 to 10 seeded single-edit mutants (each mutant changes behaviour on the generator's own hidden cases, so all are killable). Sandbox only. Text arms reply with a fenced block starting `# file: test_solution.py`. The validator confirms the generator's own case list kills at least 80 percent.",
      validate=v_c08, measures="Test quality")
def c08(ctx, rng, i):
    for off in range(len(CATALOGUE)):
        d = make_function(ctx, rng, which=i + off)
        ks = killers(d["name"], d["ref"], d["cases"])
        if len(ks) >= 6:
            break
    mus = rng.sample(ks, min(len(ks), rng.randint(6, 10)))
    placeholder = "# write your tests here\n"
    files = {"solution.py": d["ref"], "test_solution.py": placeholder}
    q = (f"Write tests for the function below in `test_solution.py` (it may import from `solution`). Run as `python test_solution.py`, the file must exit with status 0 when the "
         f"function is correct and with a non-zero status when a check fails (plain `assert` statements are fine). Your tests are judged on whether they pass on this code and fail on at least 80 percent of "
         f"hidden single-edit mutations of it.\nFunction `{d['sig']}`: {d['spec']}\nsolution.py:\n```python\n{d['ref']}```\n{EDIT_RULE}")
    check = {"kind": "mutation", "tests_file": "test_solution.py", "target": "solution.py", "original": d["ref"],
             "mutants": [s for _, s in mus], "kill": 0.8, "files": {"test_solution.py": sha(placeholder)}, "timeout_s": 12}
    good = case_script(d["name"], d["cases"])
    return ctx.task(i, q, "see check", "string", ws=files, check=check, checker={"script": "checkers/r1_check.py", "timeout_s": 300}, meta={"good_tests": good})


# ---- C10 algorithms ----
def algo_lis(rng):
    ref = ("import bisect\n\n\ndef lis_length(xs):\n    tails = []\n    for x in xs:\n        k = bisect.bisect_left(tails, x)\n"
           "        if k == len(tails):\n            tails.append(x)\n        else:\n            tails[k] = x\n    return len(tails)\n")
    small = [([rng.randint(0, 20) for _ in range(rng.randint(0, 12))],) for _ in range(8)]
    big = ([rng.randint(0, 10 ** 6) for _ in range(40000)],)
    return "lis_length", "lis_length(xs)", ref, small + [big], "Return the length of the longest strictly increasing subsequence of the list `xs` (not necessarily contiguous). It must handle 40,000 elements in a few seconds."


def algo_pairs(rng):
    ref = ("def count_pairs(xs, target):\n    seen = {}\n    total = 0\n    for x in xs:\n        total += seen.get(target - x, 0)\n"
           "        seen[x] = seen.get(x, 0) + 1\n    return total\n")
    small = [([rng.randint(0, 9) for _ in range(rng.randint(0, 10))], rng.randint(3, 14)) for _ in range(8)]
    big = ([rng.randint(0, 5000) for _ in range(60000)], 5000)
    return "count_pairs", "count_pairs(xs, target)", ref, small + [big], "Count the pairs of positions i < j with xs[i] + xs[j] == target. It must handle 60,000 elements in a few seconds."


def algo_merge_intervals(rng):
    ref = ("def merge_intervals(iv):\n    out = []\n    for a, b in sorted(iv):\n        if out and a <= out[-1][1]:\n"
           "            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return out\n")
    def mk(n, hi):
        return ([[a, a + rng.randint(0, 6)] for a in (rng.randint(0, hi) for _ in range(n))],)
    return "merge_intervals", "merge_intervals(iv)", ref, [mk(rng.randint(0, 8), 30) for _ in range(8)] + [mk(80000, 400000)], "Merge overlapping or touching closed intervals [a, b] (touching means a <= previous end). Return a sorted list of [start, end] lists. It must handle 80,000 intervals in a few seconds."


def algo_coins(rng):
    ref = ("def min_coins(coins, amount):\n    best = [0] + [None] * amount\n    for a in range(1, amount + 1):\n        for c in coins:\n"
           "            if c <= a and best[a - c] is not None and (best[a] is None or best[a - c] + 1 < best[a]):\n"
           "                best[a] = best[a - c] + 1\n    return -1 if best[amount] is None else best[amount]\n")
    small = [(sorted(rng.sample(range(1, 12), rng.randint(1, 4))), rng.randint(0, 30)) for _ in range(8)]
    return "min_coins", "min_coins(coins, amount)", ref, small + [([7, 13, 29, 41], 30000)], "Return the fewest coins from the list `coins` (unlimited supply of each) that sum to `amount`, or -1 if impossible; amount 0 needs 0 coins. It must handle amount 30,000."


def algo_bfs(rng):
    ref = ("from collections import deque\n\n\ndef shortest(grid):\n    n, m = len(grid), len(grid[0])\n    if grid[0][0] == '#' or grid[n - 1][m - 1] == '#':\n        return -1\n"
           "    dist = {(0, 0): 0}\n    q = deque([(0, 0)])\n    while q:\n        r, c = q.popleft()\n        if (r, c) == (n - 1, m - 1):\n            return dist[(r, c)]\n"
           "        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n            nr, nc = r + dr, c + dc\n"
           "            if 0 <= nr < n and 0 <= nc < m and grid[nr][nc] != '#' and (nr, nc) not in dist:\n                dist[(nr, nc)] = dist[(r, c)] + 1\n                q.append((nr, nc))\n    return -1\n")
    def mk(n, m, p):
        g = [["#" if rng.random() < p else "." for _ in range(m)] for _ in range(n)]
        return (["".join(r) for r in g],)
    return "shortest", "shortest(grid)", ref, [mk(rng.randint(2, 6), rng.randint(2, 6), 0.3) for _ in range(8)] + [mk(400, 400, 0.2)], "`grid` is a list of equal-length strings of '.' (open) and '#' (wall). Return the fewest 4-direction steps from the top-left to the bottom-right cell, or -1 if unreachable (also -1 if either corner is a wall). It must handle a 400 by 400 grid."


def algo_topo(rng):
    ref = ("import heapq\n\n\ndef topo_min(n, edges):\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for a, b in edges:\n        adj[a].append(b)\n        indeg[b] += 1\n"
           "    heap = [i for i in range(n) if indeg[i] == 0]\n    heapq.heapify(heap)\n    out = []\n    while heap:\n        v = heapq.heappop(heap)\n        out.append(v)\n"
           "        for w in adj[v]:\n            indeg[w] -= 1\n            if indeg[w] == 0:\n                heapq.heappush(heap, w)\n    return out if len(out) == n else None\n")
    def mk(n, m):
        order = list(range(n))
        rng.shuffle(order)
        es = set()
        for _ in range(m):
            a, b = rng.sample(range(n), 2) if n > 1 else (0, 0)
            if a != b:
                es.add((order[min(a, b)], order[max(a, b)]))
        return (n, sorted(es))
    return "topo_min", "topo_min(n, edges)", ref, [mk(rng.randint(2, 7), rng.randint(0, 10)) for _ in range(8)] + [mk(30000, 90000)], "Nodes are 0..n-1 and `edges` lists directed pairs (a, b) meaning a comes before b. Return the topological order that is lexicographically smallest, or None if there is a cycle. It must handle 30,000 nodes and 90,000 edges."


def algo_edit(rng):
    ref = ("def edit_distance(a, b):\n    prev = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        cur = [i]\n        for j, cb in enumerate(b, 1):\n"
           "            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))\n        prev = cur\n    return prev[-1]\n")
    def w(n):
        return "".join(rng.choice("abc") for _ in range(n))
    return "edit_distance", "edit_distance(a, b)", ref, [(w(rng.randint(0, 7)), w(rng.randint(0, 7))) for _ in range(8)] + [(w(1500), w(1500))], "Return the Levenshtein edit distance (insert, delete, substitute each cost 1) between strings a and b. It must handle strings of 1,500 characters."


def algo_knap(rng):
    ref = ("def knapsack(items, cap):\n    best = [0] * (cap + 1)\n    for w, v in items:\n        for c in range(cap, w - 1, -1):\n"
           "            if best[c - w] + v > best[c]:\n                best[c] = best[c - w] + v\n    return best[cap]\n")
    def mk(n, cap):
        return ([(rng.randint(1, 20), rng.randint(1, 50)) for _ in range(n)], cap)
    return "knapsack", "knapsack(items, cap)", ref, [mk(rng.randint(0, 6), rng.randint(0, 30)) for _ in range(8)] + [mk(150, 4000)], "`items` is a list of (weight, value) pairs, each usable at most once. Return the largest total value whose total weight is at most `cap`. It must handle 150 items with capacity 4,000."


ALGOS = [algo_lis, algo_pairs, algo_merge_intervals, algo_coins, algo_bfs, algo_topo, algo_edit, algo_knap]


@area("C10", 3, "Small algorithm implementation", "TEST (with performance bound)", 20, TEST_NOTE + "Eight classic algorithms (LIS, pair counting, interval merge, coin change, grid BFS, lexicographic topological order, edit distance, knapsack); each hidden suite ends with a large input that only an efficient algorithm finishes inside the 20 s test timeout. Expected values come from the efficient reference.",
      validate=v_code, measures="Standard algorithms")
def c10(ctx, rng, i):
    name, sig, ref, inputs, spec = ALGOS[i % len(ALGOS)](rng)
    cases = [(a, call_ref(ref, name, a)) for a in inputs]
    d = {"name": name, "sig": sig, "spec": spec, "cases": cases}
    start = f"def {sig}:\n    raise NotImplementedError\n"
    q = (f"Implement the function described below.\nFunction: `{sig}` in `solution.py`.\nSpec: {spec}\nExamples:\n"
         + "\n".join(f"{fmt_call(name, a)} -> {w!r}" for a, w in cases[:2]) + f"\nCurrent solution.py:\n```python\n{start}```\n{EDIT_RULE}")
    files = {"solution.py": start}
    return ctx.task(i, q, "see check", "string", ws=files, check=test_spec(case_script(name, cases), files),
                    meta={"ref": ref, "start": start, "target": "solution.py"})
