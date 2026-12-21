"""Shared machinery for the coding areas: a catalogue of pure functions with reference solutions, mutation of
reference source, hidden test scripts and the validators' run helpers. Everything executed here is generator-authored
(reference solutions and their mutants), never model output."""
import copy
import pathlib
import re
import shutil
import sys
import tempfile

from . import checks

# ---- running generator-authored source ----


def call_ref(src, name, args):
    ns = {}
    exec(compile(src, "<ref>", "exec"), ns)
    return ns[name](*copy.deepcopy(args))


def run_tests_against(src, tests, files=None, timeout=20, target="solution.py"):
    """Run a hidden-test script against `src` written as `target`; returns (exit_code, tail)."""
    d = pathlib.Path(tempfile.mkdtemp(prefix="r1gen-"))
    try:
        for rel, txt in (files or {}).items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_text(txt, encoding="utf-8")
        (d / target).parent.mkdir(parents=True, exist_ok=True)
        (d / target).write_text(src, encoding="utf-8")
        (d / "_hidden_tests.py").write_text(tests, encoding="utf-8")
        return checks.run_py_host(d, "_hidden_tests.py", timeout)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def case_script(name, cases, module="solution", pre=""):
    """Hidden test script: every (args, expected) pair must match exactly."""
    return (f"import copy, sys\n{pre}from {module} import {name}\nCASES = {cases!r}\n"
            f"for args, want in CASES:\n    got = {name}(*copy.deepcopy(args))\n"
            f"    if type(got) is not type(want) or got != want:\n        print('FAIL', args, got, want)\n        sys.exit(1)\nprint('ok')\n")


# ---- mutation of reference source ----
MUTATIONS = [("<=", "<"), (">=", ">"), ("<", "<="), (">", ">="), ("==", "!="), ("+ 1", "- 1"), ("- 1", "+ 1"),
             (" and ", " or "), (" or ", " and "), ("[1:]", "[:]"), ("[:-1]", "[:]"), ("//", "%"), ("min(", "max("),
             ("max(", "min("), (" + ", " - "), ("reverse=True", "reverse=False"), ("+= 1", "+= 2"), ("range(1,", "range(0,"),
             ("not ", ""), ("True", "False")]


def mutants(src):
    """Every single-edit mutant of the source that still compiles: [(description, source)]."""
    out = []
    for old, new in MUTATIONS:
        for m in re.finditer(re.escape(old), src):
            s = src[:m.start()] + new + src[m.end():]
            if s != src:
                try:
                    compile(s, "<mut>", "exec")
                except SyntaxError:
                    continue
                out.append((f"{old!r}->{new!r} at {m.start()}", s))
    for m in re.finditer(r"(?<![\w.'\"])(\d+)(?![\w'\"])", src):
        s = src[:m.start()] + str(int(m.group(1)) + 1) + src[m.end():]
        try:
            compile(s, "<mut>", "exec")
        except SyntaxError:
            continue
        out.append((f"literal {m.group(1)}+1 at {m.start()}", s))
    return out


def call_limited(fn, args, limit=300000):
    """Call fn with a trace-based step budget so a looping mutant raises instead of hanging the build."""
    count = [0]

    def tr(frame, event, arg):
        count[0] += 1
        if count[0] > limit:
            raise TimeoutError("step budget")
        return tr
    sys.settrace(tr)
    try:
        return fn(*args)
    finally:
        sys.settrace(None)


def killers(name, src, cases):
    """Mutants whose behaviour differs from the reference on at least one case (so the tests can see them)."""
    good = []
    for desc, s in mutants(src):
        try:
            ns = {}
            exec(compile(s, "<mut>", "exec"), ns)
            for args, want in cases:
                try:
                    got = call_limited(ns[name], copy.deepcopy(args))
                except BaseException:
                    got = "<raised>"
                if got != want:
                    good.append((desc, s))
                    break
        except Exception:
            continue
    return good


# ---- function catalogue ----
def _words(rng, ctx, n):
    return [ctx.fword() for _ in range(n)]


def _text(rng, ctx):
    ws = _words(rng, ctx, rng.randint(5, 12))
    return " ".join(w + rng.choice(["", "", ".", ",", "!"]) if rng.random() < 0.3 else w for w in ws)


def f_count_long(ctx, rng):
    k = rng.randint(3, 8)
    ref = (f"def count_long_words(text):\n    total = 0\n    for w in text.split():\n        w = w.strip('.,!?')\n"
           f"        if len(w) > {k}:\n            total += 1\n    return total\n")
    cases = [((_text(rng, ctx),), None) for _ in range(10)]
    return dict(name="count_long_words", sig="count_long_words(text)", ref=ref, cases=cases,
                spec=f"Return how many words in `text` have more than {k} letters. Words are separated by whitespace; the characters . , ! ? are stripped from both ends of a word before its length is measured.")


def f_kth(ctx, rng):
    k = rng.randint(2, 4)
    ref = (f"def kth_distinct(nums):\n    vals = sorted(set(nums), reverse=True)\n    if len(vals) < {k}:\n        return None\n"
           f"    return vals[{k} - 1]\n")
    cases = [(([rng.randint(0, 15) for _ in range(rng.randint(1, 12))],), None) for _ in range(12)]
    return dict(name="kth_distinct", sig="kth_distinct(nums)", ref=ref, cases=cases,
                spec=f"Return the {k}-th largest distinct value in the list `nums`, or None when it has fewer than {k} distinct values.")


def f_rle(ctx, rng):
    sep = rng.choice(["", "-", ":"])
    ref = (f"def rle(s):\n    out = []\n    i = 0\n    while i < len(s):\n        j = i\n        while j < len(s) and s[j] == s[i]:\n"
           f"            j += 1\n        out.append(str(j - i) + {sep!r} + s[i])\n        i = j\n    return ' '.join(out)\n")
    cases = [(("".join(rng.choice("abc") * rng.randint(1, 4) for _ in range(rng.randint(0, 6))),), None) for _ in range(10)]
    return dict(name="rle", sig="rle(s)", ref=ref, cases=cases,
                spec=f"Run-length encode `s`: each run of equal characters becomes its length, the text {sep!r} (empty means nothing) and the character; runs are joined with a single space. The empty string gives the empty string. Example: 'aab' gives '2{sep}a 1{sep}b'.")


def f_shift(ctx, rng):
    k = rng.randint(2, 11)
    ref = (f"def shift_letters(s):\n    out = []\n    for ch in s:\n        if 'a' <= ch <= 'z':\n"
           f"            out.append(chr((ord(ch) - 97 + {k}) % 26 + 97))\n        elif 'A' <= ch <= 'Z':\n"
           f"            out.append(chr((ord(ch) - 65 + {k}) % 26 + 65))\n        else:\n            out.append(ch)\n    return ''.join(out)\n")
    cases = [((_text(rng, ctx).title(),), None) for _ in range(8)]
    return dict(name="shift_letters", sig="shift_letters(s)", ref=ref, cases=cases,
                spec=f"Caesar-shift every ASCII letter of `s` forward by {k} places (wrapping z to a), keeping case; other characters are unchanged.")


def f_days(ctx, rng):
    unit = rng.choice(["days", "weeks"])
    div = 1 if unit == "days" else 7
    ref = (f"import datetime\n\n\ndef days_between(a, b):\n    d = datetime.date.fromisoformat(b) - datetime.date.fromisoformat(a)\n"
           f"    return d.days // {div}\n")
    def dt():
        return f"{rng.randint(1999, 2031)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    cases = [((dt(), dt()), None) for _ in range(12)]
    return dict(name="days_between", sig="days_between(a, b)", ref=ref, cases=cases,
                spec=f"`a` and `b` are ISO dates (YYYY-MM-DD). Return the whole number of {unit} from a to b using floor division (negative when b is before a).")


def f_flatten(ctx, rng):
    d = rng.randint(1, 3)
    ref = (f"def flatten(xs):\n    def go(items, depth):\n        out = []\n        for x in items:\n"
           f"            if isinstance(x, list) and depth < {d}:\n                out.extend(go(x, depth + 1))\n"
           f"            else:\n                out.append(x)\n        return out\n    return go(xs, 0)\n")
    def nest(depth):
        return [nest(depth - 1) if depth and rng.random() < 0.5 else rng.randint(0, 9) for _ in range(rng.randint(1, 4))]
    cases = [((nest(4),), None) for _ in range(10)]
    return dict(name="flatten", sig="flatten(xs)", ref=ref, cases=cases,
                spec=f"Flatten the nested list `xs` by {d} level(s): lists nested inside xs up to {d} level(s) deep are spliced into the result in order; lists nested deeper than that stay as list elements.")


def f_balanced(ctx, rng):
    pairs = rng.choice([("()", "[]"), ("()", "{}"), ("[]", "<>")])
    op, cl = "".join(p[0] for p in pairs), "".join(p[1] for p in pairs)
    ref = (f"def balanced(s):\n    pairs = {dict(zip(cl, op))!r}\n    stack = []\n    for ch in s:\n        if ch in {op!r}:\n"
           f"            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n"
           f"                return False\n    return not stack\n")
    def mk():
        s, st = "", []
        for _ in range(rng.randint(0, 10)):
            if st and rng.random() < 0.5:
                s += cl[op.index(st.pop())]
            else:
                c = rng.choice(op)
                st.append(c)
                s += c
        s += "".join(cl[op.index(c)] for c in reversed(st))
        if rng.random() < 0.5 and s:
            i = rng.randrange(len(s))
            s = s[:i] + rng.choice(op + cl + "x") + s[i + 1:]
        return s
    cases = [((mk(),), None) for _ in range(14)]
    return dict(name="balanced", sig="balanced(s)", ref=ref, cases=cases,
                spec=f"Return True when the brackets {' '.join(p for p in pairs)} in `s` are properly nested and matched, False otherwise. All other characters are ignored.")


def f_roman(ctx, rng):
    ref = ("def to_roman(n):\n    table = [(1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'), (50, 'L'),\n"
           "             (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]\n    out = ''\n    for v, s in table:\n"
           "        while n >= v:\n            out += s\n            n -= v\n    return out\n")
    cases = [((rng.randint(1, 3999),), None) for _ in range(12)] + [((4,), None), ((1994,), None)]
    return dict(name="to_roman", sig="to_roman(n)", ref=ref, cases=cases,
                spec="Return the Roman numeral for the integer `n` (1 to 3999) using subtractive notation (4 is IV, 9 is IX, 40 is XL, 90 is XC, 400 is CD, 900 is CM).")


def f_rotate(ctx, rng):
    k = rng.randint(1, 5)
    ref = (f"def rotate(xs):\n    if not xs:\n        return []\n    k = {k} % len(xs)\n    return xs[-k:] + xs[:-k] if k else list(xs)\n")
    cases = [(([rng.randint(0, 20) for _ in range(rng.randint(0, 8))],), None) for _ in range(10)]
    return dict(name="rotate", sig="rotate(xs)", ref=ref, cases=cases,
                spec=f"Return a new list that is `xs` rotated right by {k} positions (the last {k} elements move to the front, wrapping if the list is shorter). The empty list gives the empty list.")


def f_factor(ctx, rng):
    ref = ("def factor_str(n):\n    parts = []\n    p = 2\n    while p * p <= n:\n        e = 0\n        while n % p == 0:\n"
           "            n //= p\n            e += 1\n        if e:\n            parts.append(str(p) if e == 1 else f'{p}^{e}')\n"
           "        p += 1\n    if n > 1:\n        parts.append(str(n))\n    return '*'.join(parts)\n")
    cases = [((rng.randint(2, 5000),), None) for _ in range(12)] + [((2,), None), ((360,), None)]
    return dict(name="factor_str", sig="factor_str(n)", ref=ref, cases=cases,
                spec="Return the prime factorisation of the integer `n` >= 2 as text: primes in increasing order joined by '*', an exponent written as p^e only when e > 1. Examples: 360 gives '2^3*3^2*5', 7 gives '7'.")


def f_duration(ctx, rng):
    units = rng.choice([("h", "m", "s", 3600, 60, 1), ("d", "h", "m", 86400, 3600, 60)])
    a, b, c, va, vb, vc = units
    ref = (f"def parse_duration(s):\n    mult = {{{a!r}: {va}, {b!r}: {vb}, {c!r}: {vc}}}\n    total, num = 0, ''\n    for ch in s:\n"
           f"        if ch.isdigit():\n            num += ch\n        elif ch in mult and num:\n            total += int(num) * mult[ch]\n            num = ''\n"
           f"        else:\n            return None\n    return None if num else total\n")
    def mk():
        parts = [f"{rng.randint(1, 30)}{u}" for u in rng.sample([a, b, c], rng.randint(1, 3))]
        s = "".join(parts)
        r = rng.random()
        return s + "5" if r < 0.1 else s + "x" if r < 0.2 else s
    cases = [((mk(),), None) for _ in range(12)]
    return dict(name="parse_duration", sig="parse_duration(s)", ref=ref, cases=cases,
                spec=f"Parse text such as '2{a}30{b}5{c}' into a total number of seconds ({a} = {va} s, {b} = {vb} s, {c} = {vc} s). Each number must be followed by a unit; any other character, or trailing digits without a unit, makes the result None. The empty string gives 0.")


def f_topwords(ctx, rng):
    n = rng.randint(2, 4)
    ref = (f"def top_words(text):\n    counts = {{}}\n    for w in text.lower().split():\n        counts[w] = counts.get(w, 0) + 1\n"
           f"    ranked = sorted(counts, key=lambda w: (-counts[w], w))\n    return ranked[:{n}]\n")
    pool = _words(rng, ctx, 6)
    cases = [((" ".join(rng.choice(pool).capitalize() if rng.random() < 0.3 else rng.choice(pool) for _ in range(rng.randint(4, 20))),), None) for _ in range(10)]
    return dict(name="top_words", sig="top_words(text)", ref=ref, cases=cases,
                spec=f"Split `text` on whitespace, lower-case the words, and return the {n} most frequent words as a list (fewer if there are fewer distinct words). Ties are broken alphabetically.")


def f_merge(ctx, rng):
    ref = ("def merge_unique(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) or j < len(b):\n"
           "        if j >= len(b) or (i < len(a) and a[i] <= b[j]):\n            v = a[i]\n            i += 1\n        else:\n"
           "            v = b[j]\n            j += 1\n        if not out or out[-1] != v:\n            out.append(v)\n    return out\n")
    cases = [((sorted(rng.randint(0, 12) for _ in range(rng.randint(0, 7))), sorted(rng.randint(0, 12) for _ in range(rng.randint(0, 7)))), None) for _ in range(12)]
    return dict(name="merge_unique", sig="merge_unique(a, b)", ref=ref, cases=cases,
                spec="`a` and `b` are sorted lists of integers. Return one sorted list holding every value of either list exactly once.")


def f_window(ctx, rng):
    k = rng.randint(2, 4)
    ref = (f"def window_max(xs):\n    if len(xs) < {k}:\n        return []\n    return [max(xs[i:i + {k}]) for i in range(len(xs) - {k} + 1)]\n")
    cases = [(([rng.randint(0, 30) for _ in range(rng.randint(0, 10))],), None) for _ in range(10)]
    return dict(name="window_max", sig="window_max(xs)", ref=ref, cases=cases,
                spec=f"Return the maximum of every window of {k} consecutive elements of `xs`, left to right; an empty list if `xs` has fewer than {k} elements.")


def f_luhn(ctx, rng):
    ref = ("def luhn_ok(s):\n    digits = [int(c) for c in s if c.isdigit()]\n    if len(digits) < 2:\n        return False\n    total = 0\n"
           "    for i, d in enumerate(reversed(digits)):\n        if i % 2 == 1:\n            d *= 2\n            if d > 9:\n                d -= 9\n"
           "        total += d\n    return total % 10 == 0\n")
    def mk():
        ds = [rng.randint(0, 9) for _ in range(rng.randint(2, 12))]
        s = "".join(map(str, ds))
        return " ".join([s[:4], s[4:]]) if rng.random() < 0.3 else s
    cases = [((mk(),), None) for _ in range(16)] + [(("4539 1488 0343 6467",), None), (("79927398713",), None)]
    return dict(name="luhn_ok", sig="luhn_ok(s)", ref=ref, cases=cases,
                spec="Return True when the digits of `s` (other characters ignored; at least 2 digits) pass the Luhn check: from the right, double every second digit, subtract 9 from doubled values above 9, and the sum must be a multiple of 10.")


def f_camel(ctx, rng):
    ref = ("def snake_to_camel(s):\n    parts = [p for p in s.split('_') if p]\n    if not parts:\n        return ''\n"
           "    return parts[0].lower() + ''.join(p.capitalize() for p in parts[1:])\n")
    def mk():
        return "_".join(rng.choice(["", "x"]) + ctx.fword()[:rng.randint(2, 5)] for _ in range(rng.randint(0, 4))) + rng.choice(["", "_"])
    cases = [((mk(),), None) for _ in range(10)] + [(("",), None), (("__",), None)]
    return dict(name="snake_to_camel", sig="snake_to_camel(s)", ref=ref, cases=cases,
                spec="Convert snake_case text to camelCase: split on underscores, ignore empty parts, lower-case the first part and capitalise the first letter of each later part (the rest of each part lower-case). Empty input gives ''.")


CATALOGUE = [f_count_long, f_kth, f_rle, f_shift, f_days, f_flatten, f_balanced, f_roman, f_rotate, f_factor, f_duration,
             f_topwords, f_merge, f_window, f_luhn, f_camel]


def make_function(ctx, rng, which=None):
    """One catalogue function with expected values filled in from the reference."""
    f = CATALOGUE[which % len(CATALOGUE)] if which is not None else rng.choice(CATALOGUE)
    d = f(ctx, rng)
    d["cases"] = [(args, call_ref(d["ref"], d["name"], args)) for args, _ in d["cases"]]
    d["stub"] = f"def {d['sig']}:\n    raise NotImplementedError\n"
    return d


def fence(path, src):
    return f"```python\n# file: {path}\n{src}```"
