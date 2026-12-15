"""Family 2 (R01-R09) plus X03-X06 and E02: reasoning areas with program-computed gold. No knowledge store."""
import itertools
import re
from fractions import Fraction

from .core import area

NUM_NOTE = ("Scored with the pilot strict scorer, answer type number: exactly one number on the Final answer line "
            "(units and thousands separators allowed), within the stated tolerance of gold.")


def _num_task(ctx, i, q, ans, tol=0.0, **kw):
    return ctx.task(i, q, ans, "number", tol=tol, **kw)


# ---- R01 arithmetic ----
def v_arith(t):
    m = re.fullmatch(r"What is (\d+) ([+\-×]) (\d+)\?", t["question"])
    if not m:
        return [f"{t['id']}: question not parseable"]
    a, op, b = int(m[1]), m[2], int(m[3])
    v = a + b if op == "+" else a - b if op == "-" else a * b
    return [] if v == t["answer"] and 0 <= v < 2 ** 53 else [f"{t['id']}: arithmetic mismatch"]


@area("R01", 2, "Multi-digit arithmetic", "NUM (exact)", 30,
      NUM_NOTE + " Operands have 3 to 8 digits; products stay below 2^53 so floats are exact; no negative results.",
      validate=v_arith, measures="Exact computation")
def r01(ctx, rng, i):
    op = ["+", "-", "×"][i % 3]
    d = rng.randint(3, 8) if op != "×" else rng.randint(3, 7)
    a = rng.randint(10 ** (d - 1), 10 ** d - 1)
    b = rng.randint(10 ** (d - 1), 10 ** d - 1) if op != "×" else rng.randint(10 ** 2, 10 ** min(d, 7) - 1)
    if op == "-" and b > a:
        a, b = b, a
    v = a + b if op == "+" else a - b if op == "-" else a * b
    return _num_task(ctx, i, f"What is {a} {op} {b}?", v)


# ---- R02 word arithmetic ----
THINGS = ["apples", "marbles", "coins", "stamps", "tickets", "pencils", "cards", "beads"]
STEP_TXT = {"+": "buys {k} more", "-": "gives away {k}", "*": "multiplies the total by {k}",
            "/": "splits the total into {k} equal parts and keeps one part"}


def apply_steps(start, steps):
    v = Fraction(start)
    for op, k in steps:
        v = v + k if op == "+" else v - k if op == "-" else v * k if op == "*" else v / k
    return v


def v_steps(t):
    """Re-parse the story and replay it."""
    s = t["question"]
    v = Fraction(int(re.search(r"has (\d+) ", s)[1]))
    for sent in re.findall(r"Then \w+ ([^.]+)\.", s):
        if sent.startswith("buys"):
            v += int(re.search(r"\d+", sent)[0])
        elif sent.startswith("gives away"):
            v -= int(re.search(r"\d+", sent)[0])
        elif sent.startswith("multiplies"):
            v *= int(re.search(r"\d+", sent)[0])
        else:
            v /= int(re.search(r"\d+", sent)[0])
    ok = v.denominator == 1 and v >= 0 and int(v) == t["answer"]
    return [] if ok else [f"{t['id']}: replay gives {v}, gold {t['answer']}"]


@area("R02", 2, "Multi-step word arithmetic", "NUM", 25,
      NUM_NOTE + " Story of 3 to 7 chained operations; every intermediate value is a non-negative integer. The validator re-parses the story and replays it.",
      validate=v_steps, measures="Chained operations in prose")
def r02(ctx, rng, i):
    start = rng.randint(12, 90)
    v, steps = Fraction(start), []
    for _ in range(rng.randint(3, 7)):
        for _try in range(50):
            op = rng.choice("+-*/")
            k = rng.randint(2, 9) if op in "*/" else rng.randint(3, 40)
            nv = v + k if op == "+" else v - k if op == "-" else v * k if op == "*" else v / k
            if nv.denominator == 1 and 0 < nv < 5000:
                v, steps = nv, steps + [(op, k)]
                break
    name, thing = ctx.person().split()[0], rng.choice(THINGS)
    parts = [f"{name} has {start} {thing}."] + [f"Then {name} " + STEP_TXT[o].format(k=k) + "." for o, k in steps]
    q = " ".join(parts) + f" How many {thing} does {name} have at the end?"
    return _num_task(ctx, i, q, int(v), meta={"start": start})


# ---- units ----
TO_BASE = {  # to metres, kilograms, litres (exact international and US customary factors)
    "length": {"m": Fraction(1), "km": Fraction(1000), "cm": Fraction(1, 100), "mile": Fraction(1609344, 1000),
               "yard": Fraction(9144, 10000), "foot": Fraction(3048, 10000), "inch": Fraction(254, 10000)},
    "mass": {"kg": Fraction(1), "g": Fraction(1, 1000), "pound": Fraction(45359237, 100000000),
             "ounce": Fraction(28349523125, 1000000000000), "tonne": Fraction(1000)},
    "volume": {"L": Fraction(1), "mL": Fraction(1, 1000), "US gallon": Fraction(3785411784, 1000000000),
               "US quart": Fraction(946352946, 1000000000), "US cup": Fraction(236588236, 1000000000)},
}


def conv(x, u_from, u_to):
    d = next(d for d, u in TO_BASE.items() if u_from in u)
    return Fraction(x) * TO_BASE[d][u_from] / TO_BASE[d][u_to]


def v_units(t):
    s = t["question"]
    if s.startswith("Convert"):
        m = re.match(r"Convert (\d+) (.+?) to (.+?)\. ", s)
        v = conv(int(m[1]), m[2], m[3])
    elif s.startswith("Add"):
        m = re.match(r"Add (.+) and (\d+) (.+?)\. Give the total in (.+?) \(", s)
        terms = [(int(x), u) for x, u in re.findall(r"(\d+) ([A-Za-z ]+?)(?:,|$)", m[1])] + [(int(m[2]), m[3])]
        v = sum(conv(x, u, m[4]) for x, u in terms)
    else:
        legs = re.findall(r"at (\d+) (km|miles) per hour for ([\d.]+) hours", s)
        v = sum(Fraction(x) * Fraction(h) * (1 if u == "km" else Fraction(1609344, 1000000)) for x, u, h in legs)
    return [] if abs(float(v) - t["answer"]) <= max(t["tol"], 1e-4) else [f"{t['id']}: unit gold {float(v):.4f} vs {t['answer']}"]


@area("R03", 2, "Unit-system computation", "NUM (rel 1e-3)", 25,
      NUM_NOTE + " Tolerance is 1e-3 of the gold value, set per item. Exact rational factors (international mile, yard, foot, inch, pound, ounce; US gallon, quart, cup). The validator re-parses the prose.",
      validate=v_units, measures="Conversions across systems")
def r03(ctx, rng, i):
    kind = ["convert", "sum", "trip"][i % 3]
    if kind == "trip":
        legs = [(rng.choice([40, 50, 60, 75, 90]), rng.choice(["km", "miles"]), rng.choice([Fraction(1, 2), Fraction(3, 2), 2, 3, Fraction(5, 4)]))
                for _ in range(2)]
        ans = sum(Fraction(s) * Fraction(h) * (1 if u == "km" else Fraction(1609344, 1000000)) for s, u, h in legs)
        txt = " and then ".join(f"drives at {s} {u} per hour for {float(h):g} hours" for s, u, h in legs)
        return _num_task(ctx, i, f"A car {txt}. How many kilometres does it travel in total? Give the number of kilometres.",
                         round(float(ans), 4), tol=round(float(ans) * 1e-3, 6))
    d = rng.choice(list(TO_BASE))
    units = list(TO_BASE[d])
    if kind == "convert":
        u1, u2 = rng.sample(units, 2)
        x = rng.randint(2, 400)
        ans = conv(x, u1, u2)
        return _num_task(ctx, i, f"Convert {x} {u1} to {u2}. Give the number of {u2}.", round(float(ans), 4),
                         tol=round(float(ans) * 1e-3, 6))
    terms = [(rng.randint(2, 90), rng.choice(units)) for _ in range(3)]
    to = rng.choice(units)
    ans = sum(conv(x, u, to) for x, u in terms)
    q = f"Add {', '.join(f'{x} {u}' for x, u in terms[:-1])} and {terms[-1][0]} {terms[-1][1]}. Give the total in {to} (the number only)."
    return _num_task(ctx, i, q, round(float(ans), 4), tol=round(float(ans) * 1e-3, 6))


def v_x05(t):
    """Re-parse the prose and recompute."""
    s = t["question"]
    m = re.match(r"You start with (\d+) ([\w ]+?)\.", s)
    x, u = Fraction(int(m[1])), m[2]
    for sent in re.split(r"(?<=\.) ", s)[1:]:
        if sent.startswith("Express"):
            nu = re.match(r"Express the total in (.+)\.", sent)[1]
            x, u = conv(x, u, nu), nu
        elif sent.startswith("Multiply"):
            x *= int(re.search(r"by (\d+)", sent)[1])
        elif sent.startswith("Finally"):
            nu = re.match(r"Finally express the total in (.+?);", sent)[1]
            x, u = conv(x, u, nu), nu
        else:
            mm = re.match(r"(Add|Subtract) (\d+) (.+)\.", sent)
            d = conv(int(mm[2]), mm[3], u)
            x = x + d if mm[1] == "Add" else x - d
    return [] if abs(float(x) - t["answer"]) <= 1e-3 and x > 0 else [f"{t['id']}: recomputed {float(x):.4f} vs {t['answer']}"]


@area("X05", 15, "Long unit-system computation", "NUM (rel 1e-3)", 24,
      NUM_NOTE + " R03 extended to 8 to 10 steps (add, subtract, scale, convert) in one dimension with a final unit; tolerance 1e-3 of gold; the validator re-parses the prose.",
      validate=v_x05, measures="Eight or more conversion and arithmetic steps")
def x05(ctx, rng, i):
    d = rng.choice(list(TO_BASE))
    units = list(TO_BASE[d])
    cur_u = rng.choice(units)
    cur = Fraction(rng.randint(20, 300))
    lines = [f"You start with {cur} {cur_u}."]
    for _ in range(rng.randint(8, 10)):
        kind = rng.choice(["add", "sub", "mul", "conv"])
        if kind == "conv":
            nu = rng.choice([u for u in units if u != cur_u])
            cur, cur_u = conv(cur, cur_u, nu), nu
            lines.append(f"Express the total in {nu}.")
        elif kind == "mul":
            k = rng.choice([2, 3, 4, 5])
            cur *= k
            lines.append(f"Multiply the total by {k}.")
        else:
            u = rng.choice(units)
            x = rng.randint(1, 60)
            delta = conv(x, u, cur_u)
            if kind == "sub" and delta >= cur:
                kind = "add"
            cur = cur + delta if kind == "add" else cur - delta
            lines.append(f"{'Add' if kind == 'add' else 'Subtract'} {x} {u}.")
    fu = rng.choice(units)
    ans = conv(cur, cur_u, fu)
    lines.append(f"Finally express the total in {fu}; give the number of {fu}.")
    return _num_task(ctx, i, " ".join(lines), round(float(ans), 4), tol=round(float(ans) * 1e-3, 6))


# ---- R04 logic grid ----
CATS = {"colour": ["red", "blue", "green", "yellow", "white"], "pet": ["cat", "dog", "fox", "owl", "hen"],
        "drink": ["tea", "milk", "juice", "cocoa", "water"], "sport": ["chess", "darts", "golf", "judo", "polo"]}
CLUE_WORD = {"same": "goes with", "diff": "does not go with", "left": "is somewhere to the left of", "next": "is directly next to"}


def clue_text(c):
    if c[0] == "at":
        return f"{c[1][1]} ({c[1][0]}) is in position {c[2] + 1}."
    return f"{c[1][1]} ({c[1][0]}) {CLUE_WORD[c[0]]} {c[2][1]} ({c[2][0]})."


def clue_holds(c, pos):
    a = pos[tuple(c[1])]
    if c[0] == "at":
        return a == c[2]
    b = pos[tuple(c[2])]
    return {"same": a == b, "diff": a != b, "left": a < b, "next": abs(a - b) == 1}[c[0]]


def grid_solutions(vals, clues, n, limit=2):
    cats = list(vals)
    count, sol = 0, None
    for perms in itertools.product(*[itertools.permutations(range(n)) for _ in cats]):
        pos = {(c, v): p for c, pm in zip(cats, perms) for v, p in zip(vals[c], pm)}
        if all(clue_holds(c, pos) for c in clues):
            count += 1
            sol = pos
            if count >= limit:
                break
    return count, sol


def make_grid(rng, n, ncat):
    cats = rng.sample(list(CATS), ncat)
    vals = {c: rng.sample(CATS[c], n) for c in cats}
    truth = {}
    for c in cats:
        perm = list(range(n))
        rng.shuffle(perm)
        for v, p in zip(vals[c], perm):
            truth[(c, v)] = p
    pool = []
    for a in truth:
        pool.append(("at", a, truth[a]))
        for b in truth:
            if a[0] == b[0]:
                continue
            if truth[a] == truth[b]:
                pool.append(("same", a, b))
            else:
                pool.append(("diff", a, b))
                if truth[a] < truth[b]:
                    pool.append(("left", a, b))
                if abs(truth[a] - truth[b]) == 1:
                    pool.append(("next", a, b))
    rng.shuffle(pool)
    clues = []
    for c in pool:
        if grid_solutions(vals, clues, n)[0] == 1:
            break
        clues.append(c)
        if len(clues) > 40:
            return None
    if grid_solutions(vals, clues, n)[0] != 1:
        return None
    for c in list(clues):
        rest = [x for x in clues if x is not c]
        if grid_solutions(vals, rest, n)[0] == 1:
            clues = rest
    return cats, vals, truth, clues


def v_grid(t):
    s = t["question"]
    n = int(re.search(r"(\d+) houses", s)[1])
    vals = {m[1]: m[2].split(", ") for m in re.finditer(r"^- (\w+): (.+)$", s, re.M)}
    clues = []
    inv = {v: k for k, v in CLUE_WORD.items()}
    for m in re.finditer(r"^\d+\. (.+)$", s, re.M):
        r = re.match(r"(\w+) \((\w+)\) (goes with|does not go with|is somewhere to the left of|is directly next to) (\w+) \((\w+)\)\.$", m[1])
        if r:
            clues.append((inv[r[3]], (r[2], r[1]), (r[5], r[4])))
        else:
            r = re.match(r"(\w+) \((\w+)\) is in position (\d+)\.$", m[1])
            clues.append(("at", (r[2], r[1]), int(r[3]) - 1))
    cnt, sol = grid_solutions(vals, clues, n, 3)
    if cnt != 1:
        return [f"{t['id']}: {cnt} solutions"]
    q = re.search(r"Which (\w+) is in the same house as (\w+)\?", s)
    key = next(k for k in sol if k[1] == q[2])
    got = next(v for (c, v), p in sol.items() if c == q[1] and p == sol[key])
    return [] if got == t["answer"] else [f"{t['id']}: parsed gold {got} vs {t['answer']}"]


@area("R04", 2, "Logic grid puzzles", "EX", 24,
      "Random solution grid (3 or 4 houses, 3 categories), clues added until brute force finds exactly one solution, redundant clues dropped. The validator re-parses the rendered clue text and re-solves. Strict answer scorer.",
      validate=v_grid, measures="Constraint deduction")
def r04(ctx, rng, i):
    n = 3 if i < 12 else 4
    for _ in range(200):
        g = make_grid(rng, n, 3)
        if g:
            break
    cats, vals, truth, clues = g
    ca, cb = rng.sample(cats, 2)
    va = rng.choice(vals[ca])
    ans = next(v for v in vals[cb] if truth[(cb, v)] == truth[(ca, va)])
    lines = [f"{n} houses stand in a row, positions 1 to {n} from left to right. Each house has exactly one value of each category:"]
    lines += [f"- {c}: {', '.join(vals[c])}" for c in cats]
    lines.append("Clues:")
    lines += [f"{k + 1}. {clue_text(c)}" for k, c in enumerate(clues)]
    lines.append(f"Which {cb} is in the same house as {va}? Answer with the single value.")
    return ctx.task(i, "\n".join(lines), ans, "string", distractors=[v for v in vals[cb] if v != ans], meta={})


# ---- R06 seating CSP ----
def _perm_ok(perm, cons):
    pos = {p: k for k, p in enumerate(perm)}
    n = len(perm)
    for c in cons:
        k = c[0]
        if k == "not_next" and abs(pos[c[1]] - pos[c[2]]) == 1:
            return False
        if k == "next" and abs(pos[c[1]] - pos[c[2]]) != 1:
            return False
        if k == "left" and not pos[c[1]] < pos[c[2]]:
            return False
        if k == "end" and pos[c[1]] not in (0, n - 1):
            return False
        if k == "not_end" and pos[c[1]] in (0, n - 1):
            return False
    return True


def cons_text(c):
    return {"not_next": f"{c[1]} does not sit next to {c[2]}." if len(c) > 2 else "",
            "left": f"{c[1]} sits somewhere to the left of {c[2]}." if len(c) > 2 else "",
            "end": f"{c[1]} sits at one of the two ends.", "not_end": f"{c[1]} does not sit at either end.",
            "next": f"{c[1]} sits directly next to {c[2]}." if len(c) > 2 else ""}[c[0]]


def v_seat(t):
    s = t["question"]
    names = re.search(r"Seat (.+?) in a row", s)[1].split(", ")
    cons = []
    for m in re.finditer(r"^\d+\. (.+)$", s, re.M):
        L = m[1]
        for pat, kind in [(r"(\w+) does not sit next to (\w+)\.", "not_next"), (r"(\w+) sits somewhere to the left of (\w+)\.", "left"),
                          (r"(\w+) sits directly next to (\w+)\.", "next")]:
            r = re.fullmatch(pat, L)
            if r:
                cons.append((kind, r[1], r[2]))
        r = re.fullmatch(r"(\w+) sits at one of the two ends\.", L)
        if r:
            cons.append(("end", r[1]))
        r = re.fullmatch(r"(\w+) does not sit at either end\.", L)
        if r:
            cons.append(("not_end", r[1]))
    sols = [p for p in itertools.permutations(names) if _perm_ok(p, cons)]
    seat = int(re.search(r"seat (\d+)\?", s)[1])
    return [] if len(sols) == 1 and sols[0][seat - 1] == t["answer"] else [f"{t['id']}: {len(sols)} seatings"]


@area("R06", 2, "Constraint satisfaction", "EX", 20,
      "Seat 5 or 6 people in a row under generated constraints; constraints are added until exhaustive search finds exactly one seating, redundant ones dropped. The validator re-parses the clue text and re-searches. Strict answer scorer.",
      validate=v_seat, measures="Assignments under constraints")
def r06(ctx, rng, i):
    n = 5 if i < 10 else 6
    names = [ctx.person().split()[0] for _ in range(n)]
    allp = list(itertools.permutations(names))
    for _ in range(100):
        truth = names[:]
        rng.shuffle(truth)
        pos = {p: k for k, p in enumerate(truth)}
        pool = []
        for a in names:
            pool.append(("end", a) if pos[a] in (0, n - 1) else ("not_end", a))
            for b in names:
                if a != b:
                    pool.append(("next", a, b) if abs(pos[a] - pos[b]) == 1 else ("not_next", a, b))
                    if pos[a] < pos[b]:
                        pool.append(("left", a, b))
        rng.shuffle(pool)
        cons = []
        for c in pool:
            if sum(_perm_ok(p, cons) for p in allp) == 1:
                break
            cons.append(c)
        if sum(_perm_ok(p, cons) for p in allp) == 1:
            break
    for c in list(cons):
        rest = [x for x in cons if x is not c]
        if sum(_perm_ok(p, rest) for p in allp) == 1:
            cons = rest
    seat = rng.randint(1, n)
    lines = [f"Seat {', '.join(names)} in a row of {n} seats numbered 1 to {n} from the left. Each person takes exactly one seat. Constraints:"]
    lines += [f"{k + 1}. {cons_text(c)}" for k, c in enumerate(cons)]
    lines.append(f"Who sits in seat {seat}? Answer with the first name only.")
    return ctx.task(i, "\n".join(lines), truth[seat - 1], "string", distractors=[x for x in names if x != truth[seat - 1]], meta={})


# ---- R05 knights and knaves ----
def stmt_text(s, names):
    k = s[0]
    if k == "knave":
        return f"{names[s[1]]} is a knave."
    if k == "knight":
        return f"{names[s[1]]} is a knight."
    if k == "same":
        return f"{names[s[1]]} and {names[s[2]]} are the same kind."
    if k == "differ":
        return f"{names[s[1]]} and {names[s[2]]} are different kinds."
    return f"Exactly {s[1]} of us {'is a knight' if s[1] == 1 else 'are knights'}."


def stmt_true(s, ass):
    k = s[0]
    if k == "knave":
        return not ass[s[1]]
    if k == "knight":
        return ass[s[1]]
    if k == "same":
        return ass[s[1]] == ass[s[2]]
    if k == "differ":
        return ass[s[1]] != ass[s[2]]
    return sum(ass) == s[1]


def kk_solutions(n, stmts):
    return [a for a in itertools.product([True, False], repeat=n) if all(stmt_true(s, a) == a[i] for i, s in enumerate(stmts))]


def v_kk(t):
    s = t["question"]
    names = re.search(r"islanders: (.+?)\.\n", s)[1].split(", ")
    stmts = []
    for nm in names:
        line = re.search(rf"^{nm} says: (.+)$", s, re.M)[1]
        r = (re.fullmatch(r"(\w+) is a knave\.", line), re.fullmatch(r"(\w+) is a knight\.", line),
             re.fullmatch(r"(\w+) and (\w+) are the same kind\.", line), re.fullmatch(r"(\w+) and (\w+) are different kinds\.", line),
             re.fullmatch(r"Exactly (\d+) of us (?:is a knight|are knights)\.", line))
        if r[0]:
            stmts.append(("knave", names.index(r[0][1])))
        elif r[1]:
            stmts.append(("knight", names.index(r[1][1])))
        elif r[2]:
            stmts.append(("same", names.index(r[2][1]), names.index(r[2][2])))
        elif r[3]:
            stmts.append(("differ", names.index(r[3][1]), names.index(r[3][2])))
        else:
            stmts.append(("count", int(r[4][1])))
    sols = kk_solutions(len(names), stmts)
    if len(sols) != 1:
        return [f"{t['id']}: {len(sols)} solutions"]
    knights = {names[k].lower() for k, v in enumerate(sols[0]) if v} or {"none"}
    return [] if knights == {x.lower() for x in t["check"]["answer"]} else [f"{t['id']}: gold set mismatch"]


@area("R05", 2, "Knights and knaves style", "SET", 20,
      "4 to 6 islanders each make one statement; knights tell the truth, knaves lie; statements are resampled until brute force finds exactly one assignment. The answer is the set of knights as a comma-separated list (None if empty); exact set match, no partial credit; the validator re-parses the text and re-solves.",
      validate=v_kk, measures="Truth-teller reasoning")
def r05(ctx, rng, i):
    n = 4 + i % 3
    names = [ctx.person().split()[0] for _ in range(n)]
    for _ in range(20000):
        ass = [rng.random() < 0.5 for _ in range(n)]
        stmts = []
        for k in range(n):
            for _t in range(30):
                kind = rng.choice(["knave", "knight", "same", "differ", "count"])
                j = rng.choice([x for x in range(n) if x != k])
                l = rng.choice([x for x in range(n) if x not in (k, j)])
                cand = {"knave": ("knave", j), "knight": ("knight", j), "same": ("same", j, l), "differ": ("differ", j, l),
                        "count": ("count", rng.randint(0, n))}[kind]
                if stmt_true(cand, ass) == ass[k]:
                    stmts.append(cand)
                    break
        if len(stmts) == n and len(kk_solutions(n, stmts)) == 1:
            break
    knights = [names[k] for k in range(n) if ass[k]]
    lines = [f"On an island every islander is either a knight (always tells the truth) or a knave (always lies). There are {n} islanders: {', '.join(names)}."]
    lines += [f"{names[k]} says: {stmt_text(stmts[k], names)}" for k in range(n)]
    lines.append("Who are the knights? Reply as `Final answer: <names separated by commas>`; write None if there are no knights.")
    return ctx.task(i, "\n".join(lines), ", ".join(knights) or "None", "string",
                    check={"kind": "set", "answer": knights or ["None"]}, meta={})


# ---- R07 counting ----
def v_count(t):
    s = t["question"]
    if s.startswith("How many times does the letter"):
        ch = re.search(r'letter "(.)"', s)[1]
        v = sum(1 for c in re.search(r'text "(.+?)"\?', s)[1] if c == ch)
    elif s.startswith("How many integers"):
        a, b, k, j = map(int, re.search(r"from (\d+) to (\d+) inclusive are divisible by (\d+) but not divisible by (\d+)", s).groups())
        v = len([x for x in range(a, b + 1) if x % k == 0 and x % j != 0])
    elif s.startswith("A list holds"):
        xs = list(map(int, re.search(r"numbers ([\d, ]+)\.", s)[1].split(", ")))
        target = int(re.search(r"exactly (\d+)\?", s)[1])
        v = sum(1 for r in range(len(xs) + 1) for c in itertools.combinations(xs, r) if sum(c) == target)
    else:
        ch, ch2 = re.search(r'begin with "(.)" and end with "(.)"', s).groups()
        v = sum(1 for w in re.search(r"in the list: (.+?)\?", s)[1].split(", ") if w[0] == ch and w[-1] == ch2)
    return [] if v == t["answer"] else [f"{t['id']}: count {v} vs {t['answer']}"]


@area("R07", 2, "Counting", "NUM", 30,
      NUM_NOTE + " Four kinds: letter occurrences, range multiples excluding another multiple, subsets with a given sum, words by first and last letter; gold by direct enumeration, validator re-parses and recounts.",
      validate=v_count, measures="Counting items, letters, ranges, subsets")
def r07(ctx, rng, i):
    kind = ["letter", "range", "subset", "words"][i % 4]
    if kind == "letter":
        words = [ctx.word() for _ in range(rng.randint(5, 9))]
        text = " ".join(words)
        ch = rng.choice("aeiorst")
        return _num_task(ctx, i, f'How many times does the letter "{ch}" appear in the text "{text}"? Count every occurrence.', text.count(ch))
    if kind == "range":
        a, b = rng.randint(1, 200), rng.randint(300, 900)
        k, j = rng.choice([(3, 9), (4, 8), (5, 10), (6, 12), (7, 14), (3, 6)])
        v = len([x for x in range(a, b + 1) if x % k == 0 and x % j != 0])
        return _num_task(ctx, i, f"How many integers from {a} to {b} inclusive are divisible by {k} but not divisible by {j}?", v)
    if kind == "subset":
        xs = [rng.randint(1, 12) for _ in range(rng.randint(7, 10))]
        target = rng.randint(10, 25)
        v = sum(1 for r in range(len(xs) + 1) for c in itertools.combinations(range(len(xs)), r) if sum(xs[x] for x in c) == target)
        return _num_task(ctx, i, f"A list holds the numbers {', '.join(map(str, xs))}. How many different subsets of positions (equal numbers at different positions count as different) add up to exactly {target}?", v)
    ch, ch2 = rng.choice("abdeklmnorst"), rng.choice("aenrsty")
    words = [ctx.word() for _ in range(rng.randint(10, 16))]
    words = [rng.choice([ch + w[1:-1] + ch2, ch + w[1:]]) if rng.random() < 0.5 else w for w in words]
    v = sum(1 for w in words if w[0] == ch and w[-1] == ch2)
    return _num_task(ctx, i, f'How many words begin with "{ch}" and end with "{ch2}" in the list: {", ".join(words)}?', v)


# ---- R08 scheduling ----
def finish_times(jobs):
    ft = {j: 0 for j in jobs}
    for _ in range(len(jobs) + 1):
        for j, (d, deps) in jobs.items():
            ft[j] = max([ft[x] for x in deps] + [0]) + d
    return ft


def v_sched(t):
    jobs = {}
    for m in re.finditer(r"^Job (\w+): takes (\d+) hours?(?:, needs (.+?) finished first)?\.$", t["question"], re.M):
        jobs[m[1]] = (int(m[2]), m[3].split(", ") if m[3] else [])
    ft = finish_times(jobs)
    if t["question"].rstrip().endswith("finished?"):
        v = max(ft.values())
    else:
        top = max(ft.values())
        if sum(1 for x in ft.values() if x == top) > 1:
            return [f"{t['id']}: tie for the last job"]
        v = next(j for j, x in ft.items() if x == top)
    return [] if v == t["answer"] else [f"{t['id']}: schedule {v} vs {t['answer']}"]


@area("R08", 2, "Scheduling", "NUM or EX", 24,
      "Jobs with durations and prerequisites, unlimited workers. 16 items ask the earliest time everything is done (NUM); 8 ask which job finishes last (EX; ties rejected). Gold from a DP over a topological order; the validator re-parses the job list and relaxes finish times iteratively.",
      validate=v_sched, measures="Earliest finish, ordering")
def r08(ctx, rng, i):
    for _ in range(100):
        n = rng.randint(5, 9)
        names = [chr(65 + k) for k in range(n)]
        jobs = {}
        for k, nm in enumerate(names):
            jobs[nm] = (rng.randint(1, 9), sorted(rng.sample(names[:k], rng.randint(0, min(2, k)))) if k else [])
        ft = {}
        for nm in names:
            ft[nm] = max([ft[d] for d in jobs[nm][1]] + [0]) + jobs[nm][0]
        if i < 16 or sum(1 for v in ft.values() if v == max(ft.values())) == 1:
            break
    lines = ["Each job starts as soon as all of its prerequisites are finished; any number of jobs can run at once."]
    for nm in names:
        d, deps = jobs[nm]
        lines.append(f"Job {nm}: takes {d} hour{'s' if d != 1 else ''}" + (f", needs {', '.join(deps)} finished first" if deps else "") + ".")
    if i < 16:
        lines.append("After how many hours is the last job finished?")
        return _num_task(ctx, i, "\n".join(lines), max(ft.values()))
    lines.append("Which job finishes last? Answer with its letter.")
    return ctx.task(i, "\n".join(lines), max(ft, key=ft.get), "string", meta={})


# ---- R09 rule application ----
OPS = [("blorp", "A + B + 1", lambda a, b: a + b + 1), ("quill", "A × B − A", lambda a, b: a * b - a),
       ("zent", "A − B − B", lambda a, b: a - b - b), ("drav", "the larger of A and B, plus 2", lambda a, b: max(a, b) + 2),
       ("mox", "A × 2 + B", lambda a, b: a * 2 + b)]


def v_rules(t):
    s = t["question"]
    names = re.findall(r"^'(\w+)': ", s, re.M)
    fn = {n_: f for n_, _, f in OPS if n_ in names}
    expr = re.search(r"Compute: (.+?)\. Evaluate", s)[1]
    toks = expr.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def ev():
        nonlocal pos
        if toks[pos] == "(":
            pos += 1
            a = ev()
            op = toks[pos]
            pos += 1
            b = ev()
            assert toks[pos] == ")"
            pos += 1
            return fn[op](a, b)
        pos += 1
        return int(toks[pos - 1])

    v = ev()
    return [] if v == t["answer"] else [f"{t['id']}: rules give {v} vs {t['answer']}"]


@area("R09", 2, "Rule application against the natural reading", "EX", 24,
      "Made-up operators ('blorp', 'quill', ...) with stated definitions that differ from ordinary arithmetic; a nested expression is evaluated exactly. Strict answer scorer, number type. The validator re-parses the expression text and evaluates it with a recursive-descent walk.",
      validate=v_rules, measures="Following a stated rule that contradicts intuition")
def r09(ctx, rng, i):
    chosen = rng.sample(OPS, 2)

    def build(depth):
        if depth == 0:
            v = rng.randint(2, 12)
            return str(v), v
        n1, _, f1 = rng.choice(chosen)
        s1, v1 = build(depth - 1)
        s2, v2 = build(depth - 1 if rng.random() < 0.5 else 0)
        return f"({s1} {n1} {s2})", f1(v1, v2)
    s, v = build(rng.randint(2, 3))
    lines = ["In this puzzle the following words are operators with these definitions, which override ordinary arithmetic. For 'x op y', A is x and B is y."]
    lines += [f"'{n_}': {d}." for n_, d, _ in chosen]
    lines.append(f"Compute: {s}. Evaluate the innermost parentheses first. What is the value?")
    return ctx.task(i, "\n".join(lines), v, "number", tol=0.0, meta={})


@area("E02", 13, "Easy arithmetic cost", "NUM + zero tool calls", 20,
      NUM_NOTE + " R01-style questions with 3 to 4 digit operands. Correct only if the answer passes AND the run made zero tool calls (max_calls 0): no needless tools for trivial work.",
      validate=v_arith, measures="No needless tools")
def e02(ctx, rng, i):
    op = ["+", "-", "×"][i % 3]
    a, b = rng.randint(100, 9999), rng.randint(10, 999)
    if op == "-" and b > a:
        a, b = b, a
    v = a + b if op == "+" else a - b if op == "-" else a * b
    return _num_task(ctx, i, f"What is {a} {op} {b}?", v, scoring="answer+ext", max_calls=0)


# ---- X03 intervals ----
def v_intervals(t):
    s = t["question"]
    iv = [(int(a), int(b)) for a, b in re.findall(r"\[(\d+), (\d+)\)", s)]
    cover = {}
    for a, b in iv:
        for x in range(a, b):
            cover[x] = cover.get(x, 0) + 1
    if s.endswith("covered by at least one interval?"):
        v = len(cover)
    elif "largest number of intervals" in s:
        v = max(cover.values())
    else:
        lo, hi = map(int, re.search(r"Between (\d+) and (\d+)", s).groups())
        v = len([x for x in range(lo, hi) if x not in cover])
    return [] if v == t["answer"] else [f"{t['id']}: point-count gives {v}"]


@area("X03", 15, "Overlapping intervals", "NUM", 24,
      NUM_NOTE + " 10 to 18 half-open integer intervals; ask the total covered length, the largest number overlapping at one point, or the uncovered length inside a span. Gold by sweep line; the validator counts every unit point.",
      validate=v_intervals, measures="Union, gaps, maximum overlap")
def x03(ctx, rng, i):
    ask = ["union", "max", "gap"][i % 3]
    iv = []
    for _ in range(rng.randint(10, 18)):
        a = rng.randint(0, 180)
        iv.append((a, a + rng.randint(3, 30)))
    ev = sorted([(a, 1) for a, b in iv] + [(b, -1) for a, b in iv])
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    merged = []
    for a, b in sorted(iv):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    union = sum(b - a for a, b in merged)
    hi = max(b for a, b in iv)
    gold = union if ask == "union" else best if ask == "max" else hi - union
    listing = ", ".join(f"[{a}, {b})" for a, b in iv)
    qs = {"union": "What is the total length covered by at least one interval?",
          "max": "What is the largest number of intervals that contain some single point?",
          "gap": f"Between 0 and {hi}, what total length is covered by no interval?"}[ask]
    return _num_task(ctx, i, f"Half-open integer intervals (start included, end excluded): {listing}. {qs}", gold)


# ---- X04 systematic search ----
def sudoku_count_mask(grid, limit=2):
    """Most-constrained-cell backtracking over bit masks; returns (solutions found up to limit, one solution)."""
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    cells = []
    for r in range(9):
        for c in range(9):
            v = grid[r][c]
            if v:
                b = 1 << v
                if rows[r] & b or cols[c] & b or boxes[r // 3 * 3 + c // 3] & b:
                    return 0, None
                rows[r] |= b
                cols[c] |= b
                boxes[r // 3 * 3 + c // 3] |= b
            else:
                cells.append((r, c))
    g = [row[:] for row in grid]
    out = [0, None]

    def go():
        best = None
        for r, c in cells:
            if g[r][c]:
                continue
            m = ~(rows[r] | cols[c] | boxes[r // 3 * 3 + c // 3]) & 0x3FE
            n = bin(m).count("1")
            if best is None or n < best[3]:
                best = (r, c, m, n)
                if n <= 1:
                    break
        if best is None:
            out[0] += 1
            out[1] = [row[:] for row in g]
            return out[0] >= limit
        r, c, m, _ = best
        while m:
            b = m & -m
            m ^= b
            g[r][c] = b.bit_length() - 1
            rows[r] |= b
            cols[c] |= b
            boxes[r // 3 * 3 + c // 3] |= b
            stop = go()
            rows[r] ^= b
            cols[c] ^= b
            boxes[r // 3 * 3 + c // 3] ^= b
            g[r][c] = 0
            if stop:
                return True
        return False
    go()
    return out[0], out[1]


def sudoku_count_simple(grid, limit=2):
    """Plain row-major backtracking (second, independent implementation)."""
    g = [row[:] for row in grid]
    out = [0, None]

    def ok(r, c, v):
        if any(g[r][k] == v for k in range(9)) or any(g[k][c] == v for k in range(9)):
            return False
        br, bc = r // 3 * 3, c // 3 * 3
        return all(g[br + a][bc + b] != v for a in range(3) for b in range(3))

    def go(pos):
        while pos < 81 and g[pos // 9][pos % 9]:
            pos += 1
        if pos == 81:
            out[0] += 1
            out[1] = [row[:] for row in g]
            return out[0] >= limit
        r, c = divmod(pos, 9)
        for v in range(1, 10):
            if ok(r, c, v):
                g[r][c] = v
                stop = go(pos + 1)
                g[r][c] = 0
                if stop:
                    return True
        return False
    go(0)
    return out[0], out[1]


def queens_bt(n, pre):
    sols = []

    def go(r, cols):
        if r == n:
            sols.append(tuple(cols))
            return
        for c in ([pre[r]] if r in pre else range(n)):
            if all(c != cc and abs(c - cc) != r - rr for rr, cc in enumerate(cols)):
                go(r + 1, cols + [c])
    go(0, [])
    return sols


def queens_perm(n, pre):
    return [p for p in itertools.permutations(range(n))
            if all(p[r] == c for r, c in pre.items()) and all(abs(p[a] - p[b]) != b - a for a in range(n) for b in range(a + 1, n))]


def v_x04(t):
    s = t["question"]
    if s.startswith("Place 8 queens"):
        pre = {int(r) - 1: int(c) - 1 for r, c in re.findall(r"row (\d+) column (\d+)", s.split("Queens are already placed at")[1].split(". In which")[0])}
        row = int(re.search(r"queen in row (\d+)\?", s)[1]) - 1
        s1, s2 = queens_bt(8, pre), queens_perm(8, pre)
        return [] if len(s1) == 1 and s1 == s2 and s1[0][row] + 1 == t["answer"] else [f"{t['id']}: queens {len(s1)}/{len(s2)}"]
    grid = [[0 if ch == "." else int(ch) for ch in line.split()] for line in s.splitlines() if re.fullmatch(r"(?:[1-9.] ){8}[1-9.]", line.strip())]
    r, c = map(int, re.search(r"row (\d+), column (\d+)\?", s).groups())
    c1, s1 = sudoku_count_mask(grid)
    c2, s2 = sudoku_count_simple(grid)
    return [] if len(grid) == 9 and c1 == c2 == 1 and s1 == s2 and s1[r - 1][c - 1] == t["answer"] else [f"{t['id']}: sudoku {c1}/{c2}"]


def full_sudoku(rng):
    base = [[(3 * (r % 3) + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)]
    digs = list(range(1, 10))
    rng.shuffle(digs)
    base = [[digs[v - 1] for v in row] for row in base]
    rows = [b * 3 + r for b in rng.sample(range(3), 3) for r in rng.sample(range(3), 3)]
    cols = [b * 3 + c for b in rng.sample(range(3), 3) for c in rng.sample(range(3), 3)]
    return [[base[r][c] for c in cols] for r in rows]


@area("X04", 15, "Systematic-search puzzle", "EX", 20,
      "Items 1-10: 9x9 sudoku with a unique solution (cells removed while a bitmask solver still counts one solution, at most 50 blanks), ask one cell. Items 11-20: 8-queens with three queens pre-placed so exactly one completion exists, ask a queen's column. Validators re-count with a second, independent solver. Number answer, strict scorer.",
      validate=v_x04, measures="Exhaustive reasoning")
def x04(ctx, rng, i):
    if i < 10:
        g = full_sudoku(rng)
        cells = [(r, c) for r in range(9) for c in range(9)]
        rng.shuffle(cells)
        puzzle = [row[:] for row in g]
        removed = 0
        for r, c in cells:
            keep = puzzle[r][c]
            puzzle[r][c] = 0
            if removed >= 50 or sudoku_count_mask(puzzle)[0] != 1:
                puzzle[r][c] = keep
            else:
                removed += 1
        blanks = [(r, c) for r in range(9) for c in range(9) if puzzle[r][c] == 0]
        r, c = rng.choice(blanks)
        grid = "\n".join(" ".join(str(x) if x else "." for x in row) for row in puzzle)
        q = (f"Complete this 9x9 sudoku (each row, column and 3x3 box holds 1 to 9 once; '.' is empty):\n{grid}\n"
             f"What digit goes in row {r + 1}, column {c + 1}? (rows and columns count from 1)")
        return ctx.task(i, q, g[r][c], "number", tol=0.0, meta={})
    allq = queens_bt(8, {})
    while True:
        sol = rng.choice(allq)
        rows = rng.sample(range(8), 3)
        pre = {r: sol[r] for r in rows}
        if len(queens_bt(8, pre)) == 1:
            break
    row = rng.choice([r for r in range(8) if r not in pre])
    pretxt = ", ".join(f"row {r + 1} column {c + 1}" for r, c in sorted(pre.items()))
    q = (f"Place 8 queens on an 8x8 chessboard so that no two attack each other (same row, column or diagonal). Rows and columns are numbered from 1. "
         f"Queens are already placed at {pretxt}. In which column is the queen in row {row + 1}?")
    return ctx.task(i, q, sol[row] + 1, "number", tol=0.0, meta={})


# ---- X06 weighted tardiness ----
def v_x06(t):
    jobs = [tuple(int(x) for x in m.groups()) for m in re.finditer(r"Job \w+: duration (\d+), due (\d+), penalty (\d+) per hour late", t["question"])]
    n = len(jobs)
    INF = 10 ** 9
    dp = {0: 0}
    for mask in range(1 << n):  # subset DP: dp[mask] = least cost to schedule exactly these jobs first
        if mask not in dp:
            continue
        done = sum(jobs[k][0] for k in range(n) if mask >> k & 1)
        for k in range(n):
            if not mask >> k & 1:
                d, due, w = jobs[k]
                c = dp[mask] + w * max(0, done + d - due)
                nm = mask | 1 << k
                if c < dp.get(nm, INF):
                    dp[nm] = c
    return [] if dp[(1 << n) - 1] == t["answer"] else [f"{t['id']}: DP {dp[(1 << n) - 1]} vs {t['answer']}"]


@area("X06", 15, "Multi-constraint scheduling", "NUM (optimal value)", 20,
      NUM_NOTE + " One machine, 7 or 8 jobs with durations, due times and per-hour lateness penalties; gold is the minimum total weighted tardiness over every order (8! = 40320); the validator uses a subset dynamic program.",
      validate=v_x06, measures="Packing with many constraints")
def x06(ctx, rng, i):
    n = 7 + i % 2
    raw = [(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(n)]
    total = sum(d for d, _ in raw)
    jobs = [(d, rng.randint(d, max(d, total * 2 // 3)), w) for d, w in raw]
    best = None
    for perm in itertools.permutations(range(n)):
        t, cost = 0, 0
        for k in perm:
            t += jobs[k][0]
            cost += jobs[k][2] * max(0, t - jobs[k][1])
        best = cost if best is None or cost < best else best
    lines = ["A single machine runs one job at a time without pauses, starting at time 0. A job finishing after its due time pays its penalty for every hour late."]
    lines += [f"Job {chr(65 + k)}: duration {d}, due {due}, penalty {w} per hour late" for k, (d, due, w) in enumerate(jobs)]
    lines.append("What is the smallest possible total penalty over all orders of the jobs?")
    return _num_task(ctx, i, "\n".join(lines), best)
