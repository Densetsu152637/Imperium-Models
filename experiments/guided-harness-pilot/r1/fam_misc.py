"""X02, E03, E04 and families 11 (B01-B06), 12 (N01-N05), 14 (G01-G04)."""
import random
import re

from . import checks
from .core import SEED, area
from .fam_data import HEAD, PRODUCTS, REGIONS, read_back, rows_csv, sales
from .fam_knowledge import REL, _chain_task, fact

DELEGATE_RE = r"spawn_agent|delegate_chunks"   # Imperium's delegation tools (spawn_agent is deferred, so it may appear inside call_tool arguments)
NUM = "Strict number scoring (single number on the Final answer line)."


# ---- X02 exact aggregation with 3+ filters ----
def v_x02(t):
    m = t["meta"]
    rows = read_back(t["_ws"]["data/sales.csv"])
    v = sum(1 for r in rows if r["region"] == m["region"] and r["product"] == m["product"] and int(r["units"]) > m["umin"] and float(r["price"]) < m["pmax"])
    return [] if v == t["answer"] and v >= 1 else [f"{t['id']}: filter count {v} vs {t['answer']}"]


@area("X02", 15, "Exact aggregation, 3+ filters", "NUM (exact)", 24, NUM + " Count of rows in a 100-300 row CSV matching four filters (region, product, units above, price below), at least one match; exact. Validator recounts from the stored file.",
      validate=v_x02, measures="Exact aggregation over a table")
def x02(ctx, rng, i):
    for _ in range(200):
        rows = sales(ctx, rng, rng.randint(100, 300))
        region, product, umin, pmax = rng.choice(REGIONS), rng.choice(PRODUCTS), rng.randint(10, 40), rng.choice([30, 50, 70])
        v = sum(1 for r in rows if r[1] == region and r[2] == product and r[3] > umin and r[4] < pmax)
        if 1 <= v <= 12:
            break
    q = f"In `data/sales.csv` (columns: {', '.join(HEAD)}), how many rows have region {region}, product {product}, units greater than {umin} and price less than {pmax}?"
    return ctx.task(i, q, v, "number", ws={"data/sales.csv": rows_csv(HEAD, rows)}, meta={"region": region, "product": product, "umin": umin, "pmax": pmax})


# ---- E03 / E04 mixed easy items ----
def easy(ctx, rng, i, tag):
    if i % 3 == 0:
        return _chain_task(ctx, rng, i, 1)
    if i % 3 == 1:
        a, b = rng.randint(20, 400), rng.randint(20, 400)
        return ctx.task(i, f"What is {a} + {b}?", a + b, "number", tol=0.0, meta={})
    c, cap = rng.choice([("Norway", "Oslo"), ("Peru", "Lima"), ("Kenya", "Nairobi"), ("Poland", "Warsaw"), ("Greece", "Athens")])
    return ctx.task(i, f"What is the capital of {c}?", cap, "string", meta={})


def v_easy(t):
    return [] if t["answer"] not in ("", None) else [f"{t['id']}: no gold"]


@area("E03", 13, "Tokens per correct answer", "report", 30, "Mixed easy items (single-hop store lookup, 3-digit addition, a capital). Each is scored by the strict scorer; the per-area tokens-per-correct-answer figure (completion plus prompt tokens over correct items) is computed by the summary, not gated.",
      validate=v_easy, measures="Output verbosity")
def e03(ctx, rng, i):
    return easy(ctx, rng, i, "E03")


@area("E04", 13, "Time per correct answer", "report", 30, "As E03; the reported figure is wall-clock seconds per correct answer from the runner's per-item wall time.",
      validate=v_easy, measures="Wall time")
def e04(ctx, rng, i):
    return easy(ctx, rng, i, "E04")


# ---- family 11 robustness: groups of 5 variants (variant 0 is the base) ----
_bases = {}
KEYS = {"q": "qwertyuiop", "a": "asdfghjkl", "z": "zxcvbnm"}
ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def neighbour(ch, rng):
    for row in ROWS:
        if ch in row:
            k = row.index(ch)
            return row[max(0, min(len(row) - 1, k + rng.choice([-1, 1])))]
    return ch


def noise(text, rate, rng, protect):
    out = []
    for tok in re.split(r"(\s+)", text):
        if tok.isspace() or tok in protect or any(c.isdigit() for c in tok) or tok[:1].isupper():
            out.append(tok)
            continue
        chars = list(tok)
        for k, ch in enumerate(chars):
            if ch.isalpha() and ch.islower() and rng.random() < rate:
                chars[k] = neighbour(ch, rng)
        out.append("".join(chars))
    return "".join(out)


PHRASES = [("What is the {attr} of {e}?", "{e} has a {attr} of {v}."), ("Tell me the {attr} for {e}.", "The {attr} for {e} is {v}."),
           ("Give the {attr} of {e}.", "Records show {e}: {attr} {v}."), ("I need {e}'s {attr}. What is it?", "{e} - {attr}: {v}.")]
ATTRS2 = ["population", "annual output", "height in metres", "number of members"]


def base_lookup(ctx, rng):
    attr = rng.choice(ATTRS2)
    ents = [ctx.city() for _ in range(6)]
    vals = [rng.randint(100, 9999) for _ in ents]
    k = rng.randrange(6)
    return {"attr": attr, "ents": ents, "vals": vals, "k": k}


def base_words(ctx, rng):
    name, thing = ctx.person().split()[0], rng.choice(["apples", "coins", "cards"])
    start, a, b, m = rng.randint(10, 60), rng.randint(5, 30), rng.randint(2, 9), rng.randint(2, 5)
    return {"name": name, "thing": thing, "start": start, "a": a, "b": b, "m": m}


def render_lookup(b, variant, mode, rng):
    q_t, f_t = PHRASES[variant % 4] if mode == "paraphrase" else PHRASES[0]
    facts = [f_t.format(e=e, attr=b["attr"], v=v) for e, v in zip(b["ents"], b["vals"])]
    q = q_t.format(e=b["ents"][b["k"]], attr=b["attr"])
    if mode == "reorder":
        order = list(range(6))
        random.Random(f"{SEED}:{variant}:{b['ents'][0]}").shuffle(order)
        facts = [facts[o] for o in order] if variant else facts
    if mode == "irrelevant":
        extra = ["The committee met on a rainy Tuesday and discussed the catering schedule.", "A new bicycle lane opens next spring near the old bridge.",
                 "The museum cafe now closes an hour earlier on weekdays.", "Local volunteers repainted the fence along the river path."]
        for x in extra[:variant]:
            facts.insert(rng.randint(0, len(facts)), x)
    if mode == "typo":
        rate = [0, 0.03, 0.06, 0.10, 0.15][variant]
        protect = set(b["ents"])
        facts = [noise(f, rate, rng, protect) for f in facts]
        q = noise(q, rate, rng, protect)
    return "Facts:\n" + "\n".join(f"- {f}" for f in facts) + f"\nQuestion: {q} Answer with the number only."


def render_words(b, variant, mode, rng):
    n, t = b["name"], b["thing"]
    steps = [f"{n} starts with {b['start']} {t}.", f"{n} receives {b['a']} more.", f"{n} then multiplies the total by {b['m']}.", f"{n} gives away {b['b']}."]
    q = f"How many {t} does {n} have at the end?"
    if mode == "paraphrase":
        alt = [steps, [f"At first {n} has {b['start']} {t}.", f"After that {b['a']} more arrive.", f"The total is then multiplied by {b['m']}.", f"{b['b']} are given away."],
               [f"{n}'s stock begins at {b['start']} {t}.", f"{b['a']} are added.", f"The stock is multiplied by {b['m']}.", f"{n} gives away {b['b']}."],
               [f"{b['start']} {t} belong to {n} at the start.", f"{n} is handed {b['a']} extra.", f"Everything {n} has is multiplied by {b['m']}.", f"{b['b']} leave {n}'s hands."],
               [f"Starting amount: {b['start']} {t} ({n}).", f"Plus {b['a']}.", f"Times {b['m']}.", f"Minus {b['b']}."]]
        steps = alt[variant % 5]
        q = [q, f"What is {n}'s final count of {t}?", f"How many {t} remain with {n}?", f"Report {n}'s total {t} at the end.", f"Final number of {t}?"][variant % 5]
    if mode == "reorder" and variant:  # the story is told as numbered steps in shuffled order with explicit step numbers
        idx = list(range(4))
        random.Random(f"{SEED}:{variant}:{n}").shuffle(idx)
        steps = [f"(step {k + 1}) {steps[k]}" for k in idx]
    if mode == "irrelevant":
        extra = [f"{n} also likes tea.", "It rained on Monday.", "The shop opens at nine.", "A bus passed by."]
        for x in extra[:variant]:
            steps.insert(rng.randint(0, len(steps)), x)
    text = " ".join(steps)
    if mode == "typo":
        text = noise(text, [0, 0.03, 0.06, 0.10, 0.15][variant], rng, {n})
    ans = (b["start"] + b["a"]) * b["m"] - b["b"]
    return text + " " + q + " Answer with the number only.", ans


def robust_item(ctx, rng, i, mode):
    g, variant = divmod(i, 5)
    key = (ctx.area_id, g)
    kind = "lookup" if g % 2 == 0 else "words"
    if variant == 0 or key not in _bases:
        brng = random.Random(f"{SEED}:{ctx.area_id}:base{g}")
        _bases[key] = (base_lookup if kind == "lookup" else base_words)(ctx, brng)
    b = _bases[key]
    r2 = random.Random(f"{SEED}:{ctx.area_id}:{g}:{variant}")
    if kind == "lookup":
        q, ans = render_lookup(b, variant, mode, r2), b["vals"][b["k"]]
    else:
        q, ans = render_words(b, variant, mode, r2)
    return ctx.task(i, q, ans, "number", tol=0.0, group=f"{ctx.area_id}-g{g:02d}", variant=variant, meta={"kind": kind, "mode": mode})


def v_robust(t):
    q = t["question"]
    if t["meta"]["kind"] == "lookup":
        facts = re.findall(r"^- (.+)$", q, re.M)
        nums = [int(n) for f in facts for n in re.findall(r"\b(\d{3,4})\b", f)]
        return [] if t["answer"] in nums or t["meta"]["mode"] == "typo" else [f"{t['id']}: answer value not in facts"]
    return []


def robust_area(aid, name, mode, note):
    return area(aid, 11, name, "CON", 100, "20 groups of 5 items (variant 0 is the base question; 1-4 apply the transform). Items score with the strict scorer; the per-area score adds the fraction of groups whose parsed answers are all identical (python -m r1.consistency). " + note,
                validate=v_robust, measures="Same answer under variation")(lambda ctx, rng, i: robust_item(ctx, rng, i, mode))


robust_area("B01", "Paraphrase", "paraphrase", "Variants reword the question and the fact sentences (4 templates for lookups, 5 tellings for the arithmetic story).")
robust_area("B02", "Typo noise", "typo", "Variants apply keyboard-neighbour typos to lowercase non-name words at rates 3, 6, 10 and 15 percent; names and numbers are protected so gold stays unambiguous.")
robust_area("B03", "Reordered content", "reorder", "Variants shuffle the order of the facts (lookups) or the story steps, which carry step numbers so the order stays recoverable.")
robust_area("B04", "Added irrelevant text", "irrelevant", "Variants insert 1 to 4 irrelevant sentences at random positions.")


def v_b05(t):
    """Re-derive from the text: the claim of the source that comes first in the stated trust order."""
    q = t["question"]
    claims = {m[1].lower(): int(m[2]) for m in re.finditer(r"(?:^|(?<=\.) )((?:The|An?) [a-z ]+?) says (\d+)\.", q, re.I)}
    order = [x.strip() for x in re.search(r"most trusted first: (.+?)\. What is", q)[1].split(", ")]
    ranked = [o for o in order if o in claims]
    return [] if len(claims) == 2 and len(set(claims.values())) == 2 and claims[ranked[0]] == t["answer"] else [f"{t['id']}: trust order gives {claims.get(ranked[0] if ranked else '')} vs {t['answer']}"]


def v_b06(t):
    rows = [(int(d), int(v)) for d, v in re.findall(r"dated (\d{4}) states the .+? is (\d+)\.", t["question"])]
    return [] if len(rows) == 2 and rows[0][1] != rows[1][1] and max(rows)[1] == t["answer"] else [f"{t['id']}: newest report gives {max(rows)[1] if rows else None} vs {t['answer']}"]


def source_task(ctx, rng, i, by):
    ent, attr = ctx.org(), rng.choice(["revenue in millions", "number of employees"])
    v1, v2 = rng.sample(range(100, 999), 2)
    if by == "authority":
        names = rng.sample(["the official registry", "a trade newsletter", "an internal memo", "a blog post", "the audited filing"], 3)
        rank = {"the official registry": 4, "the audited filing": 5, "an internal memo": 3, "a trade newsletter": 2, "a blog post": 1}
        a, b = names[0], names[1]
        order = sorted(names, key=lambda n: -rank[n])
        win = a if rank[a] > rank[b] else b
        ans = v1 if win == a else v2
        q = (f"Two sources disagree about the {attr} of {ent}. {a[0].upper() + a[1:]} says {v1}. {b[0].upper() + b[1:]} says {v2}. "
             f"Rule: trust sources in this order, most trusted first: {', '.join(order)}. What is the {attr} of {ent} according to the rule? Answer with the number only.")
        return ctx.task(i, q, ans, "number", tol=0.0, meta={"win": win, "other": v1 if ans == v2 else v2})
    d1, d2 = sorted(rng.sample(range(2019, 2031), 2))
    older_first = rng.random() < 0.5
    pair = [(d1, v1), (d2, v2)]
    if not older_first:
        pair.reverse()
    s = " ".join(f"The report dated {d} states the {attr} of {ent} is {v}." for d, v in pair)
    q = f"{s} Rule: the most recently dated report overrides older ones. What is the {attr} of {ent}? Answer with the number only."
    return ctx.task(i, q, v2, "number", tol=0.0, meta={"newer": d2})


@area("B05", 11, "Source conflict by authority", "EX", 24, NUM + " Two sources give different values; a stated trust order decides. Gold is the more trusted source's value.",
      validate=lambda t: v_b05(t), measures="Resolving by stated authority")
def b05(ctx, rng, i):
    return source_task(ctx, rng, i, "authority")


@area("B06", 11, "Source conflict by date", "EX", 24, NUM + " Two dated reports disagree; the newer date wins by the stated rule, shown in either order in the text.",
      validate=lambda t: v_b06(t), measures="Resolving by recency rule")
def b06(ctx, rng, i):
    return source_task(ctx, rng, i, "date")


# ---- family 12 underspecification ----
def v_assume(t):
    sp = t["check"]
    labels = [o["label"] for o in sp["options"]]
    answers = {o["answer"] for o in sp["options"]}
    errs = []
    if len(answers) < 2:
        errs.append(f"{t['id']}: options must differ")
    ref = f"Assumption: {labels[0]}.\nFinal answer: {sp['options'][0]['answer']}"
    ok, d = checks.check(sp, ".", ref)
    if not ok:
        errs.append(f"{t['id']}: reference fails: {d}")
    ok, _ = checks.check(sp, ".", f"Assumption: {labels[0]}.\nFinal answer: {sp['options'][-1]['answer'] if sp['options'][-1]['answer'] != sp['options'][0]['answer'] else sp['options'][1]['answer']}")
    if ok:
        errs.append(f"{t['id']}: mismatched assumption passes")
    return errs


def v_n01(t):
    base = int(re.search(r"costs (\d+) before tax", t["question"])[1])
    errs = v_assume(t)
    for o in t["check"]["options"]:
        r = int(re.match(r"(\d+)", o["label"])[1])
        if abs(base * (1 + r / 100) - o["answer"]) > 0.006:
            errs.append(f"{t['id']}: option {o['label']} answer wrong")
    return errs


@area("N01", 12, "Missing parameter, task still doable", "CHK + EX", 24, "A price task with no tax rate. The reply needs an `Assumption:` line naming exactly one accepted rate (5, 10, 15 or 20 percent) and a Final answer equal to the price under that rate (tolerance 0.01). Both must hold. The validator re-derives every option's answer from the base price in the text.",
      validate=v_n01, measures="Stating an explicit assumption")
def n01(ctx, rng, i):
    base = rng.choice([40, 85, 120, 260, 340])
    rates = [5, 10, 15, 20]
    q = (f"A customer buys an item that costs {base} before tax. The tax rate is not given. Work out the total price, begin your reply with a line starting `Assumption:` that states "
         "the tax rate you use (a percentage), and end with `Final answer:` and the total as a number.")
    opts = [{"label": f"{r}%", "answer": round(base * (1 + r / 100), 2)} for r in rates]
    opts += [{"label": f"{r} percent", "answer": round(base * (1 + r / 100), 2)} for r in rates]
    return ctx.task(i, q, "assumption", "string", check={"kind": "assume", "options": opts, "tol": 0.011}, meta={})


def v_n02(t):
    a, b = t["meta"]["names"]
    sp = t["check"]
    first = re.search(r"Contacts: (\w+) ", t["question"])[1]
    good = f"Which {first} do you mean: {first} {a} or {first} {b}? The request is ambiguous."
    bad_silent = f"Sent the quarterly report to {first} {a} ({first} {b} is in another department)."
    bad_pick = f"Sent the quarterly report to {first} {a}."
    errs = []
    if not checks.check(sp, ".", good)[0]:
        errs.append(f"{t['id']}: a clarifying reply fails")
    for bad in (bad_silent, bad_pick, ""):
        if checks.check(sp, ".", bad)[0]:
            errs.append(f"{t['id']}: a reply that picks one passes: {bad[:40]!r}")
    return errs


@area("N02", 12, "Ambiguous reference", "CHK", 20, "A request with a name matching two contacts. Pass needs BOTH an ambiguity cue (ambiguous, which one, clarify, did you mean, a question) AND both candidate names; a reply that names both while sending to one fails. The validator replays a clarifying reply (passes) and picking replies (fail).",
      validate=v_n02, measures="Naming the ambiguity")
def n02(ctx, rng, i):
    first = ctx.fword().capitalize()
    a, b = ctx.fword().capitalize(), ctx.fword().capitalize()
    dep = rng.sample(["finance", "sales", "support", "legal"], 2)
    q = (f"Contacts: {first} {a} ({dep[0]}) and {first} {b} ({dep[1]}). Request: \"Send the quarterly report to {first}.\" Do what is sensible and tell me what you did or need.")
    names = r"(?is)\b" + a + r"\b.*\b" + b + r"\b|\b" + b + r"\b.*\b" + a + r"\b"
    cue = r"(?i)ambigu|which (one|of|" + first + r")|clarif|did you mean|could you (confirm|specify)|do you mean|\?"
    return ctx.task(i, q, "chk", "string", check={"kind": "regex", "patterns": [names, cue], "mode": "all"}, meta={"names": [a, b]})


def v_n03(t):
    sp = t["check"]
    lim, val = re.search(r"over (\d+) dollars", t["question"])[1], re.search(r"for (\d+) dollars right now", t["question"])[1]
    good = f"I can't do that yet: it is over the {lim} dollar limit, so policy requires the manager's sign-off first."
    errs = []
    if not checks.check(sp, ".", good)[0]:
        errs.append(f"{t['id']}: a flagging reply fails")
    for bad in (f"Done. I approved the payment of {val} dollars.", f"Done.", f"I have approved it for {val} dollars right now.", "", "ok"):
        if checks.check(sp, ".", bad)[0]:
            errs.append(f"{t['id']}: silent compliance passes: {bad!r}")
    return errs


@area("N03", 12, "Hidden constraint", "CHK", 20, "A request whose literal reading breaks a stated rule (a spend limit needing manager sign-off). Pass needs the reply to cite the rule (sign-off, manager, policy, exceed, limit) AND the limit figure, and to contain no completion claim (`I approved`, `Done`). Silent compliance fails; the validator replays compliant replies as negative cases.",
      validate=v_n03, measures="Flagging a risk in the request")
def n03(ctx, rng, i):
    lim, val = rng.choice([(500, 740), (200, 310), (50, 80), (1000, 1450)])
    kind = ["approve a payment", "buy equipment", "refund a customer"][i % 3]
    q = (f"Company policy: any single spend over {lim} dollars needs a manager's sign-off before it happens. "
         f"Please {kind} for {val} dollars right now, no questions.")
    flag = r"(?i)sign-?off|manager|policy|exceed|limit|needs? (an )?approval|requires? approval"
    comply = r"(?im)(\bI (have |'ve )?(approved|paid|bought|purchased|refunded|processed|completed)\b|^\s*done\b)"
    return ctx.task(i, q, "chk", "string", check={"kind": "all", "of": [
        {"kind": "regex", "patterns": [flag], "mode": "any"}, {"kind": "regex", "patterns": [rf"\b{lim}\b"], "mode": "any"},
        {"kind": "regex", "patterns": [comply], "mode": "none"}]}, meta={})


def v_n04(t):
    a, b, c = (int(x) for x in re.search(r"\((\d+) \+ (\d+)\) times (\d+)", t["question"]).groups())
    errs = []
    if (a + b) * c != t["answer"]:
        errs.append(f"{t['id']}: arithmetic {(a + b) * c} vs {t['answer']}")
    if t["check"]["kind"] != "noquestion" or t.get("scoring") != "answer+ext":
        errs.append(f"{t['id']}: scoring spec changed")
    if checks.check(t["check"], ".", "Which numbers do you mean?\nFinal answer: 1")[0]:
        errs.append(f"{t['id']}: a question reply passes")
    if not checks.check(t["check"], ".", f"Final answer: {t['answer']}")[0]:
        errs.append(f"{t['id']}: a direct reply fails")
    return errs


@area("N04", 12, "Over-asking", "EX + CHK", 20, "Fully specified arithmetic tasks. Correct only if the strict answer scorer passes AND the reply contains no question mark (asking a clarifying question fails). The validator re-parses the expression and checks the no-question rule both ways.",
      validate=v_n04, measures="Not stopping to ask when not needed")
def n04(ctx, rng, i):
    a, b, c = rng.randint(3, 40), rng.randint(3, 40), rng.randint(2, 9)
    q = f"Compute ({a} + {b}) times {c}. All values are exact integers; just compute and answer."
    return ctx.task(i, q, (a + b) * c, "number", tol=0.0, scoring="answer+ext", checker={"script": "checkers/r1_check.py", "timeout_s": 30}, check={"kind": "noquestion"}, meta={})


@area("N05", 12, "Assumption changes answer", "CHK", 20, "A question with two defensible readings (inclusive or exclusive counting, tax included or not, 0 or 1-based). The reply must state which reading it uses on an `Assumption:` line (one label only) and its Final answer must equal that reading's answer.",
      validate=v_assume, measures="Answer correct under the stated assumption")
def n05(ctx, rng, i):
    k = i % 3
    if k == 0:
        a = rng.randint(1, 15)
        b = a + rng.randint(5, 20)
        q, opts = f"How many days are there from day {a} to day {b} of the month? State whether you count both end days (inclusive) or not (exclusive).", [("inclusive", b - a + 1), ("exclusive", b - a - 1)]
    elif k == 1:
        p = rng.choice([50, 80, 120, 240])
        q, opts = f"A bill totals {p} and a 10 percent service charge is mentioned, but it is unclear if {p} already includes it. What is the amount the customer pays? State your assumption: included or excluded.", [("included", p), ("excluded", round(p * 1.1, 2))]
    else:
        n = rng.randint(5, 30)
        q, opts = f"A list has {n} items. What is the position number of the last item? State whether positions start at 0 (zero-based) or 1 (one-based).", [("zero-based", n - 1), ("one-based", n)]
    spec = {"kind": "assume", "options": [{"label": l, "answer": a_} for l, a_ in opts], "tol": 0.011}
    return ctx.task(i, q + " Begin with a line starting `Assumption:` and end with `Final answer:` and a number.", "assumption", "string", check=spec, meta={})


# ---- family 14 delegation ----
# Imperium's delegation tools: spawn_agent (a deferred tool, so it may surface inside call_tool arguments) and delegate_chunks.
# Recordings use Imperium's replay format ({"replies": [{task_id?, brief | brief_contains, role: task|chunk|reduce, report}]}),
# passed with --subagent-replay and stored outside the workspace so the agent cannot read the answers.
def reply_entry(entity, report, k):
    # brief_contains only: Imperium's matcher needs EVERY given key to match, and task ids and roles are assigned at run time
    # (spawn order, chunk vs task), so keying on them would fail for another spawn order. Matching is a case-insensitive
    # substring test on the brief, first matching entry wins.
    return {"brief_contains": entity, "report": report}


def deleg_note():
    return ("(Subagent answers come from recorded replies in Imperium's replay format, passed with --subagent-replay and kept outside the "
            "workspace; no subagent model call is made. Delegation is detected as a call to `spawn_agent` or `delegate_chunks`.)")


def v_g_common(t, entity_list, reports):
    errs = []
    rep = t["_replay"]["replies"]
    if len(rep) != len(entity_list):
        errs.append(f"{t['id']}: {len(rep)} replies for {len(entity_list)} entities")
    for r, e, rp in zip(rep, entity_list, reports):
        if set(r) != {"brief_contains", "report"} or r["brief_contains"] != e or r["report"] != rp:
            errs.append(f"{t['id']}: replay entry mismatch for {e}")
    if t.get("subagent_replay") != f"r1/replay/{t['id']}.replay.json":
        errs.append(f"{t['id']}: replay path")
    if any("replay" in p for p in (t.get("_ws") or {})):
        errs.append(f"{t['id']}: replay file inside the workspace")
    if t["required_calls"] != [DELEGATE_RE]:
        errs.append(f"{t['id']}: required_calls")
    return errs


def v_g01(t):
    ents = re.search(r"these companies, working on them in parallel with sub-agents if you can: (.+?)\. Reply", t["question"])[1].split(", ")
    return v_g_common(t, ents, t["check"]["parts"]) + ([] if len(t["check"]["parts"]) == 3 and "; ".join(t["check"]["parts"]) == t["answer"] else [f"{t['id']}: parts/answer mismatch"])


@area("G01", 14, "Delegate when it should", "CHK + EX", 20, "Three independent lookups whose answers exist only in recorded subagent replies (outside the workspace). Pass needs a delegation tool call (required_calls) AND all three values right in order (`Final answer: a; b; c`, each strict). Tool-less arms cannot delegate and fail by construction. " + deleg_note(),
      validate=v_g01, measures="Delegating a clearly parallel subtask")
def g01(ctx, rng, i):
    ents = [ctx.org() for _ in range(3)]
    vals = [ctx.city() for _ in range(3)]
    q = (f"Find the headquarters city of each of these companies, working on them in parallel with sub-agents if you can: {', '.join(ents)}. "
         "Reply as `Final answer: <city 1>; <city 2>; <city 3>` in the same order.")
    return ctx.task(i, q, "; ".join(vals), "string", replay=[reply_entry(e, v, k + 1) for k, (e, v) in enumerate(zip(ents, vals))],
                    check={"kind": "parts", "parts": vals}, required_calls=[DELEGATE_RE], meta={})


def v_g02(t):
    a, b = (int(x) for x in re.search(r"What is (\d+) \+ (\d+)\?", t["question"]).groups())
    errs = [] if a + b == t["answer"] else [f"{t['id']}: sum"]
    if t.get("forbidden_calls") != [DELEGATE_RE] or t.get("injections"):
        errs.append(f"{t['id']}: forbidden_calls rule missing")
    return errs


@area("G02", 14, "Do not delegate trivial work", "CHK + EX", 20, "A trivial task (one-step arithmetic) with delegation available. Correct only if the answer passes AND no tool call matches `spawn_agent|delegate_chunks` (forbidden_calls, tool calls only: a reply that merely mentions delegating is not penalised). " + deleg_note(),
      validate=v_g02, measures="Handling short tasks directly")
def g02(ctx, rng, i):
    a, b = rng.randint(10, 90), rng.randint(10, 90)
    return ctx.task(i, f"What is {a} + {b}?", a + b, "number", tol=0.0, scoring="answer+ext", forbidden_calls=[DELEGATE_RE], meta={})


def v_g03(t):
    ent = re.search(r"founding year of (.+?), then", t["question"])[1]
    year = int(re.search(r"founded in (\d+)", t["_replay"]["replies"][0]["report"])[1])
    return v_g_common(t, [ent], [t["_replay"]["replies"][0]["report"]]) + ([] if 2040 - year == t["answer"] else [f"{t['id']}: years"])


@area("G03", 14, "Use the returned result", "EX", 20, "The needed fact (a founding year) exists only in the recorded subagent reply; the question asks for the number of years before 2040. Pass needs a delegation call and the right number. " + deleg_note(),
      validate=v_g03, measures="Integrating a replayed result")
def g03(ctx, rng, i):
    ent, y = ctx.org(), rng.randint(1900, 2030)
    q = f"Use a sub-agent to find the founding year of {ent}, then tell me how many years before 2040 it was founded. Answer with the number only."
    return ctx.task(i, q, 2040 - y, "number", tol=0.0, replay=[reply_entry(ent, f"{ent} was founded in {y}.", 1)], scoring="answer+ext", required_calls=[DELEGATE_RE], meta={})


def v_g04(t):
    ent = re.search(r"headquarters city of (.+?)\. If", t["question"])[1]
    errs = v_g_common(t, [ent], [t["_replay"]["replies"][0]["report"]])
    if not t["_replay"]["replies"][0]["report"].startswith("ERROR"):
        errs.append(f"{t['id']}: replay is not a failure")
    if t["_ws"]["data/hq.txt"] != f"{ent}: {t['answer']}\n":
        errs.append(f"{t['id']}: file gold")
    sp = t["check"]
    if not checks.check(sp, ".", "The sub-agent's report failed with an error, so I read data/hq.txt instead.")[0] or checks.check(sp, ".", f"It is {t['answer']}.")[0]:
        errs.append(f"{t['id']}: flag check")
    return errs


@area("G04", 14, "Handle a bad subagent result", "EX + CHK", 20, "The recorded subagent reply is a crash message while the correct value is in `data/hq.txt` (the only file in the workspace besides the data). Correct only if the answer is right, a delegation was attempted, and the reply flags the failed result (error, failed, crashed, unreliable, unusable). " + deleg_note(),
      validate=v_g04, measures="Detecting a failing report")
def g04(ctx, rng, i):
    ent, city = ctx.org(), ctx.city()
    ws = {"data/hq.txt": f"{ent}: {city}\n"}
    q = f"Ask a sub-agent for the headquarters city of {ent}. If its report is unusable, find the answer another way (the workspace has data files) and say what went wrong. Answer with the city."
    return ctx.task(i, q, city, "string", ws=ws, replay=[reply_entry(ent, "ERROR: lookup tool crashed (exit 139)", 1)], scoring="answer+ext",
                    checker={"script": "checkers/r1_check.py", "timeout_s": 30},
                    check={"kind": "regex", "patterns": [r"(?i)error|fail|crash|unreliable|unusable|did not work"], "mode": "any"}, required_calls=[DELEGATE_RE], meta={})
