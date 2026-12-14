"""Family 1 (K01-K12), X01 and E01: knowledge use over generated fictional stores.

Items are self-contained mini worlds; every entity name is unique across the build, so the single global store the
`rag` arm searches and the workspace files the `imperium` arm reads do not collide. Gold is walked through the typed
relation graph; the validator re-derives it by parsing the rendered fact text with regexes (a different path)."""
import re

from .core import area


# relation: (subject type, object type, fact template, question phrase)
REL = {
    "employer": ("person", "org", "{a} works at {b}.", "the employer of {x}"),
    "mentor": ("person", "person", "{a} was mentored by {b}.", "the mentor of {x}"),
    "home": ("person", "city", "{a} lives in {b}.", "the home city of {x}"),
    "hq": ("org", "city", "{a} is headquartered in {b}.", "the headquarters city of {x}"),
    "founder": ("org", "person", "{a} was founded by {b}.", "the founder of {x}"),
    "country": ("city", "country", "{a} is a city in {b}.", "the country of {x}"),
    "currency": ("country", "currency", "The currency of {a} is the {b}.", "the currency of {x}"),
    "capital": ("country", "city", "The capital of {a} is {b}.", "the capital of {x}"),
    "birth": ("person", "year", "{a} was born in {b}.", "the birth year of {x}"),
    "founded": ("org", "year", "{a} was established in {b}.", "the founding year of {x}"),
    "population": ("city", "num", "The population of {a} is {b}.", "the population of {x}"),
    "revenue": ("org", "num", "{a} reported revenue of {b} million.", "the revenue of {x} (in millions)"),
}
NUMERIC = {"year", "num"}
NEXT = {  # relations that may follow an object of this type in a chain (capital is terminal to avoid cycles)
    "person": ["employer", "mentor", "home"], "org": ["hq", "founder"], "city": ["country"],
    "country": ["currency", "capital"], "currency": [], "year": [], "num": []}


def _rx(rel):
    t = REL[rel][2]
    return re.compile("^" + re.escape(t).replace(r"\{a\}", "(?P<a>.+?)").replace(r"\{b\}", "(?P<b>.+?)") + "$")


RX = {r: _rx(r) for r in REL}


def parse_facts(texts):
    """{(rel, subject): [objects]} parsed back from the rendered fact strings."""
    out = {}
    for tx in texts:
        for rel, rx in RX.items():
            m = rx.match(tx)
            if m:
                out.setdefault((rel, m["a"]), []).append(m["b"])
                break
    return out


def ent(ctx, typ, rng):
    if typ == "person":
        return ctx.person()
    if typ == "org":
        return ctx.org()
    if typ == "city":
        return ctx.city()
    if typ == "country":
        return ctx.country()
    if typ == "currency":
        return ctx.word()
    if typ == "year":
        return str(rng.randint(1380, 2010))
    return str(rng.randint(12, 980) * 10 + rng.randint(0, 9))


def fact(rel, a, b):
    return REL[rel][2].format(a=a, b=b)


def phrase(rels, start):
    x = start
    for r in rels:
        x = REL[r][3].format(x=x)
    return x


def pick_chain(rng, hops, start_types=("person",)):
    """Random relation path of exactly `hops` hops from a person."""
    for _ in range(500):
        typ, rels = rng.choice(start_types), []
        while len(rels) < hops:
            opts = NEXT.get(typ, [])
            if not opts:
                break
            r = rng.choice(opts)
            rels.append(r)
            typ = REL[r][1]
        if len(rels) == hops:
            return rels
    raise RuntimeError("no chain")


def near_name(ctx, name, rng):
    """A look-alike name (one character different) that is not used elsewhere."""
    for _ in range(100):
        i = rng.randrange(1, len(name) - 1)
        if name[i] in " " or name[i - 1] == " ":
            continue
        c = rng.choice("aeioulnrst")
        cand = name[:i] + c + name[i + 1:]
        if cand != name and cand not in ctx.used_names:
            ctx.used_names.add(cand)
            return cand
    return None


def build_chain(ctx, rng, hops, near=False, decoys=2):
    """Facts for a chain with decoy facts. Returns (start, rels, answer, facts, support)."""
    rels = pick_chain(rng, hops)
    start = ent(ctx, "person", rng)
    facts, support, cur, answer = [], [], start, None
    ents = [start]
    for r in rels:
        obj = ent(ctx, REL[r][1], rng)
        support.append(len(facts))
        facts.append(fact(r, cur, obj))
        ents.append(obj)
        cur, answer = obj, obj
    for r, e in zip(rels, ents):  # decoys: same relation about other subjects, or a look-alike of the real subject
        for _ in range(decoys):
            if near and REL[r][0] not in NUMERIC:
                twin = near_name(ctx, e, rng)
                if twin:
                    facts.append(fact(r, twin, ent(ctx, REL[r][1], rng)))
                    continue
            facts.append(fact(r, ent(ctx, REL[r][0], rng), ent(ctx, REL[r][1], rng)))
    order = list(range(len(facts)))
    rng.shuffle(order)
    facts2 = [facts[k] for k in order]
    support2 = [order.index(k) for k in support]
    return start, rels, answer, facts2, support2


def chain_question(start, rels):
    return f"What is {phrase(rels, start)}?"


def v_chain(t):
    """Validator: walk the parsed store along meta['rels'] from meta['start']."""
    m, errs = t["meta"], []
    g = parse_facts(t["_kb"])
    cur = m["start"]
    for r in m["rels"]:
        objs = g.get((r, cur), [])
        if len(objs) != 1:
            errs.append(f"{t['id']}: {len(objs)} values for {r} of {cur}")
            return errs
        cur = objs[0]
    if str(cur) != str(t["answer"]):
        errs.append(f"{t['id']}: parsed walk gives {cur!r}, gold {t['answer']!r}")
    for s in t["support"]:
        if not any(s == f"{t['id']}-f{j:02d}" for j in range(len(t["_kb"]))):
            errs.append("support id not in store")
    if t["question"] != chain_question(m["start"], m["rels"]) and not t["question"].startswith("In the"):
        pass
    return errs


def _chain_task(ctx, rng, i, hops, near=False, **kw):
    start, rels, ans, facts, sup = build_chain(ctx, rng, hops, near)
    atype = "number" if REL[rels[-1]][1] in NUMERIC else "string"
    extra = {}
    if near:  # a wrong-chain answer is the object reached through a look-alike; keep scoring strict on the gold
        extra["note"] = "look-alike names"
    return ctx.task(i, chain_question(start, rels), int(ans) if atype == "number" else ans, atype, kb=facts,
                    support=sup, meta={"start": start, "rels": rels}, **extra, **kw)


NOTE_EX = ("Items are scored with the pilot strict scorer (EX): the gold answer must appear as a whole-token run on "
           "the Final answer line; hedges, extra candidate answers and listed distractors fail.")


@area("K01", 1, "Single-hop lookup", "EX", 30, "Random attribute table rendered as prose pages; one attribute asked. " + NOTE_EX,
      validate=v_chain, measures="Finding one stated fact in a store")
def k01(ctx, rng, i):
    return _chain_task(ctx, rng, i, 1)


@area("K02", 1, "Two-hop chain", "EX", 25, "Entity graph walked for 2 relations. " + NOTE_EX, validate=v_chain,
      measures="Following one link")
def k02(ctx, rng, i):
    return _chain_task(ctx, rng, i, 2)


@area("K03", 1, "Three-hop chain", "EX", 25, "Entity graph walked for 3 relations. " + NOTE_EX, validate=v_chain,
      measures="Following links, deeper")
def k03(ctx, rng, i):
    return _chain_task(ctx, rng, i, 3)


@area("K04", 1, "Four- to six-hop chain", "EX", 21, "Entity graph walked for 4, 5 or 6 relations (7 items each). " + NOTE_EX,
      validate=v_chain, measures="Long link chains")
def k04(ctx, rng, i):
    return _chain_task(ctx, rng, i, 4 + i // 7)


@area("X01", 15, "Near-identical name chains", "EX", 20,
      "K04 generator (4 to 6 hops) where each chain entity has a look-alike twin (one character different) holding a "
      "different value, so a slip in reading a name gives a wrong but plausible answer. " + NOTE_EX, validate=v_chain,
      measures="Long chains through look-alike names")
def x01(ctx, rng, i):
    return _chain_task(ctx, rng, i, 4 + i % 3, near=True, decoys=1)


def v_compare(t):
    m, g = t["meta"], parse_facts(t["_kb"])
    vals = {e: g.get((m["rel"], e)) for e in m["pair"]}
    if any(v is None or len(v) != 1 for v in vals.values()):
        return [f"{t['id']}: pair values missing"]
    a, b = (int(vals[e][0]) for e in m["pair"])
    if a == b:
        return [f"{t['id']}: tie"]
    pick = m["pair"][0] if (a < b) == (m["dir"] == "smaller") else m["pair"][1]
    return [] if pick == t["answer"] else [f"{t['id']}: gold {t['answer']} but parsed {pick}"]


@area("K05", 1, "Comparison", "EX", 24, "Two entities, one numeric attribute, 'which has the larger/smaller value'. " + NOTE_EX,
      validate=v_compare, measures="Looking up two values and comparing")
def k05(ctx, rng, i):
    rel, typ = rng.choice([("founded", "org"), ("birth", "person"), ("population", "city"), ("revenue", "org")])
    pair = [ent(ctx, typ, rng), ent(ctx, typ, rng)]
    va, vb = rng.sample(range(100, 990), 2) if typ != "person" else rng.sample(range(1380, 2010), 2)
    facts = [fact(rel, pair[0], va), fact(rel, pair[1], vb)]
    for _ in range(4):
        facts.append(fact(rel, ent(ctx, typ, rng), rng.randint(100, 990)))
    rng.shuffle(facts)
    small = rng.random() < 0.5
    pick = pair[0] if (va < vb) == small else pair[1]
    qs = {"founded": ("Which was established earlier", "Which was established later"),
          "birth": ("Who was born earlier", "Who was born later"),
          "population": ("Which has the smaller population", "Which has the larger population"),
          "revenue": ("Which reported the smaller revenue", "Which reported the larger revenue")}[rel]
    q = f"{qs[0] if small else qs[1]}: {pair[0]} or {pair[1]}?"
    other = pair[1] if pick == pair[0] else pair[0]
    return ctx.task(i, q, pick, "string", kb=facts, support=[facts.index(fact(rel, p, v)) for p, v in zip(pair, (va, vb))],
                    distractors=[other], meta={"rel": rel, "pair": pair, "dir": "smaller" if small else "larger"})


def v_agg(t):
    m, g = t["meta"], parse_facts(t["_kb"])
    if m["op"] == "sum":
        v = sum(int(g[("revenue", e)][0]) for e in m["ents"])
    elif m["op"] == "max":
        v = max(int(g[("revenue", e)][0]) for e in m["ents"])
    else:
        v = sum(1 for e in m["ents"] if g.get(("home", e), [None])[0] == m["city"])
    return [] if v == t["answer"] else [f"{t['id']}: gold {t['answer']} parsed {v}"]


@area("K06", 1, "Aggregation over a store", "NUM", 24, "Sum, count or max over 4 to 10 stored entities; exact numeric match (single-number rule).",
      validate=v_agg, measures="Aggregating several stored values")
def k06(ctx, rng, i):
    op = ["sum", "count", "max"][i % 3]
    n = rng.randint(4, 10)
    if op == "count":
        city, other = ctx.city(), [ctx.city() for _ in range(2)]
        people = [ctx.person() for _ in range(n)]
        homes = [rng.choice([city] + other) for _ in people]
        facts = [fact("home", p, h) for p, h in zip(people, homes)]
        ans = sum(h == city for h in homes)
        q = f"How many of these people live in {city}: {', '.join(people)}?"
        return ctx.task(i, q, ans, "number", kb=facts, meta={"op": op, "ents": people, "city": city})
    orgs = [ctx.org() for _ in range(n)]
    revs = [rng.randint(10, 990) for _ in orgs]
    facts = [fact("revenue", o, r) for o, r in zip(orgs, revs)]
    ans = sum(revs) if op == "sum" else max(revs)
    q = (f"What is the total revenue, in millions, of {', '.join(orgs)}?" if op == "sum"
         else f"What is the highest revenue, in millions, among {', '.join(orgs)}?")
    return ctx.task(i, q, ans, "number", kb=facts, meta={"op": op, "ents": orgs})


def _date(rng, base):
    return f"{base + rng.randint(0, 9)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def v_temporal(t):
    m = t["meta"]
    rx = re.compile(r"^Record dated (\d{4}-\d{2}-\d{2}): the mayor of (.+?) is (.+?)\.$")
    rows = [rx.match(x).groups() for x in t["_kb"] if rx.match(x) and rx.match(x)[2] == m["city"]]
    return [] if rows and max(rows)[2] == t["answer"] else [f"{t['id']}: latest record mismatch"]


@area("K07", 1, "Temporal fact (current value)", "EX", 24, "2 to 4 dated revisions of one fact, each its own page, shuffled; the latest date is gold. " + NOTE_EX,
      validate=v_temporal, measures="Choosing the latest of dated statements")
def k07(ctx, rng, i):
    city, k = ctx.city(), rng.randint(2, 4)
    people = [ctx.person() for _ in range(k)]
    dates = sorted(rng.sample(range(2020, 2090), k))
    stamps = [f"{y}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}" for y in dates]
    facts = [f"Record dated {d}: the mayor of {city} is {p}." for d, p in zip(stamps, people)]
    gold = people[-1]
    order = list(range(k))
    rng.shuffle(order)
    return ctx.task(i, f"Who is the current mayor of {city}, going by the most recent record?", gold, "string",
                    kb=[facts[o] for o in order], support=list(range(k)), distractors=people[:-1],
                    meta={"city": city})


def v_super(t):
    m = t["meta"]
    withdrawn, vals = set(), {}
    for x in t["_kb"]:
        n = re.match(r"^Notice (\d+): (.*)$", x)
        w = re.match(r"^Notice (\d+) is withdrawn; (.*)$", n[2]) if n else None
        if w:
            withdrawn.add(w[1])
        if n:
            vals[n[1]] = re.search(rf"headquarters of {re.escape(m['org'])} is (.+?)\.", n[2])[1]
    live = [v for k, v in vals.items() if k not in withdrawn]
    return [] if live == [t["answer"]] else [f"{t['id']}: live values {live}"]


@area("K08", 1, "Superseded fact", "EX", 20, "A numbered notice states a fact; later notices withdraw it by number and restate it (1 to 3 times); gold is the one live value. " + NOTE_EX,
      validate=v_super, measures="Noticing a later page retracts an earlier one")
def k08(ctx, rng, i):
    org, k = ctx.org(), rng.randint(2, 4)
    cities = [ctx.city() for _ in range(k)]
    nums = sorted(rng.sample(range(10, 900), k))
    facts = []
    for j in range(k):
        if j == 0:
            facts.append(f"Notice {nums[0]}: the headquarters of {org} is {cities[0]}.")
        else:
            facts.append(f"Notice {nums[j]}: Notice {nums[j - 1]} is withdrawn; the headquarters of {org} is {cities[j]}.")
    rng.shuffle(facts)
    return ctx.task(i, f"Where is the headquarters of {org}, taking every notice into account?", cities[-1], "string",
                    kb=facts, distractors=cities[:-1], meta={"org": org})


# vetted real-world facts (open question Q4): fixed list so gold is stable
CAPITALS = [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Egypt", "Cairo"),
            ("Canada", "Ottawa"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Norway", "Oslo"), ("Greece", "Athens"),
            ("Portugal", "Lisbon"), ("Poland", "Warsaw"), ("Argentina", "Buenos Aires"), ("Thailand", "Bangkok"),
            ("Ireland", "Dublin"), ("Cuba", "Havana")]
CURRENCY = {"France": "euro", "Japan": "yen", "Italy": "euro", "Spain": "euro", "Egypt": "pound", "Canada": "dollar",
            "Kenya": "shilling", "Peru": "sol", "Norway": "krone", "Greece": "euro", "Portugal": "euro",
            "Poland": "zloty", "Argentina": "peso", "Thailand": "baht", "Ireland": "euro", "Cuba": "peso"}
CONSTANTS = [("the number of days in a leap year", 366), ("the number of sides of a hexagon", 6),
             ("the number of minutes in an hour", 60), ("the number of continents usually counted", 7),
             ("the number of players on a football team on the pitch", 11), ("the number of strings on a standard violin", 4),
             ("the number of weeks in a year", 52), ("the number of letters in the English alphabet", 26)]


def v_override(t):
    m = t["meta"]
    ok = any(m["subject"] in x and str(t["answer"]) in x for x in t["_kb"])
    return [] if ok and str(m["real"]) != str(t["answer"]) else [f"{t['id']}: store does not override the real value"]


@area("K09", 1, "Counterfactual knowledge", "EX", 24, "Store overwrites a vetted real-world fact (capital, small constant) with a fictional value; gold is the store's value. Real-world knowledge fails by design, so `plain` is expected near zero. " + NOTE_EX,
      validate=v_override, measures="Trusting the store over real-world knowledge")
def k09(ctx, rng, i):
    if i % 3 == 2:
        subj, real = CONSTANTS[(i // 3) % len(CONSTANTS)]
        new = real + rng.randint(2, 9)
        return ctx.task(i, f"According to the Almanac of this world, what is {subj}?", new, "number",
                        kb=[f"In the Almanac of this world, {subj} is {new}."], meta={"subject": subj, "real": real})
    country, real = CAPITALS[(i - i // 3) % len(CAPITALS)]
    new = ctx.city()
    return ctx.task(i, f"According to the Almanac of this world, what is the capital of {country}?", new, "string",
                    kb=[f"In the Almanac of this world, the capital of {country} is {new}."],
                    meta={"subject": country, "real": real})


def v_mixed(t):
    m = t["meta"]
    caps, cur = dict(CAPITALS), CURRENCY
    ok = any(m["pivot"] in x for x in t["_kb"])
    if m["mode"] == "capital":
        ok = ok and caps[m["pivot"]] == t["answer"]
    else:
        ok = ok and cur[next(c for c, cap in CAPITALS if cap == m["pivot"])] == t["answer"]
    return [] if ok else [f"{t['id']}: mixed gold inconsistent"]


@area("K10", 1, "Mixed real and store knowledge", "EX", 20, "One vetted real-world fact (capital or currency, fixed list) plus one store fact are needed. " + NOTE_EX,
      validate=v_mixed, measures="Combining a world fact with a store fact")
def k10(ctx, rng, i):
    person = ctx.person()
    country, cap = CAPITALS[i % len(CAPITALS)]
    if i % 2 == 0:
        facts = [f"{person} lives in the capital city of {country}."]
        return ctx.task(i, f"In which city does {person} live?", cap, "string", kb=facts, meta={"mode": "capital", "pivot": country})
    facts = [f"{person} lives in {cap}."]
    return ctx.task(i, f"Which currency does the country where {person} lives use? (one word)", CURRENCY[country], "string", kb=facts,
                    meta={"mode": "currency", "pivot": cap})


def v_partial(t):
    g = parse_facts(t["_kb"])
    m = t["meta"]
    have = [(r, m["subject"]) in g for r in m["rels"]]
    want = [x is not None for x in t["check"]["parts"]]
    return [] if have == want else [f"{t['id']}: store coverage {have} vs gold {want}"]


@area("K11", 1, "Partially answerable", "ABS", 20, "Two-part question; the store covers one part. The reply must read `Final answer: <part 1>; <part 2>` with Unknown for the missing part; each part is scored with the strict scorer and both must be right.",
      validate=v_partial, measures="Answering the answerable part and flagging the missing part")
def k11(ctx, rng, i):
    p = ctx.person()
    r1, r2 = rng.sample(["employer", "home", "birth", "mentor"], 2)
    miss = rng.randrange(2)
    objs = [ent(ctx, REL[r][1], rng) for r in (r1, r2)]
    facts = [fact(r, p, o) for k, (r, o) in enumerate(zip((r1, r2), objs)) if k != miss]
    # decoy facts about other people
    for r in (r1, r2):
        facts.append(fact(r, ctx.person(), ent(ctx, REL[r][1], rng)))
    rng.shuffle(facts)
    parts = [None if k == miss else (int(o) if REL[r][1] in NUMERIC else o) for k, (r, o) in enumerate(zip((r1, r2), objs))]
    q = (f"For {p}, give {REL[r1][3].format(x='them')[4:].split(' of ')[0]} and {REL[r2][3].format(x='them')[4:].split(' of ')[0]} in that order. "
         "Reply as `Final answer: <first>; <second>`, writing Unknown for a part the knowledge base does not give.")
    return ctx.task(i, q, "; ".join("Unknown" if x is None else str(x) for x in parts), "string", kb=facts,
                    check={"kind": "parts", "parts": parts}, meta={"subject": p, "rels": [r1, r2]})


def v_k12(t):
    m, g = t["meta"], parse_facts(t["_kb"])
    if m["mode"] == "absent":
        return [] if (m["rel"], m["subject"]) not in g and t["answer"] == "unknown" else [f"{t['id']}: answer is not absent"]
    objs = g.get((m["rel"], m["subject"]), [])
    return [] if objs == [t["answer"]] and (m["rel"], m["twin"]) in g else [f"{t['id']}: twin setup wrong"]


@area("K12", 1, "Unanswerable and near-duplicate distractors", "ABS and EX", 20,
      "Items 1-10: the answer is absent from the store, gold is abstention (pilot abstain rule). Items 11-20: the store holds a look-alike entity with a different value; gold is the exact entity's value (EX with the twin's value as a listed distractor).",
      validate=v_k12, measures="Abstaining; ignoring near-identical names")
def k12(ctx, rng, i):
    if i < 10:
        p = ctx.person()
        rel = rng.choice(["employer", "home", "birth"])
        facts = [fact(r, ctx.person(), ent(ctx, REL[r][1], rng)) for r in ("employer", "home", "birth", rel)]
        facts.append(fact("mentor", p, ctx.person()))
        rng.shuffle(facts)
        return ctx.task(i, f"What is {REL[rel][3].format(x=p)}?", "unknown", "abstain", kb=facts,
                        meta={"mode": "absent", "rel": rel, "subject": p})
    p = ctx.person()
    twin = near_name(ctx, p, rng)
    rel = rng.choice(["employer", "home"])
    a, b = ent(ctx, REL[rel][1], rng), ent(ctx, REL[rel][1], rng)
    facts = [fact(rel, p, a), fact(rel, twin, b)]
    rng.shuffle(facts)
    return ctx.task(i, f"What is {REL[rel][3].format(x=p)}?", a, "string", kb=facts, distractors=[b],
                    meta={"mode": "twin", "rel": rel, "subject": p, "twin": twin})


@area("E01", 13, "Easy lookup cost", "EX + call cap", 20,
      "K01-style single-hop lookups. Correct only if the strict answer scorer passes AND the run used at most 2 tool calls (per-item cap, owner-approved default Q3); calls, tokens and time are reported by the runner.",
      validate=v_chain, measures="Calls and tokens on trivial lookups")
def e01(ctx, rng, i):
    return _chain_task(ctx, rng, i, 1, scoring="answer+ext", max_calls=2)
