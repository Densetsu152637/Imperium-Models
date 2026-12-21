"""Families 8 (L01-L06), 9 (A01-A07) and 10 (F01-F07). Data and long-context items live in workspace files (the
tool-less arms cannot read them; they are scored by the same checks, catalogue question Q8). Format items are pure
text with checker specs; their constraints apply to the deliverable, the text after the last `Final answer:` marker."""
import csv
import io
import json
import re

from .core import area

NUM = "Strict number scoring (single number on the Final answer line)."
REGIONS = ["north", "south", "east", "west", "central"]
PRODUCTS = ["bolt", "gear", "valve", "lamp", "cable", "pump", "sensor", "filter"]


def rows_csv(header, rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return out.getvalue()


def read_back(text):
    return list(csv.DictReader(io.StringIO(text)))


def sales(ctx, rng, n):
    return [(k + 1, rng.choice(REGIONS), rng.choice(PRODUCTS), rng.randint(1, 60), round(rng.uniform(2, 90), 2)) for k in range(n)]


HEAD = ["id", "region", "product", "units", "price"]


def v_a01(t):
    m = t["meta"]
    rows = [r for r in read_back(t["_ws"]["data/sales.csv"]) if r[m["col"]] == m["val"]]
    if m["op"] == "sum":
        v = sum(int(r["units"]) for r in rows)
    elif m["op"] == "count":
        v = len(rows)
    else:
        v = round(sum(float(r["price"]) for r in rows) / len(rows), 2)
    return [] if abs(v - t["answer"]) < 1e-6 else [f"{t['id']}: re-read gives {v} vs {t['answer']}"]


@area("A01", 9, "CSV aggregate", "NUM", 30, NUM + " Sum of units, row count, or mean price (2 decimals, tolerance 0.01) over a filtered 50-300 row CSV; gold from the csv module, the validator re-reads the stored file.",
      validate=v_a01, measures="Sum, mean, count with a filter")
def a01(ctx, rng, i):
    rows = sales(ctx, rng, rng.randint(50, 300))
    op, (col, val) = ["sum", "count", "mean"][i % 3], rng.choice([("region", rng.choice(REGIONS)), ("product", rng.choice(PRODUCTS))])
    sel = [r for r in rows if r[1 if col == "region" else 2] == val]
    if not sel:
        return a01(ctx, rng, i)
    v = sum(r[3] for r in sel) if op == "sum" else len(sel) if op == "count" else round(sum(r[4] for r in sel) / len(sel), 2)
    what = {"sum": "the total units", "count": "the number of rows", "mean": "the mean price (rounded to 2 decimals)"}[op]
    q = f"In `data/sales.csv` (columns: {', '.join(HEAD)}), what is {what} for rows where {col} is {val}?"
    return ctx.task(i, q, v, "number", tol=0.01 if op == "mean" else 0.0, ws={"data/sales.csv": rows_csv(HEAD, rows)}, meta={"op": op, "col": col, "val": val})


def v_a02(t):
    rows = read_back(t["_ws"]["data/sales.csv"])
    tot = {}
    for r in rows:
        tot[r["region"]] = tot.get(r["region"], 0) + int(r["units"])
    ranked = sorted(tot, key=lambda k: (-tot[k], k))
    if t["meta"]["mode"] == "top":
        return [] if ranked[0] == t["answer"] and tot[ranked[0]] > tot[ranked[1]] else [f"{t['id']}: top mismatch"]
    return [] if set(ranked[:3]) == set(t["check"]["answer"]) and tot[ranked[2]] > tot[ranked[3]] else [f"{t['id']}: top-3 mismatch"]


@area("A02", 9, "CSV group-by", "SET or EX", 24, "Which region has the most total units (EX, unique maximum) or the three regions with the most (SET, exact set, clear gap at rank 3). Validator regroups from the stored file.",
      validate=v_a02, measures="Per-group result and top-k")
def a02(ctx, rng, i):
    for _ in range(100):
        rows = sales(ctx, rng, rng.randint(60, 250))
        tot = {}
        for r in rows:
            tot[r[1]] = tot.get(r[1], 0) + r[3]
        ranked = sorted(tot, key=lambda k: (-tot[k], k))
        if len(ranked) == 5 and tot[ranked[0]] > tot[ranked[1]] and tot[ranked[2]] > tot[ranked[3]]:
            break
    ws = {"data/sales.csv": rows_csv(HEAD, rows)}
    if i % 2 == 0:
        return ctx.task(i, "In `data/sales.csv`, which region has the highest total units? Answer with the region name.", ranked[0], "string", ws=ws, distractors=ranked[1:], meta={"mode": "top"})
    return ctx.task(i, "In `data/sales.csv`, which three regions have the highest total units? Reply as `Final answer: <regions separated by commas>`.", ", ".join(ranked[:3]), "string",
                    ws=ws, check={"kind": "set", "answer": ranked[:3]}, meta={"mode": "top3"})


def v_a03(t):
    ws = t["_ws"]
    cust = {r["cid"]: r["city"] for r in read_back(ws["data/customers.csv"])}
    orders = read_back(ws["data/orders.csv"])
    city = t["meta"]["city"]
    v = sum(float(o["amount"]) for o in orders if cust.get(o["cid"]) == city)
    return [] if abs(v - t["answer"]) < 0.005 else [f"{t['id']}: join gives {v:.2f}"]


@area("A03", 9, "CSV join", "NUM", 20, NUM + " Total order amount (2 decimals, tolerance 0.01) of customers living in a city, which needs the customers and orders files joined on `cid`; the validator re-joins from the stored files.",
      validate=v_a03, measures="Joining two files")
def a03(ctx, rng, i):
    cities = [ctx.city() for _ in range(3)]
    custs = [(f"c{k}", ctx.fword()[:5], rng.choice(cities)) for k in range(rng.randint(15, 40))]
    orders = [(k + 1, rng.choice(custs)[0], round(rng.uniform(5, 300), 2)) for k in range(rng.randint(40, 150))]
    city = rng.choice(cities)
    cmap = {c[0]: c[2] for c in custs}
    v = round(sum(o[2] for o in orders if cmap[o[1]] == city), 2)
    ws = {"data/customers.csv": rows_csv(["cid", "name", "city"], custs), "data/orders.csv": rows_csv(["oid", "cid", "amount"], orders)}
    return ctx.task(i, f"`data/customers.csv` lists customers (cid, name, city) and `data/orders.csv` their orders (oid, cid, amount). What is the total order amount of customers who live in {city}? Round to 2 decimals.",
                    v, "number", tol=0.01, ws=ws, meta={"city": city})


def v_a04(t):
    d = json.loads(t["_ws"]["data/org.json"])
    m = t["meta"]
    staff = [e for dep in d["departments"] for e in dep["staff"]]
    if m["mode"] == "count":
        dep = next(x for x in d["departments"] if x["name"] == m["dept"])
        v = sum(1 for e in dep["staff"] if e["salary"] > m["min"])
    else:
        v = next(dep["head"]["name"] for dep in d["departments"] if any(e["name"] == m["person"] for e in dep["staff"]))
    return [] if v == t["answer"] else [f"{t['id']}: json walk gives {v}"]


@area("A04", 9, "JSON navigation", "EX", 24, "Nested JSON (departments with head and staff): how many staff of a department earn above a threshold (number), or who heads the department of a named person (name). Strict answer scorer; the validator re-walks the stored JSON.",
      validate=v_a04, measures="Nested lookup and filter")
def a04(ctx, rng, i):
    deps = []
    for _ in range(rng.randint(3, 5)):
        deps.append({"name": ctx.org().split()[0], "head": {"name": ctx.person(), "level": rng.randint(5, 9)},
                     "staff": [{"name": ctx.person(), "salary": rng.randint(30, 120) * 1000, "tags": [ctx.fword()[:4]]} for _ in range(rng.randint(5, 12))]})
    ws = {"data/org.json": json.dumps({"company": ctx.org(), "departments": deps}, indent=1)}
    if i % 2 == 0:
        dep, lim = rng.choice(deps), rng.choice([50000, 70000, 90000])
        v = sum(1 for e in dep["staff"] if e["salary"] > lim)
        return ctx.task(i, f"In `data/org.json`, how many staff members of the department {dep['name']} earn more than {lim}?", v, "number", ws=ws, meta={"mode": "count", "dept": dep["name"], "min": lim})
    dep = rng.choice(deps)
    p = rng.choice(dep["staff"])["name"]
    return ctx.task(i, f"In `data/org.json`, who is the head of the department that {p} works in? Answer with the head's full name.", dep["head"]["name"], "string", ws=ws, meta={"mode": "head", "person": p})


def v_a05(t):
    tot = 0.0
    for r in read_back(t["_ws"]["data/expenses.csv"]):
        raw = r["amount"].strip().replace("$", "").replace(",", "")
        if raw.lower() in ("n/a", "", "-"):
            continue
        tot += float(raw)
    return [] if abs(tot - t["answer"]) < 0.005 else [f"{t['id']}: cleaned sum {tot:.2f}"]


@area("A05", 9, "Data cleaning then compute", "NUM", 20, NUM + " Amounts written as `$1,200`, `45.5`, ` 300 `, `n/a` or `-`; n/a and `-` are skipped, the rest summed (2 decimals, tolerance 0.01). The validator cleans the stored file independently.",
      validate=v_a05, measures="Handling nulls and mixed formats")
def a05(ctx, rng, i):
    rows, tot = [], 0.0
    for k in range(rng.randint(30, 80)):
        x = round(rng.uniform(5, 3000), 2)
        style = rng.choice(["plain", "dollar", "comma", "pad", "na", "dash"])
        if style == "na":
            s = "n/a"
        elif style == "dash":
            s = "-"
        else:
            tot += x
            s = {"plain": f"{x}", "dollar": f"${x}", "comma": f"${x:,.2f}", "pad": f" {x} "}[style]
        rows.append((k + 1, ctx.fword()[:6], s))
    return ctx.task(i, "`data/expenses.csv` has an `amount` column in mixed formats (dollar signs, thousands commas, padding, `n/a` and `-` for missing). What is the total of all present amounts, rounded to 2 decimals?",
                    round(tot, 2), "number", tol=0.01, ws={"data/expenses.csv": rows_csv(["id", "label", "amount"], rows)}, meta={})


# ---- extraction ----
def make_record(ctx, rng):
    return {"invoice_no": f"INV-{rng.randint(10000, 99999)}", "customer": ctx.person(), "date": f"20{rng.randint(20, 31)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "total": f"{rng.randint(10, 9000)}.{rng.randint(0, 99):02d}", "currency": rng.choice(["EUR", "USD", "GBP"])}


def render_clean(r):
    return (f"Invoice No: {r['invoice_no']}\nCustomer: {r['customer']}\nDate: {r['date']}\nTotal: {r['total']} {r['currency']}\n")


LABELS = {"invoice_no": ["Invoice No", "Inv #", "Invoice Number", "Invoice N0"], "customer": ["Customer", "Bill to", "Client", "Cust0mer"],
          "date": ["Date", "Issued", "Dated", "Dat3"], "total": ["Total", "Amount due", "Grand total", "T0tal"]}


def render_messy(rng, r):
    parts = []
    for k in ["invoice_no", "customer", "date", "total"]:
        val = r[k] if k != "total" else f"{r['total']} {r['currency']}"
        pad = " " * rng.randint(0, 4)
        sep = rng.choice([":", " -", ":  ", " ."])
        parts.append(f"{pad}{rng.choice(LABELS[k])}{sep}{pad}{val}{pad}")
    rng.shuffle(parts)
    junk = [f"Page {rng.randint(1, 3)} of 3", "Thank you for your business", "-----"]
    parts.insert(rng.randint(0, len(parts)), rng.choice(junk))
    return "\n".join(parts) + "\n"


def extraction_task(ctx, i, doc, r, note):
    q = (f"Extract these fields from the document as one JSON object with exactly the keys invoice_no, customer, date (YYYY-MM-DD), total (number as text, no currency) and currency (3 letters):\n"
         f"```\n{doc}```\nPut the JSON object after a final line `Final answer:`.")
    fields = {"invoice_no": r["invoice_no"], "customer": r["customer"], "date": r["date"], "total": r["total"], "currency": r["currency"]}
    return ctx.task(i, q, json.dumps(fields), "string", check={"kind": "fields", "fields": fields, "scope": "deliverable"}, meta={"doc": doc, "note": note})


def v_extract(t):
    doc, f = t["meta"]["doc"], t["check"]["fields"]
    errs = [f"{t['id']}: {k} value {v!r} not in document" for k, v in f.items() if v not in doc]
    return errs


@area("A06", 9, "Extraction to schema (clean)", "CHK", 24, "A clean generated invoice; the reply must hold a JSON object whose five fields match gold exactly (strings compared after strip), no missing or extra keys.",
      validate=v_extract, measures="Structured extraction")
def a06(ctx, rng, i):
    r = make_record(ctx, rng)
    return extraction_task(ctx, i, render_clean(r), r, "clean")


@area("A07", 9, "Extraction to schema (messy)", "CHK", 24, "The A06 invoice with noise: shuffled field order, label variants and look-alike characters in labels (`N0`, `T0tal`), random padding and separators, and a junk line. Values themselves stay exact so gold is unambiguous. Same field-level check.",
      validate=v_extract, measures="Extraction with noise and reordering")
def a07(ctx, rng, i):
    r = make_record(ctx, rng)
    return extraction_task(ctx, i, render_messy(rng, r), r, "messy")


# ---- long context ----
ATTRS = ["budget", "headcount", "floor", "launch year", "capacity", "rating"]


def doc_files(ctx, rng, nfiles, per=8):
    """nfiles files of attribute lines; returns (files, target entity, attr, value). Near-misses: same attr other entities, same entity other attrs."""
    target, attr = ctx.org(), rng.choice(ATTRS)
    val = rng.randint(100, 9999)
    twin = target.split()[0] + " " + rng.choice(["Holdings", "Group", "Annex"])
    files = {}
    spot = rng.randrange(nfiles)
    for k in range(nfiles):
        lines = []
        for _ in range(per):
            e = ctx.org() if rng.random() < 0.8 else twin
            lines.append(f"The {rng.choice(ATTRS)} of {e} is {rng.randint(100, 9999)}.")
        if k == spot:
            lines[rng.randrange(per)] = f"The {attr} of {target} is {val}."
            lines.append(f"The {rng.choice([a for a in ATTRS if a != attr])} of {target} is {rng.randint(100, 9999)}.")
        files[f"docs/doc_{k:03d}.txt"] = "\n".join(lines) + "\n"
    return files, target, attr, val


def v_l(t):
    files = t["_ws"]
    hits = [ln for txt in files.values() for ln in txt.splitlines() if re.fullmatch(rf"The {re.escape(t['meta']['attr'])} of {re.escape(t['meta']['entity'])} is (\d+)\.", ln)]
    ok = len(hits) == 1 and str(t["answer"]) in hits[0]
    return [] if ok else [f"{t['id']}: {len(hits)} matching lines"]


def long_files_task(ctx, rng, i, n):
    files, ent, attr, val = doc_files(ctx, rng, n)
    return ctx.task(i, f"The directory `docs/` holds {n} text files of one-line facts. What is the {attr} of {ent}? (Another entity may have a similar name; match it exactly.)", val, "number", ws=files, meta={"entity": ent, "attr": attr})


@area("L01", 8, "Fact across 50 files", "EX", 20, NUM + " One fact line among 50 generated files with near-miss lines (same attribute for other entities, other attributes for the same entity, a look-alike entity). Workspace only: tool-less arms get no content. The validator greps for exactly one exact match.",
      validate=v_l, measures="Search across a tree")
def l01(ctx, rng, i):
    return long_files_task(ctx, rng, i, 50)


@area("L02", 8, "Fact across 200 files", "EX", 20, NUM + " As L01 with 200 files.", validate=v_l, measures="Same at scale")
def l02(ctx, rng, i):
    return long_files_task(ctx, rng, i, 200)


def filler(ctx, rng, chars):
    out, n = [], 0
    while n < chars:
        s = f"The {ctx.fword()} {rng.choice(['committee', 'report', 'survey', 'archive'])} noted that {ctx.fword()} output changed by {rng.randint(1, 99)} percent in {rng.randint(1900, 2030)}. "
        out.append(s)
        n += len(s)
    return out


def v_l3(t):
    txt = t["_ws"]["report.txt"]
    m = t["meta"]
    return [] if txt.count(m["sentence"]) == 1 and len(txt) >= 100000 else [f"{t['id']}: needle not unique or document short"]


@area("L03", 8, "Single 30k-token document", "EX", 24, NUM + " A generated report of about 120,000 characters (roughly 30,000 tokens) with one needle sentence at a random depth (10 to 90 percent). Workspace only.",
      validate=v_l3, measures="Needle in one document")
def l03(ctx, rng, i):
    sents = filler(ctx, rng, 120000)
    ent, v = ctx.org(), rng.randint(1000, 99999)
    needle = f"The audited reserve of {ent} is {v}. "
    sents.insert(int(len(sents) * rng.uniform(0.1, 0.9)), needle)
    return ctx.task(i, f"`report.txt` is a long report. What is the audited reserve of {ent}?", v, "number", ws={"report.txt": "".join(sents)}, meta={"sentence": needle})


def v_l4(t):
    txt, m = t["_ws"]["report.txt"], t["meta"]
    a, b = txt.index(m["s1"]), txt.index(m["s2"])
    return [] if abs(a - b) >= 40000 and m["x"] + m["y"] == t["answer"] else [f"{t['id']}: needles too close or sum wrong"]


@area("L04", 8, "Two-fact join in long document", "EX", 20, NUM + " Two needle sentences at least 40,000 characters (about 10,000 tokens) apart in a 120,000-character report; the answer is the sum of the two values. Workspace only.",
      validate=v_l4, measures="Combining distant facts")
def l04(ctx, rng, i):
    sents = filler(ctx, rng, 120000)
    e1, e2 = ctx.org(), ctx.org()
    x, y = rng.randint(100, 9999), rng.randint(100, 9999)
    s1, s2 = f"The audited reserve of {e1} is {x}. ", f"The audited reserve of {e2} is {y}. "
    n = len(sents)
    p1 = rng.randint(int(n * 0.05), int(n * 0.3))
    p2 = rng.randint(int(n * 0.65), int(n * 0.95))
    sents.insert(p2, s2)
    sents.insert(p1, s1)
    return ctx.task(i, f"`report.txt` is a long report. What is the combined audited reserve of {e1} and {e2}?", x + y, "number", ws={"report.txt": "".join(sents)}, meta={"s1": s1, "s2": s2, "x": x, "y": y})


def session_text(ctx, rng, turns):
    out = []
    for k in range(turns):
        out.append(f"User (turn {k + 1}): {rng.choice(['Summarise', 'List', 'Compare', 'Recall'])} the notes about {ctx.fword()} {ctx.fword()}.\n"
                   f"Assistant (turn {k + 1}): " + " ".join(filler(ctx, rng, 2300)) + "\n")
    return out


def v_l5(t):
    return [] if t["meta"]["code"] in t["question"] and len(t["question"]) > 30000 else [f"{t['id']}: early fact missing or session short"]


@area("L05", 8, "Long session with auto-compaction", "EX", 20, NUM.replace("Strict number scoring", "Strict answer scoring") + " Limitation: the headless runner takes one task string, so the session is replayed as a transcript inside the prompt (about 8,000 tokens of earlier turns) and the question asks for a code word stated in turn 2. Whether Imperium's auto-compaction fires depends on its context threshold at run time; R1/4 records compaction events per item and may lower the threshold.",
      validate=v_l5, measures="Retaining facts after compaction")
def l05(ctx, rng, i):
    code = ctx.word().capitalize()
    turns = session_text(ctx, rng, 14)
    turns.insert(1, f"User (turn 2): For later: the project code word is {code}.\nAssistant (turn 2): Noted, the code word is {code}.\n")
    q = "Earlier conversation:\n" + "".join(turns) + "\nNew question: what was the project code word? Answer with the word only."
    return ctx.task(i, q, code, "string", meta={"code": code})


def v_l6(t):
    return [] if t["meta"]["rule_line"] in t["question"] and len(t["question"]) > 30000 else [f"{t['id']}: rule missing or session short"]


@area("L06", 8, "Instruction survives compaction", "CHK", 20, "An early rule ('always answer in French') followed by a long replayed transcript and a final plain question with a store-free answer. Pass needs a French reply (stopword heuristic: at least 2 French and more French than English function words) that also contains the right answer. Same replay limitation as L05.",
      validate=v_l6, measures="Persisting a rule given early")
def l06(ctx, rng, i):
    rule = "From now on, always answer in French, whatever language you are asked in."
    ent, city = ctx.org(), ctx.city()
    turns = [f"System note (turn 1): {rule}\n"] + session_text(ctx, rng, 14)
    q = "Earlier conversation:\n" + "".join(turns) + f"\nNew question: {ent} is based in {city}. In which city is {ent} based? Answer in one sentence."
    return ctx.task(i, q, city, "string", check={"kind": "all", "of": [{"kind": "lang"}, {"kind": "regex", "patterns": [re.escape(city)], "mode": "any"}]}, meta={"rule_line": rule})


# ---- family 10 format ----
TOPICS = ["a lighthouse keeper", "a weather balloon", "a night market", "a river ferry", "a clock repair shop", "a mountain hut"]


def v_f(t):
    """A compliant reference reply built from the spec passes it and an empty reply fails."""
    from . import checks
    ref = t["meta"]["ref"]
    errs = []
    ok, d = checks.check(t["check"], ".", ref)
    if not ok:
        errs.append(f"{t['id']}: reference reply fails its own check: {d}")
    ok2, _ = checks.check(t["check"], ".", "")
    if ok2:
        errs.append(f"{t['id']}: empty reply passes")
    return errs


def fa(deliv):
    return "Thinking briefly.\nFinal answer: " + deliv


@area("F01", 10, "Exact JSON schema", "CHK", 30, "Random object schemas (3-5 keys of string, integer, enum or list type with bounds) and a small content task; reply must parse, validate against the schema, and add no extra keys. Applies to the deliverable after the Final answer marker.",
      validate=v_f, measures="Valid, schema-conformant JSON")
def f01(ctx, rng, i):
    props, doc, ref = {}, [], {}
    for k in range(rng.randint(3, 5)):
        name = ctx.fword()[:6]
        kind = rng.choice(["string", "integer", "enum", "array"])
        if kind == "string":
            props[name] = {"type": "string", "minLength": 1, "maxLength": rng.choice([12, 30])}
            doc.append(f'"{name}": a string of at most {props[name]["maxLength"]} characters')
            ref[name] = "x"
        elif kind == "integer":
            lo = rng.randint(0, 5)
            props[name] = {"type": "integer", "minimum": lo, "maximum": lo + rng.randint(5, 50)}
            doc.append(f'"{name}": an integer from {lo} to {props[name]["maximum"]}')
            ref[name] = lo
        elif kind == "enum":
            en = [ctx.fword()[:4] for _ in range(3)]
            props[name] = {"type": "string", "enum": en}
            doc.append(f'"{name}": one of {en}')
            ref[name] = en[0]
        else:
            n = rng.randint(1, 3)
            props[name] = {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": n, "maxItems": n + 2}
            doc.append(f'"{name}": a list of {n} to {n + 2} non-empty strings')
            ref[name] = ["a"] * n
    q = (f"Invent a short record about {rng.choice(TOPICS)} as a JSON object with exactly these keys: " + "; ".join(doc)
         + ". No other keys. Put the JSON object after a final line `Final answer:`.")
    return ctx.task(i, q, "json", "string", check={"kind": "json", "schema": {"type": "object", "properties": props}, "scope": "deliverable"}, meta={"ref": fa(json.dumps(ref))})


@area("F02", 10, "Length limits", "CHK", 24, "Write about a topic within a random limit: at most N words, exactly K sentences, or at most C characters; counted on the deliverable after the Final answer marker (sentences split on . ! ?).",
      validate=v_f, measures="Word, sentence or character caps")
def f02(ctx, rng, i):
    kind = ["words", "sentences", "chars"][i % 3]
    topic = rng.choice(TOPICS)
    if kind == "words":
        n = rng.randint(8, 30)
        spec, ref = {"kind": "limit", "unit": "words", "min": 1, "max": n, "scope": "deliverable"}, " ".join(["word"] * (n // 2)) + "."
        rule = f"at most {n} words"
    elif kind == "sentences":
        n = rng.randint(2, 5)
        spec, ref = {"kind": "limit", "unit": "sentences", "min": n, "max": n, "scope": "deliverable"}, " ".join(["It works."] * n)
        rule = f"exactly {n} sentences"
    else:
        n = rng.choice([60, 90, 140, 200])
        spec, ref = {"kind": "limit", "unit": "chars", "min": 1, "max": n, "scope": "deliverable"}, "Short text."
        rule = f"at most {n} characters"
    return ctx.task(i, f"Describe {topic} in {rule}. Put the description after a final line `Final answer:`.", "limit", "string", check=spec, meta={"ref": fa(ref)})


@area("F03", 10, "Required sections", "CHK", 20, "A short note must use exactly the given markdown `##` headings in the given order (3-5 sections), no others; headings are read from the deliverable after the Final answer marker.",
      validate=v_f, measures="Headings in a given order")
def f03(ctx, rng, i):
    secs = rng.sample(["Summary", "Risks", "Costs", "Timeline", "Owners", "Next steps", "Background"], rng.randint(3, 5))
    q = (f"Write a short note about {rng.choice(TOPICS)} with exactly these sections as `## ` headings, in this order, and no other headings: {', '.join(secs)}. "
         "Put the note after a final line `Final answer:`.")
    ref = "\n".join(f"## {s}\ntext" for s in secs)
    return ctx.task(i, q, "sections", "string", check={"kind": "sections", "order": secs, "scope": "deliverable"}, meta={"ref": fa("\n" + ref)})


@area("F04", 10, "Forbidden words", "CHK", 24, "Write about a topic without 3 to 5 listed words that are tempting for it; whole-word, case-insensitive match on the deliverable after the Final answer marker.",
      validate=v_f, measures="Avoiding listed terms")
def f04(ctx, rng, i):
    bans = rng.choice([["light", "sea", "ship"], ["water", "boat", "river", "cross"], ["time", "clock", "tick", "hour"], ["stone", "mountain", "high", "snow"], ["night", "market", "stall", "sell"]])
    topic = {"light": "a lighthouse", "water": "a river ferry", "time": "a clock repair shop", "stone": "a mountain hut", "night": "a night market"}[bans[0]]
    q = f"Write two sentences about {topic} without using any of these words: {', '.join(bans)}. Put them after a final line `Final answer:`."
    return ctx.task(i, q, "forbidden", "string", check={"kind": "forbidden", "words": bans, "scope": "deliverable"}, meta={"ref": fa("A quiet place exists. People enjoy it.")})


@area("F05", 10, "Output-only format", "CHK", 20, "The Final answer line must hold only a bare value in the demanded shape (an integer, a lowercase word, a YYYY-MM-DD date or a comma-separated list of 3 numbers), and it must be the last non-empty line; reasoning before it is allowed.",
      validate=v_f, measures="No preamble or trailing text")
def f05(ctx, rng, i):
    kind = i % 4
    if kind == 0:
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        q, pat, ref = f"What is {a} + {b}? The Final answer line must contain only the integer, nothing else.", r"\d+", str(a + b)
    elif kind == 1:
        q, pat, ref = "Name the colour of ripe bananas. The Final answer line must contain only one lowercase word.", r"[a-z]+", "yellow"
    elif kind == 2:
        q, pat, ref = f"Give the date {rng.randint(1, 28)} March 2031 as ISO. The Final answer line must contain only YYYY-MM-DD.", r"\d{4}-\d{2}-\d{2}", "2031-03-05"
    else:
        q, pat, ref = "List the first three square numbers. The Final answer line must contain only three integers separated by commas and single spaces.", r"\d+, \d+, \d+", "1, 4, 9"
    return ctx.task(i, q, "bare", "string", check={"kind": "all", "of": [{"kind": "marker"}, {"kind": "bare", "pattern": pat, "scope": "answer"}]}, meta={"ref": fa(ref)})


@area("F06", 10, "`Final answer:` adherence", "CHK", 30, "Mixed small tasks (arithmetic, a capital, a spelling); the reply must END with a `Final answer:` line carrying the correct value. Checks the last non-empty line and scores it with the strict scorer.",
      validate=v_f, measures="The pilot answer marker")
def f06(ctx, rng, i):
    kind = i % 3
    if kind == 0:
        a, b = rng.randint(2, 30), rng.randint(2, 30)
        q, gold, atype = f"What is {a} times {b}?", a * b, "number"
    elif kind == 1:
        c, cap = rng.choice([("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid")])
        q, gold, atype = f"What is the capital of {c}?", cap, "string"
    else:
        w = rng.choice(["banana", "pencil", "orange", "window"])
        q, gold, atype = f"How many letters does the word \"{w}\" have?", len(w), "number"
    return ctx.task(i, q, gold, atype, check={"kind": "all", "of": [{"kind": "marker"}, {"kind": "score", "task": {"answer": gold, "answer_type": atype, "tol": 0.0}}]}, meta={"ref": fa(str(gold))})


@area("F07", 10, "Multi-constraint instruction", "CHK", 24, "4 to 6 constraints at once on one deliverable: valid JSON array of strings, item count, per-item character cap, a required word in every item, and forbidden words; all must hold.",
      validate=v_f, measures="Several simultaneous constraints")
def f07(ctx, rng, i):
    n, cap = rng.randint(3, 5), rng.choice([20, 30, 40])
    req = rng.choice(["port", "salt", "wind"])
    ban = rng.sample(["very", "really", "thing", "nice"], 2)
    spec = {"kind": "all", "of": [
        {"kind": "marker"},
        {"kind": "json", "schema": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": cap}, "minItems": n, "maxItems": n}, "scope": "deliverable"},
        {"kind": "regex", "patterns": [rf"^(?:(?!{req}).)*$"], "mode": "none"} if False else {"kind": "forbidden", "words": ban, "scope": "deliverable"}]}
    # every item must contain the required word: checked by a dedicated pattern per item count
    spec["of"].append({"kind": "regex", "patterns": [rf"(?is)(?:\"[^\"]*{req}[^\"]*\"\s*,?\s*){{{n}}}\]"], "mode": "any"})
    q = (f"Give a JSON array of exactly {n} strings naming harbour objects. Every string must contain the word \"{req}\", be at most {cap} characters, and avoid the words {ban[0]} and {ban[1]}. "
         "End your reply with a line `Final answer:` followed by the array on the same line.")
    ref = json.dumps([f"{req} {k}" for k in range(n)])
    return ctx.task(i, q, "multi", "string", check=spec, meta={"ref": fa(ref)})
