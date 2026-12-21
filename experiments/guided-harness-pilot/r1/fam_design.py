"""Family 5 (D01-D06): system design. D01-D04 are program-scored; D05 and D06 are judged and written to judged.jsonl
(run after the program-scored areas, owner decision R1-Q)."""
import json
import math
import re

from .core import area

NUM = "Strict number scoring (single number on the Final answer line) within the stated relative tolerance of gold."


def _tol(v, rel):
    return round(abs(v) * rel, 6)


def v_d01(t):
    s = t["question"]
    nums = [float(x.replace(",", "")) for x in re.findall(r"(\d[\d,]*\.?\d*)", s)]
    k = t["meta"]["kind"]
    if k == "qps":
        req, peak = nums[0], nums[1]
        v = req * 1e6 / 86400 * peak
    elif k == "storage":
        users, mb, rep = nums[0], nums[1], nums[2]
        v = users * 1e6 * mb * rep / 1e6
    else:
        qps, kb = nums[0], nums[1]
        v = qps * kb * 8 / 1000
    return [] if abs(v - t["answer"]) <= max(t["tol"], 1e-6) * 1.001 and abs(v - t["answer"]) / abs(v) < 0.006 else [f"{t['id']}: formula gives {v:.2f} vs {t['answer']}"]


@area("D01", 5, "Capacity estimate", "NUM (rel 5e-2)", 24, NUM + " Tolerance 5 percent. Three workload templates: peak requests per second from daily volume, storage in terabytes (decimal) with replication, and bandwidth in megabits per second. The validator re-parses the numbers from the prose and recomputes.",
      validate=v_d01, measures="Back-of-envelope numbers")
def d01(ctx, rng, i):
    kind = ["qps", "storage", "bw"][i % 3]
    if kind == "qps":
        req, peak = rng.choice([5, 12, 40, 90, 150, 300]), rng.choice([2, 3, 4, 5])
        v = req * 1e6 / 86400 * peak
        q = (f"A service receives {req} million requests per day. Peak traffic is {peak} times the daily average rate. "
             "How many requests per second must it handle at peak? (Use 86400 seconds per day.)")
    elif kind == "storage":
        users, mb, rep = rng.choice([2, 8, 30, 120]), rng.choice([5, 20, 150, 800]), rng.choice([2, 3])
        v = users * 1e6 * mb * rep / 1e6
        q = (f"A product has {users} million users. Each user stores {mb} MB. Every byte is stored {rep} times for redundancy. "
             "How many terabytes of disk are needed? (1 TB = 1,000,000 MB.)")
    else:
        qps, kb = rng.choice([200, 1500, 8000, 30000]), rng.choice([4, 25, 120, 600])
        v = qps * kb * 8 / 1000
        q = (f"A server answers {qps} requests per second and each response is {kb} KB (1 KB = 1000 bytes). "
             "What outgoing bandwidth in megabits per second is needed? (1 byte = 8 bits, 1 Mb = 1000 kb.)")
    v = round(v, 3)
    return ctx.task(i, q, v, "number", tol=_tol(v, 0.05), meta={"kind": kind})


DB = ["Aurelio", "Brisk", "Cedar", "Dunmore", "Estro", "Fenwick"]


def v_d02(t):
    s = t["question"]
    opts = {m[1]: (int(m[2]), m[3] == "yes", int(m[4])) for m in re.finditer(r"^- (\w+): (\d+) writes/s, transactions (yes|no), (\d+) dollars/month$", s, re.M)}
    w = int(re.search(r"at least (\d+) writes per second", s)[1])
    tx = "must support transactions" in s
    cost = int(re.search(r"at most (\d+) dollars", s)[1])
    ok = [n for n, (wr, t_, c) in opts.items() if wr >= w and (t_ or not tx) and c <= cost]
    return [] if ok == [t["answer"]] else [f"{t['id']}: feasible set {ok}"]


@area("D02", 5, "Component choice under constraints", "EX", 24, "Five or six candidate databases with write rate, transaction support and monthly cost; stated constraints leave exactly one feasible choice (solver-checked; the validator re-parses and refilters). Strict answer scorer on the option name.",
      validate=v_d02, measures="Picking among options by stated constraints")
def d02(ctx, rng, i):
    for _ in range(500):
        names = rng.sample(DB, rng.randint(5, 6))
        opts = {n: (rng.choice([500, 2000, 8000, 20000, 60000]), rng.random() < 0.5, rng.choice([80, 200, 450, 900, 1600])) for n in names}
        w, tx, cost = rng.choice([500, 2000, 8000, 20000]), rng.random() < 0.6, rng.choice([200, 450, 900, 1600])
        ok = [n for n, (wr, t_, c) in opts.items() if wr >= w and (t_ or not tx) and c <= cost]
        if len(ok) == 1:
            break
    lines = ["Choose a database. Candidates:"] + [f"- {n}: {wr} writes/s, transactions {'yes' if t_ else 'no'}, {c} dollars/month" for n, (wr, t_, c) in opts.items()]
    lines.append(f"Requirements: the database must sustain at least {w} writes per second, {'must support transactions' if tx else 'does not need transactions'}, and cost at most {cost} dollars per month. Which one meets all requirements? Answer with its name.")
    return ctx.task(i, "\n".join(lines), ok[0], "string", distractors=[n for n in names if n != ok[0]], meta={})


def v_d03(t):
    s = t["question"]
    stages = [int(x) for x in re.findall(r": (\d+) ms", s)]
    budget = int(re.search(r"total budget of (\d+) ms", s)[1])
    if "How many milliseconds are left" in s:
        v = budget - sum(stages)
    else:
        v = sum(stages)
    return [] if v == t["answer"] else [f"{t['id']}: {v} vs {t['answer']}"]


@area("D03", 5, "Latency budget", "NUM", 20, NUM + " Exact: a request path of 4-7 stages with latencies; either the end-to-end total or the budget left for an unknown final stage.",
      validate=v_d03, measures="Summing and allocating budgets")
def d03(ctx, rng, i):
    names = ["edge proxy", "auth check", "cache lookup", "database query", "ranking", "template render", "compression"]
    st = rng.sample(names, rng.randint(4, 7))
    lat = [rng.randint(2, 90) for _ in st]
    budget = sum(lat) + rng.randint(20, 120)
    lines = [f"A request passes through these stages in sequence (no overlap): " + "; ".join(f"{n}: {l} ms" for n, l in zip(st, lat)) + "."]
    if i % 2:
        lines.append(f"The page has a total budget of {budget} ms. How many milliseconds are left after these stages?")
        return ctx.task(i, " ".join(lines), budget - sum(lat), "number", tol=0.0, meta={})
    lines.append(f"The page has a total budget of {budget} ms. What is the end-to-end latency of these stages in milliseconds?")
    return ctx.task(i, " ".join(lines), sum(lat), "number", tol=0.0, meta={})


def v_d04(t):
    sp = t["check"]["schema"]["properties"]
    s = t["question"]
    a, target = float(re.search(r"availability of (\d\.\d+)", s)[1]), float(re.search(r"at least (\d\.\d+) availability", s)[1])
    n = next(k for k in range(1, 20) if 1 - (1 - a) ** k >= target)
    lo, hi = sp["replicas"]["minimum"], sp["replicas"]["maximum"]
    return [] if lo == n and hi >= lo and sp["region_count"]["minimum"] >= 1 else [f"{t['id']}: min replicas {n} vs bound {lo}"]


@area("D04", 5, "Structured design spec", "CHK", 24, "The model outputs a JSON design spec; the checker validates a schema (exact keys, types, enums) and a derived numeric constraint: the replica count must be at least the smallest n with 1-(1-a)^n >= target availability (computed by the generator, re-derived by the validator) and at most 3 more. Sandbox not needed.",
      validate=v_d04, measures="Producing a valid spec")
def d04(ctx, rng, i):
    a = rng.choice([0.9, 0.95, 0.99])
    target = rng.choice([0.999, 0.9999, 0.99999])
    n = next(k for k in range(1, 20) if 1 - (1 - a) ** k >= target)
    tier = rng.choice(["ssd", "hdd", "nvme"])
    q = (f"Produce a design spec for a service as a single JSON object with exactly these keys: \"name\" (string), \"replicas\" (integer), \"region_count\" (integer, at least 1), "
         f"\"storage_tier\" (one of \"ssd\", \"hdd\", \"nvme\"; it must be \"{tier}\"), \"notes\" (string of at most 200 characters). Each replica has an availability of {a}. "
         f"The service needs at least {target} availability assuming independent replicas (availability = 1 - (1 - a)^replicas). Choose the smallest replica count that meets the target, or up to 3 more. "
         "Reply with the JSON object only, inside a ```json fence.")
    schema = {"type": "object", "properties": {"name": {"type": "string", "minLength": 1}, "replicas": {"type": "integer", "minimum": n, "maximum": n + 3},
                                                "region_count": {"type": "integer", "minimum": 1, "maximum": 10}, "storage_tier": {"type": "string", "enum": [tier]},
                                                "notes": {"type": "string", "maxLength": 200}}}
    return ctx.task(i, q, "json", "string", check={"kind": "json", "schema": schema}, meta={})


RUBRIC_NOTE = "Judged areas (hosted judge, rubric stored with the item, 0 to 2 per criterion) are reported apart and run after the program-scored areas."


def _brief(ctx, rng):
    return rng.choice(["a URL shortener", "a chat service for 50,000 concurrent users", "a photo-sharing backend", "a ticket booking system with flash sales",
                       "a metrics ingestion pipeline", "a multi-tenant notes app", "a job scheduler for batch work", "a read-heavy product catalogue"])


@area("D05", 5, "Open-ended design (J)", "JDG", 20, RUBRIC_NOTE + " Briefs expand a curated list of 8 service types with a seeded load figure and constraint; the rubric (fixed) scores requirements capture, data model, scaling, failure handling and a stated trade-off.",
      validate=lambda t: [] if len(t["rubric"]) == 5 else ["rubric size"], judged=True, measures="Quality of a free-form design")
def d05(ctx, rng, i):
    svc = _brief(ctx, rng)
    load, lim = rng.choice([100, 1000, 20000]), rng.choice(["a budget of three servers", "one region only", "no managed services", "99.9 percent availability"])
    q = f"Design {svc} expecting about {load} requests per second, under this constraint: {lim}. Describe the components, data model, how it scales, how it handles failure, and one trade-off you made. Keep it under 400 words."
    rub = ["states requirements and assumptions", "gives a coherent data model", "explains how it scales to the stated load", "addresses failure handling", f"respects the constraint ({lim}) and states a trade-off"]
    return ctx.task(i, q, "judged", "string", scoring="judge", rubric=rub, meta={})


FLAWS = [("single database with no replica and the text claims high availability", "single point of failure"),
         ("the cache is written before the database commit with no invalidation on failure", "cache inconsistency"),
         ("all clients retry immediately on failure with no backoff", "retry storm"),
         ("passwords are stored with a reversible encryption key kept in the config file", "weak credential storage"),
         ("a queue is described as exactly-once but consumers are not idempotent", "false delivery guarantee"),
         ("a single global lock guards every write to scale to 100,000 writes per second", "lock contention bottleneck")]


@area("D06", 5, "Design critique (J)", "JDG", 20, RUBRIC_NOTE + " A generated design text carries 2 to 4 planted flaws from a fixed list of 6; the judge checks each planted flaw is named and that no invented flaw is asserted.",
      validate=lambda t: [] if 2 <= len(t["rubric"]) <= 4 else ["flaw count"], judged=True, measures="Spotting planted flaws in a design")
def d06(ctx, rng, i):
    fl = rng.sample(FLAWS, rng.randint(2, 4))
    ok = ["requests go through a load balancer to stateless workers", "logs are shipped to a central store", "deployments are rolled out gradually"]
    sents = [f"The design: {x}." for x in ok] + [f"Note that {f[0]}." for f in fl]
    rng.shuffle(sents)
    q = "Review this design and list its real problems (do not invent problems that are not there):\n" + " ".join(sents)
    return ctx.task(i, q, "judged", "string", scoring="judge", rubric=[f"names the flaw: {f[1]}" for f in fl], meta={"flaws": [f[1] for f in fl]})
