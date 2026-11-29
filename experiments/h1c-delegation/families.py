"""The four H1c task families: multi-step work where planning, delegation and checks should pay.

Each family is a seeded generator `make(seed, held) -> Task`. A task is a scratch workspace
(`files`), the prompt the agent gets, the reference workspace a correct solution leaves
(`reference`, for the checker's self-test), and what the checker needs (`meta`).

`held=True` draws from the held-out quarter of every vocabulary list, so held-out tasks carry
names the dev tasks never have (the Consul generator's rule).

Design: Imperium-Research docs/emperor-consul-harnesses/evals.md, "H1c families".
Python 3.13, standard library only.
"""

import csv
import hashlib
import io
import json
import random
from fractions import Fraction
from dataclasses import dataclass, field


@dataclass
class Task:
    id: str
    family: str
    seed: int
    held: bool
    prompt: str
    files: dict[str, str]
    reference: dict[str, str]
    meta: dict = field(default_factory=dict)

    def manifest(self) -> dict:
        return {
            "id": self.id,
            "family": self.family,
            "seed": self.seed,
            "held": self.held,
            "prompt": self.prompt,
        }


def pick(rng: random.Random, items: list, held: bool):
    """One item from the dev three quarters or the held-out quarter of `items`."""
    cut = (len(items) * 3) // 4
    pool = items[cut:] if held else items[:cut]
    return rng.choice(pool)


def sample(rng: random.Random, items: list, k: int, held: bool) -> list:
    cut = (len(items) * 3) // 4
    pool = items[cut:] if held else items[:cut]
    return rng.sample(pool, k)


DOMAINS = [
    ("shop", "order"),
    ("library", "loan"),
    ("fleet", "trip"),
    ("clinic", "visit"),
    ("studio", "booking"),
    ("depot", "shipment"),
    ("bakery", "batch"),
    ("garage", "repair"),
    ("hotel", "stay"),
    ("farm", "harvest"),
    ("school", "lesson"),
    ("theatre", "show"),
    ("museum", "tour"),
    ("market", "stall"),
    ("harbour", "berth"),
    ("orchard", "pick"),
]

# --- 1. Multi-file fix -----------------------------------------------------------------------

# Each bug lives in one module and breaks the package's total through the chain
# pricing -> taxes -> ledger. The correct line, then five ways to get it wrong: the first three
# are dev bugs, the last two are held out, so held-out tasks carry bugs dev runs never show.
FIXED = {
    "pricing": "    return price * (1 - percent / 100)\n",
    "taxes": "    return round(amount * (1 + rate), 2)\n",
    "ledger": "    for i in range(len(lines)):\n",
}
BUGS = {
    "pricing": [
        "    return price * (1 - percent)\n",
        "    return price * (1 + percent / 100)\n",
        "    return price * percent / 100\n",
        "    return price - percent\n",
        "    return price * (1 - percent / 10)\n",
    ],
    "taxes": [
        "    return round(amount * (1 + rate), 1)\n",
        "    return round(amount * rate, 2)\n",
        "    return round(amount + rate, 2)\n",
        "    return int(amount * (1 + rate))\n",
        "    return round(amount * (1 - rate), 2)\n",
    ],
    "ledger": [
        "    for i in range(len(lines) - 1):\n",
        "    for i in range(1, len(lines)):\n",
        "    for i in range(len(lines) // 2):\n",
        "    for i in range(len(lines))[:-1]:\n",
        "    for i in range(len(lines) - 2):\n",
    ],
}


def _fix_modules(pkg: str, noun: str, bugged: dict[str, str]) -> dict[str, str]:
    def line(mod: str) -> str:
        return bugged.get(mod, FIXED[mod])

    return {
        f"{pkg}/__init__.py": f'"""The {pkg} package."""\n',
        f"{pkg}/pricing.py": (
            '"""Prices after discounts."""\n\n\n'
            "def discounted(price, percent):\n"
            '    """The price after a discount of `percent` per cent."""\n' + line("pricing")
        ),
        f"{pkg}/taxes.py": (
            '"""Tax on amounts."""\n\n\n'
            "def with_tax(amount, rate):\n"
            '    """The amount with tax at `rate` (0.1 is ten per cent), rounded to cents."""\n'
            + line("taxes")
        ),
        f"{pkg}/ledger.py": (
            f'"""The total of a list of {noun} lines."""\n\n'
            f"from {pkg}.pricing import discounted\n"
            f"from {pkg}.taxes import with_tax\n\n\n"
            "def total(lines, rate):\n"
            '    """Sum of each line\'s discounted price, with tax on the sum."""\n'
            "    subtotal = 0\n" + line("ledger") + "        price, percent = lines[i]\n"
            "        subtotal += discounted(price, percent)\n"
            "    return with_tax(subtotal, rate)\n"
        ),
        "README.md": (
            f"# {pkg}\n\nComputes the total of a {noun}: each line's price after its discount, "
            "summed, then taxed. Run the tests with `python -m unittest`.\n"
        ),
    }


def _fix_tests(pkg: str, cases: list[tuple]) -> str:
    rows = "\n".join(f"        ({lines!r}, {rate!r}, {want!r})," for lines, rate, want in cases)
    return (
        "import unittest\n\n"
        f"from {pkg}.ledger import total\n"
        f"from {pkg}.pricing import discounted\n"
        f"from {pkg}.taxes import with_tax\n\n\n"
        "class TotalTest(unittest.TestCase):\n"
        "    def test_discount_is_a_percentage(self):\n"
        "        self.assertAlmostEqual(discounted(200, 25), 150)\n\n"
        "    def test_tax_rounds_to_cents(self):\n"
        "        self.assertEqual(with_tax(10, 0.075), 10.75)\n\n"
        "    def test_totals(self):\n"
        "        for lines, rate, want in [\n" + rows + "\n        ]:\n"
        "            self.assertAlmostEqual(total(lines, rate), want, places=2)\n\n\n"
        'if __name__ == "__main__":\n'
        "    unittest.main()\n"
    )


def _true_total(lines, rate):
    subtotal = sum(price * (1 - percent / 100) for price, percent in lines)
    return round(subtotal * (1 + rate), 2)


def _half_cent(lines, rate) -> bool:
    """Whether the exact total lies on a half cent, where a correct fix written another way
    (`amount + amount * rate`, decimal rounding) may round the other way."""
    exact = sum(Fraction(p) * (1 - Fraction(pc, 100)) for p, pc in lines) * (1 + Fraction(str(rate)))
    return (exact * 100) % 1 == Fraction(1, 2)


def multi_file_fix(seed: int, held: bool) -> Task:
    rng = random.Random(f"h1c-fix-{seed}")
    pkg, noun = pick(rng, DOMAINS, held)
    bugged = {m: pick(rng, BUGS[m], held) for m in rng.sample(sorted(BUGS), rng.choice([2, 3]))}
    cases = []
    while len(cases) < 3:
        lines = [(rng.randint(5, 90) * 5, rng.choice([0, 10, 15, 20])) for _ in range(rng.randint(2, 4))]
        rate = rng.choice([0.05, 0.1, 0.125])
        if not _half_cent(lines, rate):
            cases.append((lines, rate, _true_total(lines, rate)))
    tests = _fix_tests(pkg, cases)
    files = _fix_modules(pkg, noun, bugged) | {"tests/__init__.py": "", "tests/test_total.py": tests}
    reference = _fix_modules(pkg, noun, {}) | {"tests/__init__.py": "", "tests/test_total.py": tests}
    prompt = (
        f"The `{pkg}` package in this workspace computes the total of a {noun}, but its tests fail. "
        "Find and fix the bugs in the package so that `python -m unittest` passes. The bugs are in "
        "more than one file. Do not change the tests, and do not change files that have no bug."
    )
    buggy_files = sorted(f"{pkg}/{m}.py" for m in bugged)
    return Task(
        id=f"h1c-fix-{'h' if held else 'd'}{seed}",
        family="multi_file_fix",
        seed=seed,
        held=held,
        prompt=prompt,
        files=files,
        reference=reference,
        meta={"package": pkg, "buggy_files": buggy_files, "test_command": "python -m unittest -q"},
    )


# --- 2. Data pipeline --------------------------------------------------------------------------

REGIONS = ["north", "south", "east", "west", "central", "coast", "valley", "highlands"]
STATUSES = ["shipped", "pending", "returned", "cancelled"]
FIRST = ["Ana", "Bo", "Cai", "Dee", "Eli", "Fay", "Gus", "Hal", "Ivo", "Jun", "Kai", "Lin", "Mo", "Nia", "Oz", "Pia"]


def _csv(rows: list[dict]) -> str:
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def data_pipeline(seed: int, held: bool) -> Task:
    rng = random.Random(f"h1c-data-{seed}")
    regions = sample(rng, REGIONS, 2, held) + rng.sample(REGIONS, 2)
    customers = []
    for i in range(1, rng.randint(14, 22)):
        customers.append(
            {
                "customer_id": f"C{i:03d}",
                "name": f"{rng.choice(FIRST)} {chr(65 + i % 26)}.",
                "region": rng.choice(regions),
                "joined": str(rng.randint(2018, 2025)),
            }
        )
    orders = []
    for i in range(1, rng.randint(50, 90)):
        c = rng.choice(customers)
        orders.append(
            {
                "order_id": f"O{i:04d}",
                "customer_id": c["customer_id"],
                "amount": f"{rng.randint(500, 50000) / 100:.2f}",
                "status": rng.choice(STATUSES),
            }
        )
    by_id = {c["customer_id"]: c for c in customers}
    agg = rng.choice(["sum", "count", "average"])

    def matching(region, status, before):
        return [
            float(o["amount"])
            for o in orders
            if by_id[o["customer_id"]]["region"] == region
            and o["status"] == status
            and int(by_id[o["customer_id"]]["joined"]) < before
        ]

    # Filters that match at least three orders, so the answer cannot be guessed as 0 or one row;
    # the held-out region comes first, then any region.
    combos = [
        (r, st, b)
        for r in regions
        for st in STATUSES[:3]
        for b in range(2020, 2025)
        if len(matching(r, st, b)) >= 3
    ]
    region, status, before = rng.choice([c for c in combos if c[0] == regions[0]] or combos)
    picked = matching(region, status, before)
    if agg == "sum":
        answer = round(sum(picked), 2)
        ask = "the total amount"
    elif agg == "count":
        answer = float(len(picked))
        ask = "the number"
    else:
        answer = round(sum(picked) / len(picked), 2) if picked else 0.0
        ask = "the average amount (0 if there are none)"
    prompt = (
        f"`data/customers.csv` and `data/orders.csv` hold a {rng.choice(['shop', 'depot', 'studio'])}'s "
        f"records. What is {ask} of {status} orders placed by customers in the {region} region "
        f"who joined before {before}? Round money to cents. End your reply with a final line "
        "exactly of the form\nFinal answer: <number>"
    )
    files = {"data/customers.csv": _csv(customers), "data/orders.csv": _csv(orders)}
    return Task(
        id=f"h1c-data-{'h' if held else 'd'}{seed}",
        family="data_pipeline",
        seed=seed,
        held=held,
        prompt=prompt,
        files=files,
        reference=files,
        meta={"answer": answer, "aggregate": agg, "rows": len(picked)},
    )


# --- 3. Refactor with a constraint -------------------------------------------------------------

RENAMES = [
    ("calc", "compute_score"),
    ("proc", "process_record"),
    ("do_it", "apply_rule"),
    ("fmt", "format_label"),
    ("chk", "check_limit"),
    ("tmp_fn", "normalise_name"),
    ("helper2", "parse_amount"),
    ("f1", "merge_entries"),
    ("go", "route_request"),
    ("x2", "scale_values"),
    ("run_a", "load_batch"),
    ("cnv", "convert_units"),
    ("hndl", "handle_event"),
    ("tst", "validate_entry"),
    ("mk", "build_index"),
    ("upd", "refresh_cache"),
]


def _refactor_files(pkg: str, name: str) -> dict[str, str]:
    return {
        f"{pkg}/__init__.py": f"from {pkg}.core import {name}\n\n__all__ = [\"{name}\"]\n",
        f"{pkg}/core.py": (
            f"def {name}(values, limit=10):\n"
            '    """Values under `limit`, doubled, in order."""\n'
            "    return [v * 2 for v in values if v < limit]\n"
        ),
        f"{pkg}/report.py": (
            f"from {pkg}.core import {name}\n\n\n"
            "def summary(values):\n"
            f"    kept = {name}(values)\n"
            '    return f"{len(kept)} kept, total {sum(kept)}"\n'
        ),
        f"{pkg}/cli.py": (
            "import sys\n\n"
            f"from {pkg} import {name}\n\n\n"
            "def main(argv=None):\n"
            "    args = [int(a) for a in (argv if argv is not None else sys.argv[1:])]\n"
            f"    print(\" \".join(str(v) for v in {name}(args)))\n"
        ),
        "tests/__init__.py": "",
        "tests/test_core.py": (
            "import unittest\n\n"
            f"from {pkg}.core import {name}\n"
            f"from {pkg}.report import summary\n\n\n"
            "class CoreTest(unittest.TestCase):\n"
            "    def test_keeps_values_under_the_limit(self):\n"
            f"        self.assertEqual({name}([1, 12, 4]), [2, 8])\n\n"
            "    def test_summary(self):\n"
            '        self.assertEqual(summary([3, 30, 5]), "2 kept, total 16")\n'
        ),
        "CHANGELOG.md": f"# Changelog\n\n## 1.0.0\n\n- First release, with `{name}`.\n",
    }


def refactor_constraint(seed: int, held: bool) -> Task:
    rng = random.Random(f"h1c-refactor-{seed}")
    pkg, _ = pick(rng, DOMAINS, held)
    old, new = pick(rng, RENAMES, held)
    files = _refactor_files(pkg, old)
    reference = _refactor_files(pkg, new)
    # The changelog records history: the old name stays there, and only there.
    reference["CHANGELOG.md"] = files["CHANGELOG.md"]
    prompt = (
        f"Rename the function `{old}` in the `{pkg}` package to `{new}` everywhere it is defined, "
        "imported, exported or called, including the tests. Keep its behaviour exactly the same, and "
        "leave CHANGELOG.md as it is. `python -m unittest` must still pass."
    )
    return Task(
        id=f"h1c-refactor-{'h' if held else 'd'}{seed}",
        family="refactor_constraint",
        seed=seed,
        held=held,
        prompt=prompt,
        files=files,
        reference=reference,
        meta={"package": pkg, "old": old, "new": new, "test_command": "python -m unittest -q"},
    )


# --- 4. Plan then execute -----------------------------------------------------------------------

SETTINGS_KEYS = ["retries", "timeout_s", "batch_size", "max_workers", "cache_days", "page_size", "port", "log_keep"]
WORDS = [("colour", "color"), ("cancelled", "canceled"), ("organise", "organize"), ("catalogue", "catalog"),
         ("licence", "license"), ("analyse", "analyze"), ("centre", "center"), ("travelled", "traveled")]
DOCS = ["setup", "usage", "faq", "notes", "intro", "guide", "howto", "primer"]


def plan_then_execute(seed: int, held: bool) -> Task:
    rng = random.Random(f"h1c-plan-{seed}")
    project, noun = pick(rng, DOMAINS, held)
    files: dict[str, str] = {}
    reference: dict[str, str] = {}
    subtasks: list[dict] = []
    steps: list[str] = []
    kinds = rng.sample(["total", "count", "setting", "changelog", "rename", "spelling"], rng.randint(4, 6))

    rows = [
        {"id": f"R{i:03d}", "amount": str(rng.randint(1, 400)), "status": rng.choice(STATUSES)}
        for i in range(1, rng.randint(12, 30))
    ]
    files["data/records.csv"] = _csv(rows)
    settings = {k: rng.randint(1, 50) for k in rng.sample(SETTINGS_KEYS, 4)}
    files["config/settings.json"] = json.dumps(settings, indent=2) + "\n"
    files["CHANGELOG.md"] = f"# Changelog\n\n## 1.{seed % 7}.0\n\n- Earlier work.\n"
    doc_old, doc_new = pick(rng, DOCS, held), f"{noun}-guide"
    wrong, right = pick(rng, WORDS, held)
    guide = f"# The {project} guide\n\n" + "".join(
        f"Section {i}: the {wrong} of each {noun} is checked{'.' if i % 2 else f', and the {wrong} is kept.'}\n"
        for i in range(1, rng.randint(3, 6))
    )
    files[f"docs/{doc_old}.md"] = guide
    reference.update(files)

    for kind in kinds:
        if kind == "total":
            want = sum(int(r["amount"]) for r in rows)
            steps.append("write the sum of the `amount` column of `data/records.csv` to `out/total.txt`, as a bare integer")
            reference["out/total.txt"] = f"{want}\n"
            subtasks.append({"kind": kind, "path": "out/total.txt", "value": want})
        elif kind == "count":
            status = rng.choice(STATUSES)
            want = sum(1 for r in rows if r["status"] == status)
            steps.append(f"write the number of `{status}` rows in `data/records.csv` to `out/{status}.txt`, as a bare integer")
            reference[f"out/{status}.txt"] = f"{want}\n"
            subtasks.append({"kind": kind, "path": f"out/{status}.txt", "value": want})
        elif kind == "setting":
            key = rng.choice([k for k in SETTINGS_KEYS if k not in settings])
            value = rng.randint(51, 99)
            steps.append(f"add the key `{key}` with the integer value {value} to `config/settings.json`, keeping the other keys")
            subtasks.append({"kind": kind, "key": key, "value": value, "before": settings})
        elif kind == "changelog":
            version = f"2.{seed % 5}.0"
            steps.append(f"add a `## {version}` section to the top of `CHANGELOG.md` (above the earlier ones) with one bullet line")
            subtasks.append({"kind": kind, "version": version})
        elif kind == "rename":
            steps.append(f"rename `docs/{doc_old}.md` to `docs/{doc_new}.md`; the rename itself changes none of its text")
            subtasks.append({"kind": kind, "old": f"docs/{doc_old}.md", "new": f"docs/{doc_new}.md", "fix": None})
        elif kind == "spelling":
            steps.append(f"in the guide under `docs/`, replace every `{wrong}` with `{right}`, changing nothing else")
            subtasks.append({"kind": kind, "wrong": wrong, "right": right, "count": guide.count(wrong),
                             "docs": [f"docs/{doc_old}.md", f"docs/{doc_new}.md"], "guide": guide})

    # The reference workspace a correct solution leaves, for the checker's self-test.
    if any(s["kind"] == "setting" for s in subtasks):
        merged = dict(settings)
        for s in subtasks:
            if s["kind"] == "setting":
                merged[s["key"]] = s["value"]
        reference["config/settings.json"] = json.dumps(merged, indent=2) + "\n"
    for s in subtasks:
        if s["kind"] == "changelog":
            reference["CHANGELOG.md"] = files["CHANGELOG.md"].replace(
                "# Changelog\n\n", f"# Changelog\n\n## {s['version']}\n\n- New work.\n\n", 1
            )
    text = guide
    if any(s["kind"] == "spelling" for s in subtasks):
        text = guide.replace(wrong, right)
    path = f"docs/{doc_new}.md" if any(s["kind"] == "rename" for s in subtasks) else f"docs/{doc_old}.md"
    reference.pop(f"docs/{doc_old}.md", None)
    reference[path] = text

    prompt = (
        f"Do all of the following in this workspace (the {project} project). Plan the work first: "
        "the steps touch separate files and can be done in any order.\n"
        + "".join(f"{i}. {s[0].upper()}{s[1:]}.\n" for i, s in enumerate(steps, 1))
        + "Report what you did for each step."
    )
    return Task(
        id=f"h1c-plan-{'h' if held else 'd'}{seed}",
        family="plan_then_execute",
        seed=seed,
        held=held,
        prompt=prompt,
        files=files,
        reference=reference,
        meta={"subtasks": subtasks},
    )


FAMILIES = {
    "multi_file_fix": multi_file_fix,
    "data_pipeline": data_pipeline,
    "refactor_constraint": refactor_constraint,
    "plan_then_execute": plan_then_execute,
}

PER_FAMILY = 8
DEV_SEEDS = range(1, PER_FAMILY + 1)
HELD_SEEDS = range(1001, 1001 + PER_FAMILY)


def _key(t: Task) -> str:
    body = t.prompt + json.dumps(t.files, sort_keys=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def build(held: bool) -> list[Task]:
    """One split: PER_FAMILY distinct tasks per family. Seeds start at 1 (dev) or 1001 (held); a seed
    whose task repeats an earlier one in the split is skipped, so no task is counted twice."""
    start = HELD_SEEDS.start if held else DEV_SEEDS.start
    out = []
    for make in FAMILIES.values():
        seen: set[str] = set()
        seed = start
        while len(seen) < PER_FAMILY:
            t = make(seed, held)
            if _key(t) not in seen:
                seen.add(_key(t))
                out.append(t)
            seed += 1
    return out
