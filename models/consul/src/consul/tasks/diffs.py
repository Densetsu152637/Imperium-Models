"""Diff tasks: a small code change with an injected bug."""

import random
import re

from consul.tasks.model import CritiqueTask, Defect
from consul.tasks.vocab import filler_sources, pick, task_id

# Each builder returns (lines, bug_index or None, keywords, description, intent, filename).


def _t_paginate(rng, bug):
    page = pick(rng, ["page", "pg"])
    start = f"({page} - 1) * size" if not bug else f"{page} * size"
    return {
        "file": "paging.py",
        "intent": "Add a helper that returns one page of results (pages start at 1)",
        "lines": [
            f"def page_of(items, {page}, size):",
            '    """Return the items on page `page`; pages are numbered from 1."""',
            f"    start = {start}",
            "    return items[start : start + size]",
        ],
        "bug": 2,
        "keywords": ["off-by-one", "off by one", "first page", "skip", "page 1", "start", "index"],
        "description": "Page numbers start at 1 but the offset skips the first page.",
    }


def _t_average(rng, bug):
    guard = [] if bug else ["    if not values:", "        return 0.0"]
    return {
        "file": "stats.py",
        "intent": "Add an average helper used by the dashboard",
        "lines": [
            "def average(values):",
            '    """Mean of a list; an empty list averages to 0.0."""',
            *guard,
            "    return sum(values) / len(values)",
        ],
        "bug": 2,  # the return line once the guard is gone (3 pointed past the end: L<None>)
        "keywords": ["empty", "zerodivision", "division by zero", "divide", "no values", "guard"],
        "description": "An empty list raises ZeroDivisionError instead of returning 0.0.",
    }


def _t_lookup(rng, bug):
    query = (
        "    sql = f\"SELECT id, email FROM users WHERE name = '{name}'\""
        if bug
        else '    sql = "SELECT id, email FROM users WHERE name = ?"'
    )
    run = (
        "    return conn.execute(sql).fetchone()"
        if bug
        else ("    return conn.execute(sql, (name,)).fetchone()")
    )
    return {
        "file": "users.py",
        "intent": "Look a user up by name for the admin search box",
        "lines": ["def find_user(conn, name):", query, run],
        "bug": 1,
        "keywords": ["injection", "sql", "parameter", "bind", "escape", "format"],
        "description": "SQL built with string formatting from user input.",
    }


def _t_retry(rng, bug):
    record = "            pass" if bug else "            last = error"
    return {
        "file": "retry.py",
        "intent": "Retry a flaky call a few times before giving up",
        "lines": [
            "def retry(fn, attempts=3):",
            "    last = None",
            "    for _ in range(attempts):",
            "        try:",
            "            return fn()",
            "        except Exception as error:",
            record,
            "    raise last",
        ],
        "bug": 6,
        "keywords": ["swallow", "silent", "raise none", "typeerror", "last", "none", "exception"],
        "description": "The error is dropped, so the final `raise last` raises None.",
    }


def _t_expired(rng, bug):
    op = "<" if bug else "<="
    return {
        "file": "tokens.py",
        "intent": "Treat a token as expired once its lifetime has fully elapsed",
        "lines": [
            "def is_expired(issued_at, ttl, now):",
            '    """True once `ttl` seconds have elapsed since `issued_at`."""',
            f"    return ttl {op} now - issued_at",
        ],
        "bug": 2,
        "keywords": ["boundary", "equal", "<=", ">=", "exactly", "inclusive", "off-by-one"],
        "description": "A token is still valid at exactly ttl seconds.",
    }


def _t_chunk(rng, bug):
    step = "n + 1" if bug else "n"
    return {
        "file": "batching.py",
        "intent": "Split a list into batches of n for bulk inserts",
        "lines": [
            "def chunk(seq, n):",
            "    out = []",
            f"    for i in range(0, len(seq), {step}):",
            "        out.append(seq[i : i + n])",
            "    return out",
        ],
        "bug": 2,
        "keywords": ["skip", "drop", "lost", "n + 1", "step", "stride", "missing item"],
        "description": "The stride is n + 1, so one item per batch is skipped.",
    }


def _t_default(rng, bug):
    sig = "def add_tag(item, tags=[]):" if bug else "def add_tag(item, tags=None):"
    guard = [] if bug else ["    tags = [] if tags is None else tags"]
    return {
        "file": "tags.py",
        # Says what the code does (adds the item to the list): "attach a tag to an item" read
        # as reversed parameters, a real defect in every task built from this template.
        "intent": "Add an item to a tag list, creating the list when none is given",
        "lines": [sig, *guard, "    tags.append(item)", "    return tags"],
        "bug": 0,
        "keywords": ["mutable", "default", "shared", "state", "none"],
        "description": "A mutable default argument is shared across calls.",
    }


def _t_await(rng, bug):
    call = "    result = client.fetch(url)" if bug else "    result = await client.fetch(url)"
    return {
        "file": "fetcher.py",
        "intent": "Fetch a page asynchronously and return its length",
        "lines": ["async def page_length(client, url):", call, "    return len(result.body)"],
        "bug": 1,
        "keywords": ["await", "coroutine", "async", "never awaited", "attribute"],
        "description": "The coroutine is not awaited, so `result.body` fails.",
    }


DIFF_TEMPLATES = [
    ("pure", _t_paginate), ("pure", _t_average), ("data", _t_lookup), ("resilience", _t_retry),
    ("pure", _t_expired), ("pure", _t_chunk), ("state", _t_default), ("async", _t_await),
]  # fmt: skip

RENAMES = {
    "items": ["items", "rows", "entries", "records", "results"],
    "values": ["values", "samples", "readings", "amounts"],
    "size": ["size", "per_page", "limit"],
    "seq": ["seq", "batch", "queue"],
    "fn": ["fn", "action", "call"],
    "attempts": ["attempts", "tries", "max_tries"],
    "client": ["client", "session", "http"],
    "url": ["url", "link", "endpoint"],
    "tags": ["tags", "labels", "marks"],
    "item": ["item", "entry", "label"],
    "page_of": ["page_of", "slice_page", "get_page"],
    "average": ["average", "mean_of", "avg"],
    "find_user": ["find_user", "lookup_user", "user_by_name"],
    "is_expired": ["is_expired", "has_expired", "expired"],
    "chunk": ["chunk", "batched", "split_into"],
    "add_tag": ["add_tag", "attach_tag", "tag_item"],
    "retry": ["retry", "with_retries", "attempt"],
    "page_length": ["page_length", "body_size", "fetch_len"],
}
FILE_PREFIXES = ["", "billing_", "search_", "admin_", "sync_", "report_", "auth_", "core_"]


def _rename(rng: random.Random, spec: dict) -> None:
    """Vary identifiers, file name and numbers so templates do not repeat verbatim."""
    mapping = {old: pick(rng, new) for old, new in RENAMES.items()}
    pattern = re.compile(r"(" + "|".join(map(re.escape, mapping)) + r")")

    def apply(text: str) -> str:
        return pattern.sub(lambda m: mapping[m.group(1)], text)

    spec["lines"] = [apply(line) for line in spec["lines"]]
    spec["intent"] = apply(spec["intent"])
    spec["file"] = pick(rng, FILE_PREFIXES) + spec["file"]
    tries = str(rng.randrange(2, 7))
    spec["lines"] = [line.replace("=3)", f"={tries})") for line in spec["lines"]]


def diff_task(rng: random.Random, seed: int, clean: bool) -> CritiqueTask:
    """A diff task: a small code change with a seeded bug (none if `clean`)."""
    templates = [t for t in DIFF_TEMPLATES if (t[1] is _t_await) == getattr(rng, "held", False)]
    templates = templates or DIFF_TEMPLATES
    family, builder = pick(rng, templates)
    bug = not clean
    spec = builder(rng, bug)
    _rename(rng, spec)
    header = ['"""' + spec["intent"] + '."""', ""]
    body = header + spec["lines"]
    first_line = 1
    rendered = []
    bug_line = None
    for offset, text in enumerate(body):
        number = first_line + offset
        rendered.append(f"L{number} +{text}")
        if bug and offset == len(header) + spec["bug"]:
            bug_line = number
    sources = filler_sources(rng, 1)
    artifact = "\n".join(
        [f"Change: {spec['intent']}", f"File: src/{spec['file']} (new file)", "", *rendered]
    )
    defects = []
    if bug:
        defects.append(
            Defect(
                "d1",
                family + "_bug",
                f"{spec['file']}:L{bug_line}",
                True,
                spec["keywords"],
                spec["description"],
            )
        )
    return CritiqueTask(
        id=task_id("diff", artifact),
        seed=seed,
        kind="diff",
        family=family,
        title=spec["intent"],
        goal=spec["intent"],
        artifact=artifact,
        sources=sources,
        defects=defects,
    )
