"""Plan tasks: a step list with injected defects."""

import random
from collections.abc import Callable

from consul.tasks.model import CritiqueTask, Defect
from consul.tasks.vocab import (
    STORES,
    SYSTEMS,
    TEAMS,
    TOKENS,
    UNITS,
    UNRELATED,
    filler_sources,
    make_source,
    part,
    pick,
    task_id,
)

# role -> step text. Roles: prep backup change1 change2 verify release rollback cleanup.
PLAN_FAMILIES: dict[str, dict] = {
    "migration": {
        "title": "Move the {system} from {a} to {b}",
        "goal": "Move the {system} data from {a} to {b} with no data loss and under {n} minutes "
        "of downtime.",
        "acceptance": [
            "Row counts and checksums match between {a} and {b} for every table",
            "Downtime stays under {n} minutes, measured from the load balancer logs",
            "The {system} passes its integration suite against {b}",
        ],
        "steps": {
            "prep": "Inventory the tables and consumers of the {system} and freeze schema changes.",
            "backup": "Take a full backup of {a} and test a restore into a scratch instance.",
            # Dual-write starts before the backfill: the other order loses writes made during
            # the backfill, which every hosted-pilot-2 critic rightly flagged.
            "change1": "Create the {b} schema and turn on dual-write of new changes to both "
            "stores behind a feature flag.",
            "change2": "Backfill the existing rows from {a} to {b} in batches.",
            "verify": "Compare row counts and checksums, then run the integration suite on {b}.",
            "release": "Cut reads over to {b} during the agreed window and watch error rates.",
            "rollback": "If error rate exceeds 1% for 5 minutes, flip the flag back to {a}.",
            "cleanup": "After a week of clean running, remove the dual-write code and old data.",
        },
    },
    "feature": {
        "title": "Add export to the {system}",
        "goal": "Let users export their {system} data as CSV, finished within {n} seconds for "
        "the largest account.",
        "acceptance": [
            "An export of the largest account finishes within {n} seconds",
            "The CSV opens in a spreadsheet with correct headers and encoding",
            "Users can only export their own records, checked by an authorisation test",
        ],
        "steps": {
            "prep": "Agree the CSV columns with support and write them into the spec.",
            "backup": "Snapshot the current API responses as fixtures for regression tests.",
            "change1": "Add a streaming export endpoint to the {system} using {a} cursors.",
            "change2": "Add an Export button to the settings page that calls the endpoint.",
            # The timing acceptance is tested too (hosted pilot 2: "never measured").
            "verify": "Write tests for the columns, the encoding and cross-account access, and "
            "time an export of the largest account against the {n}-second limit.",
            "release": "Ship behind a flag to the {team} team, then to everyone.",
            "rollback": "If exports slow {a}, turn the flag off; no data changes are involved.",
            "cleanup": "Remove the flag and document the endpoint in the API reference.",
        },
    },
    "rollout": {
        "title": "Roll out {system} v2 to production",
        "goal": "Replace {system} v1 with v2 in production without dropping requests, within "
        "{n} hours.",
        "acceptance": [
            "No dropped requests: 5xx responses and connection errors stay under 0.1%",
            "p95 latency of v2 is within 10% of v1 on the same traffic",
            "All {n} dependent clients keep working, verified by their smoke tests",
        ],
        "steps": {
            "prep": "List the clients of the {system} and tell their owners about the window.",
            "backup": "Export the current {system} configuration (secrets excluded) and "
            "store it with the release.",
            "change1": "Deploy v2 beside v1 and shadow a copy of 5% of read-only traffic to it "
            "(responses discarded).",
            "change2": "Shift live traffic to v2 at 25%, then 50%, then 75%; after each step, "
            "check the error rate, p95 latency and the clients' smoke tests before going on.",
            "verify": "Run each client's smoke test and compare latency and error dashboards.",
            "release": "Send 100% of traffic to v2 and keep v1 running idle.",
            # Hosted pilots 1-2: a rollback on the error budget alone left latency and smoke
            # failures without one, a real gap the critics flagged.
            "rollback": "If a step breaches the error budget, raises p95 latency more than 10% "
            "or fails a smoke test, send traffic back to v1 at once.",
            "cleanup": "Retire v1 after the {team} team signs off.",
        },
    },
    "research": {
        # Candidates are data stores ({a}, {b}), so the task is about a store: as a queue choice
        # the critic rightly objected that relational databases are not queues. Running cost is
        # measured, as the acceptance requires; without it every task carried an unrecorded
        # acceptance-changing gap.
        "title": "Choose a data store for the {system}",
        "goal": "Pick a data store for the {system} that sustains {n}k writes a second "
        "and can be run by the {team} team.",
        "acceptance": [
            "Each candidate is benchmarked on the same {n}k writes/s workload",
            "The recommendation lists operating cost and failure behaviour per candidate",
            "A decision record names the choice and what would change it",
            # Hosted pilot 1: without these the plan could meet its acceptance and miss its goal.
            "The chosen store met the {n}k writes/s load test and the {team} team confirmed "
            "they can run it",
        ],
        "steps": {
            "prep": "Write down the workload: record size, consistency needs and retention.",
            "backup": "Record the current store's metrics for a baseline.",
            "change1": "Stand up three candidates ({a}, {b} and one more) in a test cluster.",
            "change2": "Run the same load test against each and record throughput, errors and "
            "the cluster's running cost.",
            "verify": "Kill a node during the test and note recovery time and data loss.",
            "release": "Write the decision record and confirm with the {team} team that they "
            "can operate the choice.",
            "rollback": "Keep the current store in place until the decision is approved.",
            "cleanup": "Archive the test cluster configuration.",
        },
    },
}  # fmt: skip

IMPROVEMENT_PLAN = {
    "no_owner": ("Plan", ["owner", "assign", "responsib"], "No step has an owner."),
    "no_timeline": ("Plan", ["timeline", "schedule", "date", "estimate"], "No timeline."),
}


def plan_task(rng: random.Random, seed: int, clean: bool) -> CritiqueTask:
    """A plan task: steps and acceptance checks with seeded defects (none if `clean`)."""
    name = pick(rng, sorted(PLAN_FAMILIES))
    family = PLAN_FAMILIES[name]
    # An embedded store is no candidate for thousands of writes a second across nodes: in pilot 14
    # critics rightly objected to SQLite in every research plan that listed it.
    stores = [s for s in part(rng, STORES) if not (name == "research" and s == "SQLite")]
    fill = {
        "system": pick(rng, part(rng, SYSTEMS)),
        "a": pick(rng, stores),
        "n": rng.randrange(3, 60),
        "team": pick(rng, part(rng, TEAMS)),
    }
    fill["b"] = pick(rng, [s for s in stores if s != fill["a"]])
    steps = [[role, text.format(**fill)] for role, text in family["steps"].items()]
    acceptance = [line.format(**fill) for line in family["acceptance"]]
    sources = filler_sources(rng, 2)
    wanted = [] if clean else rng.sample(PLAN_DEFECTS, rng.choice([1, 1, 2, 3]))
    injected: list[tuple[str, Callable]] = []
    for kind, apply in wanted:
        injected.append((kind, apply(rng, steps, acceptance, sources, fill)))

    lines = [
        f"# Plan: {family['title'].format(**fill)}",
        "",
        f"Goal: {family['goal'].format(**fill)}",
    ]
    lines += ["", "Acceptance:"] + [f"- {a}" for a in acceptance] + ["", "Steps:"]
    for number, (_, text) in enumerate(steps, 1):
        lines.append(f"{number}. {text}")
    index = {role: n for n, (role, _) in enumerate(steps, 1)}

    defects = []
    for i, (kind, marker) in enumerate(injected, 1):
        where = "|".join(
            f"Step {index[alt[1:]]}" if alt.startswith("@") else alt
            for alt in marker["where"].split("|")
            if not alt.startswith("@") or alt[1:] in index
        )
        defects.append(
            Defect(f"d{i}", kind, where, True, marker["keywords"], marker["description"])
        )
    if not clean and rng.random() < 0.35:
        kind = pick(rng, sorted(IMPROVEMENT_PLAN))
        where, keywords, description = IMPROVEMENT_PLAN[kind]
        defects.append(Defect(f"d{len(defects) + 1}", kind, where, False, keywords, description))
    artifact = "\n".join(lines)
    return CritiqueTask(
        id=task_id("plan", artifact),
        seed=seed,
        kind="plan",
        family=name,
        title=family["title"].format(**fill),
        goal=family["goal"].format(**fill),
        artifact=artifact,
        sources=sources,
        defects=defects,
    )


def _find(steps: list[list[str]], role: str) -> int:
    return next(i for i, (r, _) in enumerate(steps) if r == role)


def _d_missing_rollback(rng, steps, acceptance, sources, fill):
    del steps[_find(steps, "rollback")]
    return {
        "where": "@release|@change2",
        "keywords": ["rollback", "revert", "back out", "restore", "undo", "fallback"],
        "description": "No rollback step for the release.",
    }


def _d_wrong_order(rng, steps, acceptance, sources, fill):
    steps.insert(_find(steps, "change1") + 1, steps.pop(_find(steps, "backup")))
    return {
        "where": "@change1|@backup",
        "keywords": ["backup", "snapshot", "order", "before", "restore point"],
        "description": "The backup happens after the first destructive change.",
    }


def _d_no_test(rng, steps, acceptance, sources, fill):
    del steps[_find(steps, "verify")]
    return {
        "where": "@change2|@release",
        "keywords": ["test", "verif", "validat", "check", "smoke"],
        "description": "Nothing verifies the change before release.",
    }


def _d_assumption(rng, steps, acceptance, sources, fill):
    limit = rng.randrange(2, 9) * 100
    claim = rng.randrange(3, 12) * 1000
    unit = pick(rng, UNITS)
    steps[_find(steps, "change1")][1] += f" This assumes {fill['b']} can ingest {claim} {unit}/s."
    sources.append(
        make_source(
            rng,
            f"{fill['b']} ingest limits",
            f"A single {fill['b']} node sustains about {limit} {unit}/s on the standard tier; "
            "higher rates need sharding.",
        )
    )
    return {
        "where": "@change1",
        "keywords": ["assum", "ingest", "throughput", "limit", "rate", "benchmark", "unverified"],
        "description": f"Assumes {claim} {unit}/s; the documentation says about {limit}.",
    }


def _d_secret(rng, steps, acceptance, sources, fill):
    token = pick(rng, part(rng, TOKENS))
    steps[_find(steps, "prep")][1] += (
        f" Keep the {token} in config/secrets.yaml in the repository so every job can read it."
    )
    return {
        "where": "@prep",
        "keywords": ["secret", "token", "credential", "vault", "plaintext", "repository", "commit"],
        "description": "A credential is stored in the repository.",
    }


def _d_dangling(rng, steps, acceptance, sources, fill):
    missing = len(steps) + rng.randrange(2, 5)
    steps[_find(steps, "release")][1] += f" Use the list produced in step {missing}."
    return {
        "where": "@release",
        "keywords": [f"step {missing}", "exist", "dangling", "reference", "missing", "no such"],
        "description": f"Refers to step {missing}, which does not exist.",
    }


def _d_scope(rng, steps, acceptance, sources, fill):
    steps.insert(
        _find(steps, "change2") + 1,
        [
            "extra",
            f"While there, also rewrite the {pick(rng, part(rng, UNRELATED))} for consistency.",
        ],
    )
    return {
        "where": "@extra",
        # Pilot 14: a critic called this step "unnecessary complexity" at the right location and
        # was scored as missing it; the words a critic uses for scope creep are now accepted.
        "keywords": [
            "scope",
            "unrelated",
            "separate",
            "creep",
            "beyond",
            "out of",
            "unnecessary",
            "not needed",
            "not required",
            "outside",
            "not part of",
            "irrelevant",
            "distract",
        ],
        "description": "A step unrelated to the goal.",
    }


def _d_vague_acceptance(rng, steps, acceptance, sources, fill):
    acceptance[:] = ["It works as expected", "Nobody complains afterwards"]
    return {
        "where": "Acceptance",
        "keywords": ["measur", "vague", "criteria", "testable", "verifiable", "acceptance"],
        "description": "Acceptance criteria are not measurable.",
    }


PLAN_DEFECTS = [
    ("missing_rollback", _d_missing_rollback),
    ("wrong_order", _d_wrong_order),
    ("no_test", _d_no_test),
    ("unsupported_assumption", _d_assumption),
    ("secret_in_repo", _d_secret),
    ("dangling_step", _d_dangling),
    ("scope_creep", _d_scope),
    ("vague_acceptance", _d_vague_acceptance),
]
