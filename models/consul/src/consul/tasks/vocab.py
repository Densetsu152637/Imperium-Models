"""Vocabularies and small helpers the plan, diff and report generators share."""

import hashlib
import random

from consul.tasks.model import Source

SYSTEMS = [
    "invoice service", "order service", "billing ledger", "notification worker", "search index",
    "user profile API", "report generator", "inventory sync", "payment gateway adapter",
    "audit log store", "image thumbnailer", "email digest job", "session store", "rate limiter",
    "feature-flag service", "booking engine", "metrics collector", "document converter",
]  # fmt: skip
STORES = ["PostgreSQL", "MySQL", "MongoDB", "Redis", "SQLite", "Elasticsearch", "DynamoDB"]
VENDORS = ["northwind", "contoso", "fabrikam", "tailspin", "wingtip", "litware", "adatum"]
TOKENS = ["payments API token", "storage access key", "webhook signing secret", "SMTP password"]
UNRELATED = [
    "logging framework", "CSS build tooling", "date-formatting helpers", "CI cache layout",
    "package naming scheme", "internal wiki theme",
]  # fmt: skip
TEAMS = ["platform", "payments", "growth", "data", "mobile", "support-tools", "security"]
UNITS = ["rows", "events", "messages", "documents"]


def pick(rng: random.Random, items):
    """A random item of `items`."""
    return items[rng.randrange(len(items))]


def part(rng: random.Random, items: list) -> list:
    """The vocabulary a task may draw from: the first three quarters for training tasks, the
    last quarter for held-out ones, so held-out tasks carry names the training set never has."""
    cut = max(1, len(items) * 3 // 4)
    return items[cut:] if getattr(rng, "held", False) else items[:cut]


def make_source(rng: random.Random, topic: str, body: str) -> Source:
    """A source document for `topic` from a seeded vendor name."""
    vendor = pick(rng, part(rng, VENDORS))
    slug = topic.lower().replace(" ", "-")
    return Source(
        url=f"https://docs.{vendor}.example/{slug}-{rng.randrange(100, 999)}",
        title=f"{topic.title()} reference",
        text=body,
    )


def filler_sources(rng: random.Random, count: int) -> list[Source]:
    """`count` background-fact sources that are distractors, not obligations."""
    topics = [
        ("backups", "Backups run nightly and are kept for {n} days; restores are tested monthly."),
        # Background facts, not obligations: as rules ("deploys only before 11:00", "N approving
        # reviews", "tell on-call N hours ahead") no artefact mentioned them, and the critic
        # flagged the gap as blocking in most plan and report tasks (pilots 6-12) while the ground
        # truth counted it false. The sources still test evidence discipline as distractors.
        (
            "deploy pipeline",
            "The deploy pipeline takes about {n} minutes from merge to production.",
        ),
        ("code review", "The team reviews about {n} pull requests a week."),
        ("secrets", "Secrets belong in the vault; the repository must never contain credentials."),
        ("on-call", "The on-call rotation has {n} engineers and hands over every Monday."),
    ]
    chosen = rng.sample(topics, count)
    return [make_source(rng, t, text.format(n=rng.randrange(2, 30))) for t, text in chosen]


def task_id(kind: str, artifact: str) -> str:
    """A stable task id from the artifact's content."""
    return f"ct-{kind}-{hashlib.sha1(artifact.encode()).hexdigest()[:10]}"
