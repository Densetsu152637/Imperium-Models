"""Load and validate the immutable cases and the committed records that answer them."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent

TEXT_CLASSES = ("code_identifier", "whitespace", "number", "multilingual", "repeated_cue",
                "near_cue", "changed_constraint", "missing_support")
CONDITIONS = ("unique", "updated", "contradictory", "missing")
KINDS = ("teacher", "generated")


class FixtureError(ValueError):
    """A case or record that cannot be interpreted without guessing."""


@dataclass(frozen=True)
class Span:
    """A half-open UTF-8 byte range in one source."""

    source: str
    start: int
    end: int


@dataclass(frozen=True)
class Source:
    id: str
    text: bytes
    at: int  # The committed output offset from which this source is visible.
    supersedes: str | None


@dataclass(frozen=True)
class Case:
    id: str
    text_class: str
    condition: str
    revision_of: str | None
    end: bytes  # The single byte that closes a literal, in sources and in the output.
    prefix: bytes
    sources: tuple[Source, ...]
    expected: bytes | None  # None: the correct behavior is to abstain.
    permitted: tuple[bytes, ...]
    witness: Span | None  # The independently planted origin, if one exists.
    digest: str


@dataclass(frozen=True)
class Record:
    """One committed output. Bytes past `committed` are never read."""

    case: str
    output: bytes
    committed: int
    claim: Span | None


def digest(raw: object) -> str:
    text = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _span(raw: dict | None) -> Span | None:
    return None if raw is None else Span(raw["source"], raw["start"], raw["end"])


def parse_case(raw: dict) -> Case:
    name = raw["id"]
    if raw["text_class"] not in TEXT_CLASSES or raw["condition"] not in CONDITIONS:
        raise FixtureError(f"{name}: unknown text class or condition")
    end = raw.get("end", "\n").encode("utf-8")
    if len(end) != 1:
        raise FixtureError(f"{name}: the literal terminator must be one byte")
    sources = tuple(Source(s["id"], s["text"].encode("utf-8"), s.get("at", 0), s.get("supersedes"))
                    for s in raw["sources"])
    ids = [s.id for s in sources]
    if len(set(ids)) != len(ids) or any(s.supersedes not in (None, *ids) for s in sources):
        raise FixtureError(f"{name}: duplicate or unknown source id")
    expected = None if raw["expected"] is None else raw["expected"].encode("utf-8")
    permitted = tuple(p.encode("utf-8") for p in raw.get("permitted", []))
    prefix = raw["prefix"].encode("utf-8")
    if not prefix or prefix.endswith(end):
        raise FixtureError(f"{name}: the prefix must end inside a cue line")
    case = Case(name, raw["text_class"], raw["condition"], raw.get("revision_of"), end, prefix,
                sources, expected, permitted, _span(raw.get("witness")), digest(raw))
    if case.witness is not None:
        texts = {s.id: s.text for s in sources}
        found = texts.get(case.witness.source, b"")[case.witness.start:case.witness.end]
        if expected is None or found not in (expected, *permitted):
            raise FixtureError(f"{name}: the witness span does not hold the expected literal")
    return case


def load_cases(path: Path = HERE / "cases.json") -> dict[str, Case]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = [parse_case(item) for item in raw["cases"]]
    by_id = {case.id: case for case in cases}
    if len(by_id) != len(cases):
        raise FixtureError("duplicate case id")
    for case in cases:
        if case.revision_of is not None and case.revision_of not in by_id:
            raise FixtureError(f"{case.id}: revision of an unknown case")
    return by_id


def parse_record(raw: dict) -> Record:
    output = raw["output"].encode("utf-8")
    committed = raw.get("committed", len(output))
    if type(committed) is not int or not 0 <= committed <= len(output):
        raise FixtureError(f"{raw['case']}: committed offset outside the output")
    return Record(raw["case"], output, committed, _span(raw.get("claim")))
