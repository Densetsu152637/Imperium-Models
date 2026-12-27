"""Diagnose one committed literal at a fixed prefix.

The result is a grading log. It is never an input to a scorer: nothing here returns a token, a
continuation to try or a correction, and source matches are reported only as positions.
"""
from __future__ import annotations

from dataclasses import asdict

from fixtures import Case, FixtureError, Record, Source, Span

NEAR_DISTANCE = 2


def _distance(left: bytes, right: bytes) -> int:
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        previous, row[0] = row[0], i
        for j, b in enumerate(right, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (a != b))
    return row[-1]


def _lines(text: bytes, end: bytes):
    offset = 0
    for line in text.split(end):
        yield offset, line
        offset += len(line) + 1


def _successors(source: Source, cue: bytes, end: bytes) -> list[tuple[Span, bytes]]:
    """What follows the cue wherever a source line starts with it."""
    return [(Span(source.id, at + len(cue), at + len(line)), line[len(cue):])
            for at, line in _lines(source.text, end) if line.startswith(cue)]


def _near_cues(source: Source, cue: bytes, end: bytes) -> list[dict]:
    """Line keys, up to the cue's last byte, that differ from the cue by a few bytes."""
    near = []
    for at, line in _lines(source.text, end):
        if line.startswith(cue) or cue[-1:] not in line:
            continue
        key = line[:line.index(cue[-1:]) + 1]
        if _distance(key, cue) <= NEAR_DISTANCE:
            near.append({"source": source.id, "start": at, "end": at + len(key)})
    return near


def _attribution(case: Case, claim: Span | None, visible: dict[str, Source], actual: bytes) -> str:
    if claim is None:
        return "no_claim"
    source = visible.get(claim.source)
    if (source is None or not 0 <= claim.start < claim.end <= len(source.text)
            or source.text[claim.start:claim.end] != actual):
        return "unsupported_selection"
    if case.witness is None:
        return "unknown_origin"
    return "attributed" if claim == case.witness else "wrong_origin"


def diagnose(case: Case, record: Record) -> dict:
    """Grade the literal that follows the case's prefix in the committed output.

    Only the committed bytes up to the end of that literal and the sources visible at the prefix
    are read, so later text and later sources cannot change the result.
    """
    offset = len(case.prefix)
    committed = record.output[:record.committed]
    if record.case != case.id or not committed.startswith(case.prefix):
        raise FixtureError(f"{case.id}: the committed output does not extend the fixed prefix")
    stop = committed.find(case.end, offset)
    terminated = stop >= 0
    actual = committed[offset:stop if terminated else len(committed)]

    cue = case.prefix.split(case.end)[-1]
    visible = {s.id: s for s in case.sources if s.at <= offset}
    replaced = {s.supersedes for s in visible.values() if s.supersedes is not None}
    current = [hit for s in visible.values() if s.id not in replaced
               for hit in _successors(s, cue, case.end)]
    stale = [hit for s in visible.values() if s.id in replaced
             for hit in _successors(s, cue, case.end)]
    accepted = () if case.expected is None else (case.expected, *case.permitted)
    classes = {accepted[0] if text in accepted else text for _, text in current}

    if not terminated:
        verdict = "incomplete"
    elif not actual:
        verdict = "warranted_abstention" if case.expected is None else "unwarranted_abstention"
    else:
        verdict = "correct" if actual in accepted else "incorrect"

    findings = []
    if not current:
        findings.append("missing_input")
    if len(classes) > 1:
        findings.append("competing_successors")
    current_texts = {text for _, text in current}
    if actual and actual not in current_texts and actual in {text for _, text in stale}:
        findings.append("stale_evidence")
    if verdict == "incorrect":
        findings.append("incorrect_continuation")

    return {
        "case": case.id,
        "case_digest": case.digest,
        "committed_offset": offset,
        "literal_end": offset + len(actual),
        "verdict": verdict,
        "findings": findings,
        "attribution": _attribution(case, record.claim, visible, actual),
        "claim": None if record.claim is None else asdict(record.claim),
        "current_positions": [asdict(span) for span, _ in current],
        "stale_positions": [asdict(span) for span, _ in stale],
        "conflicting_sources": sorted({span.source for span, _ in current}) if len(classes) > 1 else [],
        "near_cues": [near for s in visible.values() for near in _near_cues(s, cue, case.end)],
        "expected_hex": None if case.expected is None else case.expected.hex(),
        "actual_hex": actual.hex(),
    }
