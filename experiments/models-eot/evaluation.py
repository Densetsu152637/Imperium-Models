"""Disjoint prompt manifests and paired evaluation across injected runners."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from unicodedata import normalize


SPLITS = ("calibration", "validation", "retention", "loop")


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    answer: str | None = None


@dataclass(frozen=True)
class Outcome:
    correct: bool
    looped: bool
    thinking_tokens: int


def load_manifest(path, expected_sha256):
    """Load a content-pinned manifest and reject overlapping IDs or prompts."""
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Prompt manifest hash mismatch")
    payload = json.loads(content)
    if set(payload) != set(SPLITS):
        raise ValueError("Expected calibration, validation, retention, and loop splits")

    ids, prompts = set(), set()
    splits = {}
    for name in SPLITS:
        cases = tuple(Case(**entry) for entry in payload[name])
        if len(cases) < (2 if name == "validation" else 1):
            raise ValueError(f"Too few examples in {name}")
        for case in cases:
            identity = case.id.strip()
            prompt = " ".join(normalize("NFKC", case.prompt).casefold().split())
            if not identity or not prompt or identity in ids or prompt in prompts:
                raise ValueError("Empty or overlapping prompt identity")
            if name in {"validation", "retention"} and not (case.answer or "").strip():
                raise ValueError(f"Missing reference answer for {case.id}")
            ids.add(identity)
            prompts.add(prompt)
        splits[name] = cases
    return splits


def paired_report(splits, baseline, edited, loop_guard, *, seed, max_tokens):
    """Run three arms on the same cases with per-case seeds and budget."""
    if max_tokens < 1:
        raise ValueError("A positive token budget is required")
    report = {}
    for name, run in (("baseline", baseline), ("edited", edited), ("loop_guard", loop_guard)):
        measurements = {}
        for split in ("loop", "retention"):
            rows = {}
            for case in splits[split]:
                material = json.dumps([seed, case.id], ensure_ascii=False).encode()
                case_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
                result = run(case, seed=case_seed, max_tokens=max_tokens)
                if not 0 <= result.thinking_tokens <= max_tokens:
                    raise ValueError(f"Invalid thinking-token count for {case.id}")
                rows[case.id] = result
            measurements[split] = {
                "cases": rows,
                "loop_rate": fmean(row.looped for row in rows.values()),
                "mean_thinking_tokens": fmean(row.thinking_tokens for row in rows.values()),
                "accuracy": fmean(row.correct for row in rows.values()) if split == "retention" else None,
            }
        report[name] = measurements
    return report
