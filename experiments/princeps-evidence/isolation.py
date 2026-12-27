"""Case isolation: canaries, frozen evaluation indexes and the no-external-memory long test."""

import copy
import json
from collections.abc import Callable
from types import MappingProxyType

import fingerprint

CHANNELS = (
    "files", "saved_messages", "tool_results", "retrieval_additions", "prefix_cache",
    "branch_state", "untrusted_inputs",
)
EXTERNAL_MEMORY = ("retrieval", "persistent_memory", "files", "tools", "prefix_reuse")
MILLION = 1_000_000


class Contamination(ValueError):
    """State, references or configuration would let one case inform another."""


def fresh_state() -> dict[str, list[str]]:
    """Every independent case starts with every channel empty."""
    return {channel: [] for channel in CHANNELS}


def canary_leaks(
    next_state: Callable[[dict], dict], canary: str,
) -> tuple[str, ...]:
    """Plant a canary in each channel of one case and report where the next case sees it."""
    first = fresh_state()
    for channel in CHANNELS:
        first[channel].append(f"{channel}:{canary}")
    second = next_state(copy.deepcopy(first))
    if set(second) != set(CHANNELS):
        raise Contamination("the runner does not account for every channel")
    return tuple(channel for channel in CHANNELS if canary in json.dumps(second[channel]))


def require_isolated(next_state: Callable[[dict], dict], canary: str) -> None:
    """Stop when any channel carries the canary forward."""
    leaked = canary_leaks(next_state, canary)
    if leaked:
        raise Contamination(f"canary reached the next case through {', '.join(leaked)}")


def freeze_index(documents: dict[str, str]) -> tuple[MappingProxyType, str]:
    """Return a read-only evaluation index and its digest."""
    return MappingProxyType(dict(documents)), fingerprint.digest(documents)


def require_frozen(documents: dict[str, str], frozen: str) -> None:
    """Reject an index that gained, lost or changed a document after the freeze."""
    if fingerprint.digest(dict(documents)) != frozen:
        raise Contamination("the evaluation index changed after it was frozen")


def _plain(text: str) -> str:
    return " ".join(fingerprint.TOKEN.findall(text.lower()))


def require_no_answers(documents: dict[str, str], answers: dict[str, str]) -> None:
    """Forbid any sealed answer in shared reference, retrieval or memory material."""
    for name, text in documents.items():
        body = f" {_plain(text)} "
        for task, answer in answers.items():
            if not _plain(answer):
                raise Contamination(f"empty answer key for {task}")
            if f" {_plain(answer)} " in body:
                raise Contamination(f"{name} contains the answer to {task}")


def require_long_context_case(case: dict) -> None:
    """A million-token case must carry its evidence in native input, with nothing external."""
    if case.get("input_tokens", 0) < MILLION or case.get("reply_allowance", 0) <= 0:
        raise Contamination("the long case needs a million input tokens plus a reply allowance")
    switches = case.get("external")
    if not isinstance(switches, dict) or set(switches) != set(EXTERNAL_MEMORY) or any(
        value is not False for value in switches.values()
    ):
        raise Contamination("the long case must declare every external memory path off")
    offsets = case.get("evidence_offsets")
    if not offsets or not all(0 <= offset < case["input_tokens"] for offset in offsets):
        raise Contamination("required evidence must sit inside the native input")
