"""A small causal byte scorer used to check that tracing observes without changing anything.

It stands in for no model: each score row is a fixed hash of the bytes already committed, so the
only property it has is strict causality. It knows nothing about sources, cues or expected answers
and imports none of the diagnosis code.
"""
from __future__ import annotations

from typing import Callable

VOCABULARY = 256
Row = tuple[int, ...]
Observer = Callable[[int, Row, int], None]


def _advance(state: int, byte: int) -> int:
    return (state * 1_000_003 + byte + 1) % (1 << 61)


def _row(state: int) -> Row:
    return tuple(((state ^ (token * 0x9E3779B97F4A7C15)) * 0xBF58476D1CE4E5B9 >> 17) % 100_003
                 for token in range(VOCABULARY))


def generate(prompt: bytes, steps: int, observer: Observer | None = None) -> tuple[list[Row], bytes]:
    """Greedy continuation of `prompt`: every score row and the emitted bytes.

    The observer is told each step's position, immutable row and chosen byte after the choice.
    """
    state = 0
    for byte in prompt:
        state = _advance(state, byte)
    rows: list[Row] = []
    output = bytearray()
    for step in range(steps):
        row = _row(state)
        choice = max(range(VOCABULARY), key=row.__getitem__)
        rows.append(row)
        output.append(choice)
        if observer is not None:
            observer(len(prompt) + step, row, choice)
        state = _advance(state, choice)
    return rows, bytes(output)


def score(tokens: bytes, observer: Observer | None = None) -> list[Row]:
    """Teacher-forced scores: row `i` is computed from `tokens[:i]` only."""
    state = 0
    rows: list[Row] = []
    for position, byte in enumerate(tokens):
        row = _row(state)
        rows.append(row)
        if observer is not None:
            observer(position, row, byte)
        state = _advance(state, byte)
    return rows


class Recorder:
    """A passive trace: the committed offset, row and byte of each observed step."""

    def __init__(self) -> None:
        self.steps: list[tuple[int, Row, int]] = []

    def __call__(self, position: int, row: Row, byte: int) -> None:
        self.steps.append((position, row, byte))
