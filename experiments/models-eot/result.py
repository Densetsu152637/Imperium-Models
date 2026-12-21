"""Success and failure values for operations that can fail at run time."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Ok:
    value: object


@dataclass(frozen=True)
class Err:
    reason: str


Result = Ok | Err
