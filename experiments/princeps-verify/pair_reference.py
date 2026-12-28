"""Serial verification fixture for the actual N-PAIR causal model and SpanState."""

from dataclasses import dataclass
from weakref import ReferenceType, ref

import numpy as np

from causal import CONTROL_IDS, Model, SpanState

MAX_PROPOSALS = 64


class PairSnapshot:
    """Opaque handle to the latest rewind point on its original prefix."""

    __slots__ = ()


@dataclass(frozen=True)
class _Checkpoint:
    handle: PairSnapshot
    owner: ReferenceType["PairPrefix"]
    text_ids: tuple[int, ...]
    position: int


class PairPrefix:
    """A bounded cursor and its actual N-PAIR order state."""

    def __init__(self, prompt: list[int], limit: int) -> None:
        """Prime with a nonnegative prompt containing at least one counted text ID."""
        if not 0 < len(prompt) <= limit or any(token < 0 for token in prompt):
            raise ValueError("invalid pair verification prompt or limit")
        self._span = SpanState(prompt)
        if not self._span.ids:
            raise ValueError("pair verification requires a committed text ID")
        self._position = len(prompt)
        self._limit = limit
        self._checkpoint: _Checkpoint | None = None

    @property
    def span(self) -> SpanState:
        """Borrow the actual order state for inspection. Feed IDs through push."""
        return self._span

    @property
    def position(self) -> int:
        """Return the absolute decoder cursor, including framing IDs."""
        return self._position

    @property
    def limit(self) -> int:
        """Return the request's absolute position limit."""
        return self._limit

    def push(self, token: int) -> None:
        """Commit one nonnegative ID within the limit, or raise without changing the prefix."""
        if token < 0 or self._position >= self._limit:
            raise ValueError("invalid pair verification token or position")
        self._span.commit([token])
        self._position += 1

    def __copy__(self) -> "PairPrefix":
        """Give ordinary copies the same isolation as explicit forks."""
        return self.fork()

    def fork(self) -> "PairPrefix":
        """Isolate the cursor and order state, with no inherited rewind handle."""
        branch = object.__new__(PairPrefix)
        branch._span = self._span.fork()
        branch._position = self._position
        branch._limit = self._limit
        branch._checkpoint = None
        return branch

    def snapshot(self) -> PairSnapshot:
        """Keep one owned rewind point, retiring any prior handle on this prefix."""
        text_ids = tuple(self._span.save())
        if (not 0 < len(text_ids) <= self._position
                or any(token < CONTROL_IDS for token in text_ids)):
            raise ValueError("invalid pair verification checkpoint")
        handle = PairSnapshot()
        self._checkpoint = _Checkpoint(handle, ref(self), text_ids, self._position)
        return handle

    def restore(self, snapshot: PairSnapshot) -> None:
        """Consume the latest owned handle and rewind to a preserved, earlier prefix."""
        checkpoint = self._checkpoint
        if (checkpoint is None
                or checkpoint.owner() is not self
                or snapshot is not checkpoint.handle
                or checkpoint.position >= self._position
                or tuple(self._span.ids[:len(checkpoint.text_ids)]) != checkpoint.text_ids):
            raise ValueError("invalid pair verification rewind")
        self._span = SpanState(checkpoint.text_ids)
        self._position = checkpoint.position
        self._checkpoint = None


def serial_choice(target: Model, prefix: PairPrefix) -> int:
    """Use the real next-ID row, with reserved IDs masked and the lowest ID winning ties."""
    if not prefix.span.ids:
        raise ValueError("pair verification requires a committed text ID")
    scores = target.logits([prefix.span])[0][-1]
    if len(scores) <= CONTROL_IDS or not np.isfinite(scores).all():
        raise ValueError("invalid pair target score row")
    return int(np.argmax(scores[CONTROL_IDS:])) + CONTROL_IDS


@dataclass(frozen=True)
class VerifiedPair:
    """Isolated corrected prefix, emitted IDs and number accepted before the first cut."""

    prefix: PairPrefix
    tokens: tuple[int, ...]
    accepted: int


def verify(
    target: Model, base: PairPrefix, proposals: list[int], budget: int
) -> VerifiedPair:
    """Check a bounded draft without changing base. Refuse malformed IDs reached before a cut."""
    if len(proposals) > MAX_PROPOSALS or budget < 0:
        raise ValueError("invalid pair verification proposal or budget")
    prefix = base.fork()
    tokens = []
    accepted = 0
    for proposal in proposals[:min(budget, prefix.limit - prefix.position)]:
        if not 0 <= proposal < target.output.shape[1]:
            raise ValueError("invalid pair proposal token")
        token = serial_choice(target, prefix)
        prefix.push(token)
        tokens.append(token)
        if proposal != token:
            break
        accepted += 1
    return VerifiedPair(prefix, tuple(tokens), accepted)
