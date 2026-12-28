"""Serial verification fixture for the actual N-PAIR causal model and SpanState."""

from dataclasses import dataclass

import numpy as np

from causal import CONTROL_IDS, Model, SpanState

MAX_PROPOSALS = 64


@dataclass(frozen=True)
class PairSnapshot:
    """Complete counted IDs and the separate decoder cursor for a bounded request."""

    text_ids: tuple[int, ...]
    position: int
    limit: int


@dataclass
class PairPrefix:
    """The model cursor includes framing IDs. SpanState excludes them."""

    span: SpanState
    position: int
    limit: int

    @classmethod
    def from_prompt(cls, prompt: list[int], limit: int) -> "PairPrefix":
        if not 0 < len(prompt) <= limit or any(token < 0 for token in prompt):
            raise ValueError("invalid pair verification prompt or limit")
        return cls(SpanState(prompt), len(prompt), limit)

    def push(self, token: int) -> None:
        if token < 0 or self.position >= self.limit:
            raise ValueError("invalid pair verification token or position")
        self.span.commit([token])
        self.position += 1

    def fork(self) -> "PairPrefix":
        return PairPrefix(self.span.fork(), self.position, self.limit)

    def snapshot(self) -> PairSnapshot:
        return PairSnapshot(tuple(self.span.save()), self.position, self.limit)

    def restore(self, snapshot: PairSnapshot) -> None:
        if (snapshot.limit != self.limit
                or not 0 <= len(snapshot.text_ids) <= snapshot.position <= self.position
                or any(token < CONTROL_IDS for token in snapshot.text_ids)):
            raise ValueError("invalid pair verification snapshot")
        self.span = SpanState(snapshot.text_ids)
        self.position = snapshot.position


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
    prefix: PairPrefix
    tokens: tuple[int, ...]
    accepted: int


def verify(
    target: Model, base: PairPrefix, proposals: list[int], budget: int
) -> VerifiedPair:
    """Verify one proposal against isolated committed span state, stopping at its first cut."""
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
