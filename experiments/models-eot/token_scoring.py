"""Score generated Qwen3 tokens with a caller-supplied loop detector."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from evaluation import Case, Outcome


class Generator(Protocol):
    """Generate completion IDs only, including any terminal EOS."""

    def __call__(
        self, prompt: str, *, seed: int, max_tokens: int
    ) -> Sequence[int]:
        """Apply the selected intervention during generation or propagate failure."""
        ...


@dataclass(frozen=True)
class TokenScorer:
    """Shared token boundaries, final-answer decoder and detector for all arms."""

    close: int
    eos: frozenset[int]
    decode: Callable[[list[int]], str]
    detect: Callable[[tuple[int, ...]], bool]

    def runner(self, generate: Generator) -> Callable[..., Outcome]:
        """Bind a generator to paired_report. Propagate callback errors."""

        def run(case: Case, *, seed: int, max_tokens: int) -> Outcome:
            ids = tuple(generate(case.prompt, seed=seed, max_tokens=max_tokens))
            if len(ids) > max_tokens:
                raise ValueError(f"Over-budget completion for {case.id}")
            if any(type(token) is not int or token < 0 for token in ids):
                raise ValueError(f"Invalid token ID for {case.id}")
            if ids and ids[-1] in self.eos:
                ids = ids[:-1]
            if any(token in self.eos for token in ids):
                raise ValueError(f"Tokens after EOS for {case.id}")
            looped = self.detect(ids)
            if not isinstance(looped, bool):
                raise ValueError("Loop detector must return a boolean")
            count = ids.index(self.close) if self.close in ids else len(ids)
            correct = None
            if case.answer is not None:
                final = ids[count + 1 :]
                correct = bool(final) and (
                    self.decode(list(final)).strip() == case.answer.strip()
                )
            return Outcome(correct, looped, count)

        return run
