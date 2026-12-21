"""One budgeted completion, optionally with the loop guard intervening."""

from dataclasses import dataclass

from loop_guard import STOP, LineWatch, nudge_text


@dataclass(frozen=True)
class Trace:
    """The generated turns of one completion, without terminal EOS."""

    turns: tuple[tuple[int, ...], ...]
    detected_at: int | None
    stopped: bool


def bridge_text(what):
    """Close the looping turn, deliver the notice as a user message and reopen."""
    return (
        f"<|im_end|>\n<|im_start|>user\n{nudge_text(what)}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )


def _turn(model, context, *, budget, seed, row):
    ids = list(model.generate_ids(context, max_tokens=budget, seed=seed, row=row))
    if not model.restored():
        raise RuntimeError("The output head was not restored after generation")
    if len(ids) > budget:
        raise ValueError("Over-budget completion")
    if any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Invalid token ID")
    if ids and ids[-1] in model.eos:
        ids = ids[:-1]
    if any(token in model.eos for token in ids):
        raise ValueError("Tokens after EOS")
    return ids


def generate_trace(model, prompt, *, seed, max_tokens, row=None, guarded=False):
    """Generate up to ``max_tokens`` model tokens for one prompt.

    The guard arm cuts a turn at a detection. The first detection continues with the
    notice, the second ends the completion. Notice tokens do not count to the budget.
    """
    watch = LineWatch(model.decode, model.close)
    context = list(model.prompt_ids(prompt))
    turns, detected_at, used = [], None, 0
    while used < max_tokens:
        ids = _turn(model, context, budget=max_tokens - used, seed=seed + len(turns), row=row)
        found = watch.scan(ids)
        if found is not None and detected_at is None:
            detected_at = used + found[0]
        if found is None or not guarded:
            turns.append(tuple(ids))
            break
        index, verdict, what = found
        ids = ids[: index + 1]
        turns.append(tuple(ids))
        used += len(ids)
        if verdict == STOP:
            return Trace(tuple(turns), detected_at, True)
        context += ids + list(model.encode_text(bridge_text(what)))
    return Trace(tuple(turns), detected_at, False)


def measure(model, trace, answer, *, max_tokens):
    """Score one completion under the definitions in PROTOCOL.md."""
    close = model.close
    final = trace.turns[-1] if trace.turns else ()
    closed = close in final and not trace.stopped
    thinking = sum(
        turn.index(close) if close in turn else len(turn) for turn in trace.turns
    )
    correct = None
    if answer is not None:
        tail = final[final.index(close) + 1 :] if closed else ()
        correct = bool(tail) and model.decode(list(tail)).strip() == answer.strip()
    detected = trace.detected_at is not None
    return {
        "correct": correct,
        "detected": detected,
        "looped": detected and not closed,
        "capped": not closed and sum(map(len, trace.turns)) >= max_tokens,
        "stopped_by_guard": trace.stopped,
        "thinking_tokens": thinking,
    }
