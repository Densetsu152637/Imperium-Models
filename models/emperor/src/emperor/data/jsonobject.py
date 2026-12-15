"""Finding the first JSON object in a model's answer, whatever prose or code fences surround it."""

import re


class NoObject(ValueError):
    """The text holds no `{`."""


class UnterminatedObject(ValueError):
    """The first `{` is never balanced by a `}`."""


_DEPTH_CHANGE = {"{": 1, "}": -1}
_FENCE = re.compile(r"```(?:json)?")


def _string_end(text: str, quote: int) -> int:
    """The index of the quote that closes the string opened at `quote` (len(text) if none).

    A backslash escapes the next character."""
    i = quote + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
        elif text[i] == '"':
            return i
        else:
            i += 1
    return len(text)


def _end_of_object(text: str, start: int) -> int | None:
    """The index of the `}` that closes the object opened at `start`, or None.

    Braces inside strings do not count."""
    depth, i = 0, start
    while i < len(text):
        ch = text[i]
        if ch == '"':
            i = _string_end(text, i)
        else:
            depth += _DEPTH_CHANGE.get(ch, 0)
            if ch == "}" and depth == 0:
                return i
        i += 1
    return None


def first_object(text: str) -> str:
    """The text of the first balanced `{...}` in `text`, code fences removed.

    Raises NoObject without any `{` and UnterminatedObject when it is never closed."""
    text = _FENCE.sub("", text)
    start = text.find("{")
    if start < 0:
        raise NoObject
    end = _end_of_object(text, start)
    if end is None:
        raise UnterminatedObject
    return text[start : end + 1]
