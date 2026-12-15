"""Finding the first JSON object in a model's answer, whatever prose or code fences surround it."""

import re


class NoObject(ValueError):
    """The text holds no `{`."""


class UnterminatedObject(ValueError):
    """The first `{` is never balanced by a `}`."""


_FENCE = re.compile(r"```(?:json)?")


def _end_of_object(text: str, start: int) -> int | None:
    """The index of the `}` that closes the object opened at `start`, or None.

    Braces inside strings do not count; a backslash escapes the next character in a string."""
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            escaped, in_string = _in_string(ch, escaped)
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _in_string(ch: str, escaped: bool) -> tuple[bool, bool]:
    """(escaped, still in string) after `ch` inside a JSON string."""
    if escaped:
        return False, True
    if ch == "\\":
        return True, True
    return False, ch != '"'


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
