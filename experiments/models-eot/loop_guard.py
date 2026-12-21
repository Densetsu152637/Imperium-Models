"""A port of Imperium's loop guard to the lines of one generated reply.

Source rule: ``crates/imperium-engine/src/loop_guard.rs`` in Densetsu152637/Imperium-AI
at commit 1770b5cd104f9546fa00a174414a8cc89d032780, with the defaults
``loop_repeat_limit = 3`` and ``loop_window = 12``. PROTOCOL.md states the mapping
and how it differs from the source.
"""

from collections import deque


REPEAT_LIMIT = 3
WINDOW = 12
MAX_PERIOD = 8
LABEL_CHARS = 100
NUDGE = "nudge"
STOP = "stop"


def nudge_text(what):
    """The notice Imperium sends on a first detection, word for word."""
    return (
        f"<loop-notice>Loop guard: {what}. You are repeating yourself without making "
        "progress. Change your approach, or finish and report what you have."
        "</loop-notice>"
    )


def _label(line):
    return line if len(line) <= LABEL_CHARS else line[:LABEL_CHARS] + "..."


class LoopGuard:
    """One turn's watch. Each non-empty line plays the part of an observing call."""

    def __init__(self):
        self.lines = deque(maxlen=max(WINDOW, MAX_PERIOD * REPEAT_LIMIT))
        self.nudged = False
        self.quiet = 0

    def observe(self, line):
        """Record a finished line and return ``(NUDGE | STOP, description)`` or None."""
        line = line.strip()
        if not any(character.isalnum() for character in line):
            return None
        repeats_last = bool(self.lines) and self.lines[-1] == line
        novel = line not in self.lines
        self.lines.append(line)
        if repeats_last:
            self.quiet = 0
        elif novel:
            self.quiet += 1
            if self.quiet >= max(WINDOW, MAX_PERIOD + 1):
                self.nudged = False
        what = self._same_line() or self._cycle()
        if what is None:
            return None
        self.lines.clear()
        self.quiet = 0
        verdict = STOP if self.nudged else NUDGE
        self.nudged = True
        return verdict, what

    def _same_line(self):
        recent = list(self.lines)[::-1][:WINDOW]
        count = 0
        for line in recent:
            if line != recent[0]:
                break
            count += 1
        if count < REPEAT_LIMIT:
            return None
        return f'the same line "{_label(recent[0])}" {count} times in a row'

    def _cycle(self):
        lines = list(self.lines)
        for period in range(2, MAX_PERIOD + 1):
            span = period * REPEAT_LIMIT
            if len(lines) < span:
                return None
            tail = lines[-span:]
            repeating = all(tail[i] == tail[i - period] for i in range(period, span))
            if repeating and len(set(tail[:period])) > 1:
                return f"a cycle of {period} lines repeated {REPEAT_LIMIT} times"
        return None


class LineWatch:
    """Feed generated token IDs to a guard, one decoded line at a time."""

    def __init__(self, decode, close):
        self.decode = decode
        self.close = close
        self.guard = LoopGuard()
        self.pieces = {}

    def scan(self, ids):
        """Return ``(index, verdict, what)`` for the first detection in ``ids``, or None.

        A line ends at a token containing a newline, at the closing-thinking token or at
        the end of ``ids``. The guard keeps its history between calls.
        """
        start = 0
        for index, token in enumerate(ids):
            if token not in self.pieces:
                self.pieces[token] = self.decode([token])
            boundary = token == self.close or "\n" in self.pieces[token]
            if not boundary and index != len(ids) - 1:
                continue
            end = index if token == self.close else index + 1
            found = self.guard.observe(self.decode(list(ids[start:end]))) if end > start else None
            start = index + 1
            if found is not None:
                return index, found[0], found[1]
        return None
