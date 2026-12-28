"""Cross a real completed-span boundary on a rejected N-PAIR branch."""

import sys
import unittest
from copy import copy
from pathlib import Path

import numpy as np

import causal
from pairs import SPAN
from test_causal import VOCAB, ids, model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "princeps-verify"))
from pair_reference import PairPrefix, PairSnapshot, serial_choice, verify


def framed(ids_: list[int]) -> list[int]:
    """Interleave framing IDs and end with one before generating."""
    return [token for i, value in enumerate(ids_) for token in (i % 16, value)] + [3]


def independent_greedy(target: causal.Model, span: causal.SpanState) -> int:
    logits = target.logits([span])[0][-1]
    return max(range(causal.CONTROL_IDS, VOCAB), key=lambda index: (logits[index], -index))


def wrong_closer(target: causal.Model, before: list[int], correct: int) -> int:
    """Plant an ID that changes the first span's last synthesized feature row."""
    expected = target.span_feature([*before, correct])[-1]
    for token in range(causal.CONTROL_IDS, VOCAB):
        if token != correct and not np.array_equal(
            expected, target.span_feature([*before, token])[-1]
        ):
            return token
    raise AssertionError("the wrong closer must disturb the last row of the first span")


class PairVerification(unittest.TestCase):
    def assert_prefix(
        self, target: causal.Model, got: PairPrefix, want: causal.SpanState, position: int
    ) -> None:
        self.assertEqual(got.position, position)
        self.assertEqual(got.span.save(), want.save())
        self.assertEqual(got.span.spans(), want.spans())
        np.testing.assert_array_equal(target.features(got.span), target.features(want))
        np.testing.assert_array_equal(target.logits([got.span])[0], target.logits([want])[0])

    def run_cut(self, start: int) -> None:
        target = model()
        prompt = framed(ids(start))
        base = PairPrefix(prompt, limit=104)
        reference = causal.SpanState(prompt)
        self.assert_prefix(target, base, reference, len(prompt))

        accepted = []
        dirty = base.fork()
        if start == 30:
            token = independent_greedy(target, reference)
            accepted.append(token)
            reference.commit([token])
            partial = verify(target, base, accepted, budget=1)
            self.assertEqual(partial.tokens, tuple(accepted))
            self.assertEqual(partial.accepted, 1)
            dirty = partial.prefix
        absolute = len(prompt) + len(accepted)
        self.assert_prefix(target, dirty, reference, absolute)
        self.assertEqual(dirty.span.spans(), [])
        before_close = dirty.snapshot()
        correct = independent_greedy(target, reference)
        wrong = wrong_closer(target, reference.save(), correct)
        suffix = ids(33, seed=29)
        dirty.push(wrong)
        for token in suffix:
            dirty.push(token)
        self.assertEqual(len(dirty.span.ids), 65)
        self.assertEqual(len(dirty.span.spans()), 2)

        # The first span closes at SPAN - 1. Its last synthesized row is visible
        # at 2 * SPAN - 2, immediately before the next span takes over.
        right_span = causal.SpanState([*reference.save(), correct, *suffix])
        self.assertNotEqual(dirty.span.spans()[0], right_span.spans()[0])
        feature_at = 2 * SPAN - 2
        self.assertFalse(np.array_equal(
            target.features(dirty.span)[feature_at], target.features(right_span)[feature_at]
        ))
        self.assertFalse(np.array_equal(
            target.logits([dirty.span])[0][SPAN - 1], target.logits([right_span])[0][SPAN - 1]
        ))

        dirty.restore(before_close)
        self.assert_prefix(target, dirty, reference, absolute)
        check = verify(target, base, [*accepted, wrong, *suffix], budget=64)
        self.assertEqual(check.tokens, (*accepted, correct))
        self.assertEqual(check.accepted, len(accepted))
        self.assertEqual(base.span.save(), causal.SpanState(prompt).save())

        # Resume both the explicit restore and isolated verification from the corrected
        # prefix. Compare the next decoder choices at both boundaries and every other step.
        dirty.push(correct)
        reference.commit([correct])
        verified = check.prefix
        self.assert_prefix(target, verified, reference, absolute + 1)
        self.assert_prefix(target, dirty, reference, absolute + 1)
        for count in range(33, 66):
            token = independent_greedy(target, reference)
            self.assertEqual(serial_choice(target, verified), token)
            self.assertEqual(serial_choice(target, dirty), token)
            row = verify(target, verified, [token], budget=1)
            self.assertEqual(row.tokens, (token,))
            self.assertEqual(row.accepted, 1)
            verified = row.prefix
            dirty.push(token)
            reference.commit([token])
            if count in (33, 63, 64, 65):
                self.assert_prefix(target, verified, reference, absolute + count - 31)
                self.assert_prefix(target, dirty, reference, absolute + count - 31)
                self.assertEqual(len(verified.span.spans()), count // 32)

    def test_rejects_the_first_span_closer_then_replays_both_boundaries(self) -> None:
        for start in (30, 31):
            with self.subTest(accepted_prefix=31 - start):
                self.run_cut(start)

    def test_refuses_malformed_inputs_before_publishing_a_pair_prefix(self) -> None:
        target = model()
        prefix = PairPrefix(framed(ids(31)), limit=100)
        saved = (prefix.position, prefix.span.save())
        with self.assertRaisesRegex(ValueError, "proposal token"):
            verify(target, prefix, [independent_greedy(target, prefix.span), VOCAB], budget=2)
        with self.assertRaisesRegex(ValueError, "budget"):
            verify(target, prefix, [], budget=-1)
        self.assertEqual((prefix.position, prefix.span.save()), saved)

    def test_only_the_current_owned_checkpoint_can_rewind_a_pair_prefix(self) -> None:
        text = ids(33)
        prompt = framed(text[:31])
        prefix = PairPrefix(prompt, limit=100)
        stale = prefix.snapshot()
        current = prefix.snapshot()
        fork = prefix.fork()
        other = PairPrefix(framed(ids(31, seed=2)), limit=100)
        prefix.push(text[31])
        fork.push(text[32])
        shown = (prefix.position, prefix.span.save())
        copied = copy(prefix)
        self.assertEqual((copied.position, copied.span.save()), shown)
        self.assertEqual(copied.limit, prefix.limit)
        copied.push(text[32])
        copied_after_push = (shown[0] + 1, [*shown[1], text[32]])
        self.assertEqual((copied.position, copied.span.save()), copied_after_push)
        self.assertEqual((prefix.position, prefix.span.save()), shown)
        with self.assertRaisesRegex(ValueError, "verification rewind"):
            copied.restore(current)
        self.assertEqual((copied.position, copied.span.save()), copied_after_push)
        self.assertEqual((prefix.position, prefix.span.save()), shown)
        for invalid in (stale, PairSnapshot(), fork.snapshot(), other.snapshot()):
            with self.assertRaisesRegex(ValueError, "verification rewind"):
                prefix.restore(invalid)
            self.assertEqual((prefix.position, prefix.span.save()), shown)
        with self.assertRaisesRegex(ValueError, "verification rewind"):
            fork.restore(current)
        self.assertEqual(fork.span.save(), [*text[:31], text[32]])

        prefix.restore(current)
        self.assertEqual((prefix.position, prefix.span.save()), (len(prompt), text[:31]))
        prefix.push(text[32])
        with self.assertRaisesRegex(ValueError, "verification rewind"):
            prefix.restore(current)
        self.assertEqual(prefix.span.save(), [*text[:31], text[32]])
        for empty in ([], [2, 3]):
            with self.assertRaises(ValueError):
                PairPrefix(empty, limit=100)

    def test_rewind_validates_the_current_prefix_before_replacing_state(self) -> None:
        prefix = PairPrefix(framed(ids(31)), limit=100)
        checkpoint = prefix.snapshot()
        with self.assertRaisesRegex(ValueError, "verification rewind"):
            prefix.restore(checkpoint)
        prefix.push(ids(1, seed=7)[0])
        # Plant drift behind the saved cursor without altering position.
        prefix.span.ids[0] = (prefix.span.ids[0] - 15) % (VOCAB - 16) + 16
        before = (prefix.position, prefix.span.save())
        with self.assertRaisesRegex(ValueError, "verification rewind"):
            prefix.restore(checkpoint)
        self.assertEqual((prefix.position, prefix.span.save()), before)
        prefix.span.ids[0] = 0
        with self.assertRaisesRegex(ValueError, "verification checkpoint"):
            prefix.snapshot()
