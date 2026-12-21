"""Synthetic completion traces for the paired evaluation adapter."""

import unittest
from functools import partial
from unittest.mock import Mock

import numpy as np

from evaluation import Case, Outcome, paired_report, score_vectors
from fisher_gate import verify_edit
from token_scoring import TokenScorer


class TokenScoringTest(unittest.TestCase):
    def setUp(self):
        self.detect = Mock(return_value=False)
        self.scorer = TokenScorer(
            close=8, eos=frozenset({9, 10}), decode=Mock(return_value=" Yes\n"),
            detect=self.detect,
        )
        self.case = Case("r", "Retention", "Yes")

    def test_three_generators_share_budget_seeds_and_detector(self):
        splits = {
            "validation": [Case("a", "First", "Yes"), Case("b", "Second", "yes")],
            "loop": [Case("l", "Loop")],
            "retention": [self.case],
        }
        baseline = Mock(return_value=[1, 1, 9])
        edited = Mock(return_value=[1, 8, 2, 10])
        guard = Mock(return_value=[8, 2])
        self.detect.side_effect = lambda ids: ids == (1, 1)
        report = paired_report(
            splits, self.scorer.runner(baseline), self.scorer.runner(edited),
            self.scorer.runner(guard), seed=11, max_tokens=4,
        )
        self.assertEqual(baseline.call_args_list, edited.call_args_list)
        self.assertEqual(baseline.call_args_list, guard.call_args_list)
        self.assertEqual(guard.call_count, 2)
        self.assertEqual(guard.call_args.args, ("Retention",))
        self.assertEqual(guard.call_args.kwargs["max_tokens"], 4)
        self.assertEqual(self.detect.call_count, 6)
        self.assertEqual(report["baseline"]["loop"]["loop_rate"], 1)
        self.assertEqual(report["baseline"]["retention"]["accuracy"], 0)
        self.assertEqual(report["edited"]["loop"]["mean_thinking_tokens"], 1)
        self.assertIsNone(report["edited"]["loop"]["cases"]["l"].correct)
        self.assertEqual(report["loop_guard"]["loop"]["mean_thinking_tokens"], 0)
        self.assertEqual(report["loop_guard"]["retention"]["accuracy"], 1)

        scores = score_vectors(splits, self.scorer.runner(edited), seed=11, max_tokens=4)
        self.assertEqual(scores, ([True, False], [True]))
        self.assertEqual(edited.call_args, guard.call_args)
        self.scorer.decode.assert_called_with([2])

    def test_verify_edit_keeps_target_gain_only_when_retention_survives(self):
        splits = {
            "validation": [Case("a", "First", "Yes"), Case("b", "Second", "Yes")],
            "retention": [self.case],
        }

        def generate(prompt, *, row, seed, max_tokens):
            # The first weight closes target traces. The second disrupts retention.
            if prompt == self.case.prompt:
                return [8, 2, 9] if row[1] == 0 else [1, 1, 9]
            return [1, 8, 2, 9] if row[0] > 0 else [1, 1, 1, 9]

        def score(head):
            run = self.scorer.runner(partial(generate, row=head[0]))
            return score_vectors(splits, run, seed=11, max_tokens=4)

        for delta, keep, change in [([1, 0], True, 0.0), ([1, 1], False, -1.0)]:
            with self.subTest(delta=delta):
                head = np.zeros(2)[None, :]
                accepted, gain, _, retention_change = verify_edit(head, 0, delta, score)
                self.assertEqual(accepted, keep)
                self.assertEqual(gain, 1.0)
                self.assertEqual(retention_change, change)
                np.testing.assert_array_equal(head[0], delta if keep else [0, 0])

    def test_incomplete_or_missing_answer_is_wrong(self):
        for ids, count in [([], 0), ([2, 9], 1), ([1, 2], 2), ([1, 8, 10], 1)]:
            with self.subTest(ids=ids):
                run = self.scorer.runner(Mock(return_value=ids))
                self.assertEqual(run(self.case, seed=0, max_tokens=4), Outcome(False, False, count))
        self.scorer.decode.assert_not_called()

    def test_invalid_traces_and_detector_failure_abort_scoring(self):
        for ids in ([1, 2, 3], [9, 2], [-1], [False]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.scorer.runner(Mock(return_value=ids))(self.case, seed=0, max_tokens=2)
        self.detect.assert_not_called()
        run = self.scorer.runner(Mock(return_value=[1]))
        self.detect.return_value = None
        with self.assertRaisesRegex(ValueError, "boolean"):
            run(self.case, seed=0, max_tokens=2)
        self.detect.side_effect = RuntimeError("detector unavailable")
        with self.assertRaisesRegex(RuntimeError, "detector unavailable"):
            run(self.case, seed=0, max_tokens=2)
