"""Run the three-arm comparison against a tiny scripted model."""

import json
import unittest
from unittest.mock import patch

import numpy as np

import comparison
from comparison import run_comparison, verdict
from prompts import RECHECK, SIZES, build_splits


LOOP_LINE, PLAIN_LINE, CLOSE, EOS, BRIDGE = 1, 2, 8, 9, 7
BUDGET = 200


class ScriptedModel:
    """Loops on looping prompts until the row is edited; answers plain ones."""

    close = CLOSE
    eos = frozenset({EOS})

    def __init__(self, splits, *, edit_helps=True, zero_gaps=False, loops=True):
        self.cases = [case for cases in splits.values() for case in cases]
        self.index = {case.prompt: i for i, case in enumerate(self.cases)}
        self.edit_helps = edit_helps
        self.zero_gaps = zero_gaps
        self.loops = loops
        self.intact = True
        self.fail_when = lambda case, row, context: False
        self.calls = []

    def prompt_ids(self, prompt):
        return [1000 + self.index[prompt]]

    def encode_text(self, text):
        return [BRIDGE]

    def decode(self, ids):
        words = {LOOP_LINE: "wait\n", PLAIN_LINE: "ok\n", CLOSE: "</think>"}
        return "".join(words.get(i) or self.cases[i - 2000].answer for i in ids)

    def generate_ids(self, context_ids, *, max_tokens, seed, row=None):
        number = context_ids[0] - 1000
        case = self.cases[number]
        self.calls.append((case.id, seed, max_tokens, len(context_ids) > 1))
        if self.fail_when(case, row, context_ids):
            raise RuntimeError("out of memory")
        edited = self.edit_helps and row is not None and row.any()
        split = case.id.split("-")[0]
        stuck = self.loops and not edited and (
            split in {"calibration", "loop"} or (split == "validation" and RECHECK in case.prompt and number % 2)
        )
        if stuck:
            closes = split == "calibration" and number % 2 == 0
            ending = [CLOSE, PLAIN_LINE, EOS] if closes else []
            return ([LOOP_LINE] * max_tokens)[: max_tokens - len(ending)] + ending
        answer = [2000 + number] if case.answer else [PLAIN_LINE]
        return [PLAIN_LINE, CLOSE, *answer, EOS]

    def restored(self):
        return self.intact

    def row(self):
        return np.zeros(3)

    def probe(self, prompt, completion_ids, positions):
        end = completion_ids.index(CLOSE) if CLOSE in completion_ids else len(completion_ids)
        states = []
        for position in positions:
            kind = 0 if position < 32 else 2 if position > end else 1
            state = 0.1 * np.sin(position * np.arange(1.0, 4.0))
            state[kind] += 1
            states.append(state)
        gaps = np.zeros if self.zero_gaps else np.ones
        return np.array(states), gaps(len(positions))


@patch.object(comparison, "MAX_TOKENS", BUDGET)
class ComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = build_splits()

    def run_with(self, splits=None, **options):
        splits = splits or self.splits
        model = ScriptedModel(splits, **options)
        return run_comparison(model, splits), model

    def test_three_arms_share_cases_seeds_and_budget(self):
        report, model = self.run_with()
        self.assertEqual((report["status"], report["verdict"]), ("qualified", "reproduced"))
        self.assertEqual(report["edit"]["status"], "accepted")
        json.dumps(report, allow_nan=False)
        baseline, edited, guard = (report["arms"][name] for name in comparison.ARMS)
        self.assertEqual(set(baseline["cases"]), set(guard["cases"]))
        self.assertEqual(set(baseline["cases"]), set(edited["cases"]))
        self.assertEqual(len(baseline["cases"]), SIZES["loop"] + SIZES["heldout"])
        self.assertEqual((baseline["loop_rate"], edited["loop_rate"]), (1, 0))
        self.assertEqual(baseline["mean_thinking_tokens"], BUDGET)
        self.assertEqual(baseline["capped_rate"], 1)
        self.assertEqual(edited["mean_thinking_tokens"], 1)
        self.assertEqual(
            [arm["heldout_accuracy"] for arm in (baseline, edited, guard)], [1, 1, 1]
        )
        first_turns = [c for c in model.calls if c[0] == "loop-000" and not c[3]]
        self.assertEqual(len(first_turns), 3)
        self.assertEqual(len(set(first_turns)), 1)

    def test_guard_nudges_once_then_stops_within_the_budget(self):
        report, _ = self.run_with()
        row = report["arms"]["loop_guard"]["cases"]["loop-000"]
        self.assertEqual(row["thinking_tokens"], 6)
        self.assertTrue(row["stopped_by_guard"] and row["looped"])
        self.assertFalse(row["capped"])

    def test_useless_edit_is_rejected_and_not_reproduced(self):
        report, _ = self.run_with(edit_helps=False)
        self.assertEqual(report["edit"]["status"], "rejected")
        self.assertEqual(report["verdict"], "not reproduced")

    def test_solver_refusal_is_an_abstention(self):
        report, _ = self.run_with(zero_gaps=True)
        self.assertEqual(report["edit"]["status"], "abstained")
        self.assertEqual((report["status"], report["verdict"]), ("qualified", "not reproduced"))
        self.assertEqual(len(report["edit"]["subset_probe"]), 5)
        self.assertFalse(any(row["solved"] for row in report["edit"]["subset_probe"]))

    def assert_unqualified(self, report, reason):
        self.assertEqual((report["status"], report["verdict"]), ("not_qualified", None))
        self.assertIn(reason, " ".join(report["reasons"]))

    def test_failure_in_an_arm_leaves_the_run_unqualified(self):
        model = ScriptedModel(self.splits)
        model.fail_when = lambda case, row, context: BRIDGE in context
        report = run_comparison(model, self.splits)
        self.assert_unqualified(report, "out of memory")
        self.assertEqual(set(report["arms"]), {"baseline", "edited"})

    def test_unrestored_head_leaves_the_run_unqualified(self):
        model = ScriptedModel(self.splits)
        model.intact = False
        self.assert_unqualified(run_comparison(model, self.splits), "not restored")

    def test_short_sample_is_never_qualified(self):
        short = {name: cases[:4] for name, cases in self.splits.items()}
        report, _ = self.run_with(short)
        self.assert_unqualified(report, "Sample sizes")

    def test_no_repetitive_tail_cannot_test_the_edit(self):
        report, _ = self.run_with(loops=False)
        self.assert_unqualified(report, "repetitive tail")


class VerdictTest(unittest.TestCase):
    def test_fixed_rule(self):
        def arm(accuracy, loop, thinking):
            return {
                "heldout_accuracy": accuracy, "loop_rate": loop,
                "mean_thinking_tokens": thinking,
            }

        base = arm(0.80, 0.30, 1000)
        for status, edited, expected in [
            ("accepted", arm(0.78, 0.20, 900), "reproduced"),
            ("accepted", arm(0.80, 0.20, 901), "partly reproduced"),
            ("accepted", arm(0.80, 0.21, 900), "partly reproduced"),
            ("accepted", arm(0.80, 0.30, 1000), "not reproduced"),
            ("accepted", arm(0.77, 0.00, 10), "not reproduced"),
            ("rejected", arm(0.80, 0.00, 10), "not reproduced"),
        ]:
            with self.subTest(status=status, edited=edited):
                self.assertEqual(verdict(status, base, edited), expected)


if __name__ == "__main__":
    unittest.main()
