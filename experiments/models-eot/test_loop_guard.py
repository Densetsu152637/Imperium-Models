"""The line port of the loop rule, calibration labels and the prompt sets."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from calibration import label_positions
from evaluation import load_manifest
from loop_guard import NUDGE, STOP, LineWatch, LoopGuard, nudge_text
from prompts import ONLY, RECHECK, SIZES, build_splits


def verdicts(guard, lines):
    return [found[0] for found in map(guard.observe, lines) if found]


class LoopGuardTest(unittest.TestCase):
    def test_third_repeat_nudges_and_the_next_three_stop(self):
        guard = LoopGuard()
        self.assertEqual(verdicts(guard, ["wait"] * 2), [])
        self.assertEqual(verdicts(guard, ["wait"]), [NUDGE])
        self.assertEqual(verdicts(guard, ["wait"] * 3), [STOP])

    def test_cycles_of_two_to_eight_lines(self):
        for period in (2, 5, 8):
            lines = [f"step {i}" for i in range(period)] * 3
            self.assertEqual(verdicts(LoopGuard(), lines[:-1]), [])
            self.assertEqual(verdicts(LoopGuard(), lines), [NUDGE])
        self.assertEqual(verdicts(LoopGuard(), [f"step {i}" for i in range(9)] * 3), [])

    def test_progress_and_punctuation_lines_do_not_count(self):
        self.assertEqual(verdicts(LoopGuard(), [f"line {i}" for i in range(100)]), [])
        self.assertEqual(verdicts(LoopGuard(), ["}", "", "---"] * 5), [])
        self.assertEqual(verdicts(LoopGuard(), ["wait", "}", "wait", "", "wait"]), [NUDGE])

    def test_warning_expires_after_twelve_new_lines(self):
        guard = LoopGuard()
        lines = ["a"] * 3 + [f"new {i}" for i in range(12)] + ["a"] * 3
        self.assertEqual(verdicts(guard, lines), [NUDGE, NUDGE])

    def test_nudge_is_the_source_text(self):
        self.assertEqual(
            nudge_text("x"),
            "<loop-notice>Loop guard: x. You are repeating yourself without making progress. "
            "Change your approach, or finish and report what you have.</loop-notice>",
        )

    def test_watch_reports_the_token_that_completes_the_repeat(self):
        words = {1: "wa", 2: "it\n", 3: "wait", 8: "</think>"}
        watch = LineWatch(lambda ids: "".join(words[i] for i in ids), close=8)
        self.assertEqual(watch.scan([1, 2, 1, 2, 1, 2, 1, 2])[:2], (5, NUDGE))
        closing = LineWatch(watch.decode, close=8)
        self.assertEqual(closing.scan([1, 2, 1, 2, 3, 8])[0], 5)


class CalibrationLabelTest(unittest.TestCase):
    def test_positions_follow_the_protocol(self):
        closed = [1] * 200 + [8] + [2] * 40
        early, tail, post = label_positions(closed, 8, 100)
        self.assertEqual(early, list(range(32)))
        self.assertEqual(tail, list(range(136, 200)))
        self.assertEqual(post, list(range(201, 233)))
        self.assertEqual(label_positions(closed, 8, None)[1], [])
        self.assertEqual(label_positions([1] * 40, 8, None), (early, list(range(32, 40)), []))


class PromptSetTest(unittest.TestCase):
    def test_sets_have_the_fixed_sizes_and_do_not_overlap(self):
        splits = build_splits()
        self.assertEqual({k: len(v) for k, v in splits.items()}, SIZES)
        self.assertEqual(splits, build_splits())
        prompts = [c.prompt.casefold() for cases in splits.values() for c in cases]
        self.assertEqual(len(prompts), len(set(prompts)))
        ids = [c.id for cases in splits.values() for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        for name in ("validation", "retention", "heldout"):
            self.assertTrue(all(case.answer for case in splits[name]))

    def test_validation_provokes_rechecking_and_shares_no_question(self):
        splits = build_splits()
        self.assertTrue(all(RECHECK in case.prompt for case in splits["validation"]))

        def questions(name):
            return {c.prompt.replace(ONLY, "").replace(f" {RECHECK}", "") for c in splits[name]}

        for name in ("calibration", "loop", "retention", "heldout"):
            self.assertFalse(questions("validation") & questions(name), name)

    def test_generated_sets_pass_the_manifest_checks(self):
        splits = build_splits()
        heldout = splits.pop("heldout")
        splits["retention"] += heldout
        content = json.dumps({k: [asdict(c) for c in v] for k, v in splits.items()}).encode()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_bytes(content)
            load_manifest(path, hashlib.sha256(content).hexdigest())


if __name__ == "__main__":
    unittest.main()
