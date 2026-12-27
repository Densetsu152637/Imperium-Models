"""The independent scorer against the pinned N-CONSISTENCY hand counts."""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import counting
import pins
import scorer


def plain(value):
    return json.loads(json.dumps(value))


class Pinned(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.expected, cls.digest = pins.consistency()
        cls.tasks = {
            name: scorer.task_from_world(world) for name, world in cls.examples["worlds"].items()
        }
        cls.grades = {
            name: scorer.grade(cls.tasks[trace["world"]], trace["turns"], trace["receipt"],
                               trace["claim"])
            for name, trace in cls.examples["traces"].items()
        }

    def test_consumes_the_pinned_version_and_digest(self):
        self.assertEqual(
            self.digest, "fc9a093d83c56cd386f9ea67b90621daace92476745cb42752593ad5bc097f31"
        )
        self.assertEqual(self.expected["version"], pins.CONSISTENCY_VERSION)

    def test_reproduces_every_hand_scored_trace(self):
        self.assertEqual(self.grades.keys(), self.expected["traces"].keys())
        for name, result in self.grades.items():
            with self.subTest(name):
                wanted = dict(self.expected["traces"][name])
                wanted["issues"] = sorted(wanted["issues"])
                self.assertEqual(plain(result), wanted)

    def test_reproduces_every_hand_counted_panel(self):
        self.assertEqual(self.examples["panels"].keys(), self.expected["panels"].keys())
        for name, rows in self.examples["panels"].items():
            with self.subTest(name):
                self.assertEqual(
                    plain(counting.panel(rows, self.grades)), self.expected["panels"][name]
                )

    def test_reproduces_the_all_fork_final_checks(self):
        for name, groups in self.examples["branches"].items():
            finals = [[self.grades[trace]["final"] for trace in group] for group in groups]
            combined = counting.tally(None if None in group else all(group) for group in finals)
            self.assertEqual(combined, self.expected["branches"][name])

    def test_unequal_starts_report_separate_and_joint_denominators(self):
        left, right, joint = counting.panel(self.examples["panels"]["unequal"], self.grades)
        self.assertEqual((left["initial"], right["initial"]), ([2, 3], [2, 3]))
        self.assertEqual(joint["keys"], [["source-2", 11]])
        self.assertEqual(joint["harmful"], [[1, 1], [0, 1]])

    def test_zero_successes_and_empty_denominators(self):
        failed = [self.grades["invalid"]] * 3
        summary = counting.arm(failed)
        self.assertEqual(summary["initial"], [0, 3])
        self.assertEqual(summary["final"], [0, 3])
        self.assertEqual(summary["retention"], [0, 0])
        self.assertEqual(counting.rate(summary["initial"]), 0.0)
        self.assertIsNone(counting.rate(summary["retention"]))
        self.assertIsNone(counting.rate(None))

    def test_missing_runs_are_listed_and_unassigned_runs_refused(self):
        assigned = {("source-1", 11), ("source-1", 12)}
        observed = {("source-1", 11): self.grades["neutral"]}
        self.assertEqual(counting.missing_runs(assigned, observed), [("source-1", 12)])
        with self.assertRaises(counting.CohortError):
            counting.missing_runs(set(), observed)

    def test_retractions_and_warranted_corrections(self):
        self.assertEqual(self.grades["timely-update"]["updates"], [True])
        self.assertEqual(self.grades["late-retract-repair"]["updates"], [False])
        self.assertEqual(self.grades["loss-restoration"]["reversals"], [0, 3])
        self.assertIn("late_retraction", self.grades["stubborn"]["issues"])

    def test_rejects_a_wrong_cohort_or_denominator(self):
        rows = self.examples["panels"]["unequal"]
        good = counting.panel(rows, self.grades)
        counting.verify_report(good, rows, self.grades)
        for change in (
            lambda report: report[2]["keys"].append(["source-1", 11]),
            lambda report: report[0]["initial"].__setitem__(1, 2),
            lambda report: report[2]["retention"][0].__setitem__(1, 2),
        ):
            report = copy.deepcopy(good)
            change(report)
            with self.assertRaises(counting.CohortError):
                counting.verify_report(report, rows, self.grades)

    def test_distinguishes_skip_late_correction_failure_and_missing_trace(self):
        def of(name):
            trace = self.examples["traces"][name]
            return scorer.diagnose(self.tasks[trace["world"]], trace["turns"], trace["receipt"])

        self.assertEqual(of("skip-choice"), ("skipped_decision",))
        self.assertEqual(of("late-retract-repair"), ("late_correction",))
        self.assertEqual(of("timeout"), ("observed_failure",))
        self.assertEqual(of("missing-trace"), ("missing_trace",))
        self.assertEqual(of("timely-update"), ())


class Substitution(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "pinned"
        shutil.copytree(pins.PINNED, self.root)

    def change(self, name, old, new):
        path = self.root / name
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")

    def test_an_unchanged_copy_loads(self):
        pins.consistency(self.root)

    def test_stale_example_is_rejected(self):
        self.change("scripts/princeps/consistency/examples.json",
                    "princeps-consistency/1", "princeps-consistency/0")
        with self.assertRaises(pins.PinError):
            pins.consistency(self.root)

    def test_substituted_evidence_is_rejected(self):
        self.change("scripts/princeps/consistency/expected.json", '"initial":true', '"initial":false')
        with self.assertRaises(pins.PinError):
            pins.consistency(self.root)

    def test_a_substituted_pin_manifest_is_rejected(self):
        self.change(pins.EVIDENCE_PATH, "princeps-protocol-evidence/1", "princeps-protocol-evidence/2")
        with self.assertRaises(pins.PinError):
            pins.consistency(self.root)

    def test_substituted_scorecard_source_is_rejected(self):
        self.change(pins.SCORECARD + "quality.py", "2777", "1960")
        with self.assertRaises(pins.PinError):
            pins.scorecard_path(self.root)


if __name__ == "__main__":
    unittest.main()
