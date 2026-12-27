import tempfile
import unittest
from pathlib import Path

import final_eval
import fixtures
import isolation
import pins

pins.scorecard_path()
from fixture import Fixture, marker  # pinned scorecard source
from inputs import InvalidEvidence


class FinalEvaluation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.records = Fixture()
        manifest = self.records.manifest
        self.options = {
            "training": set(), "tuning": set(),
            "pilot": {marker(source.content) for source in fixtures.sources()},
            "predeclared_exclusions": final_eval.exclusion_digest(manifest),
            "answers": {task: f"sealed-answer-{task}" for task in manifest["tasks"]},
            "retrieval": {"atlas": "General reference text."}, "memory": {},
        }

    def screen(self, **changes):
        paths = self.records.write(self.folder)
        return final_eval.screen(paths, **{**self.options, **changes})

    def relock(self):
        self.records.lock_manifest()

    def test_sealed_records_cover_ten_subjects_languages_and_images(self):
        receipt = self.screen()
        tasks = self.records.manifest["tasks"].values()
        self.assertEqual(receipt["subjects"], 10)
        self.assertEqual({task["subject"] for task in tasks}, set(final_eval.SUBJECTS))
        self.assertEqual({task["language"] for task in tasks}, {"en", "es", "ja"})
        self.assertEqual({task["image"] for task in tasks} - {None}, {"chart", "document"})
        self.assertNotIn("sealed-answer", str(receipt))

    def drop_tasks(self, keep):
        manifest = self.records.manifest
        gone = {name for name, task in manifest["tasks"].items() if not keep(task)}
        for name in gone:
            del manifest["tasks"][name]
        for system in manifest["systems"].values():
            for name in gone:
                system["exclusions"].pop(name, None)
        self.relock()

    def test_missing_domain_language_or_image_support_is_rejected(self):
        for reason, keep in (
            ("missing subject", lambda task: task["subject"] != "engineering"),
            ("coverage", lambda task: task["language"] != "ja"),
            ("coverage", lambda task: task["image"] != "document"),
        ):
            self.setUp()
            self.drop_tasks(keep)
            with self.subTest(reason), self.assertRaisesRegex(InvalidEvidence, reason):
                self.screen()

    def test_a_missing_task_pair_is_rejected(self):
        self.records.capture["observations"].pop()
        with self.assertRaisesRegex(InvalidEvidence, "missing outcome"):
            self.screen()

    def test_post_hoc_exclusions_are_rejected(self):
        exclusion = {"reason": "hard for this rival", "evidence": marker("late")}
        self.records.manifest["systems"]["vision-one"]["exclusions"]["software-0"] = exclusion
        with self.assertRaisesRegex(InvalidEvidence, "frozen receipt"):
            self.screen()
        self.relock()
        observations = self.records.capture["observations"]
        for row in [r for r in observations
                    if (r["unit"]["system"], r["unit"]["task"]) == ("vision-one", "software-0")]:
            observations.remove(row)
            del self.records.audit["inventory"][row["namespace"]]
        with self.assertRaisesRegex(final_eval.Disqualified, "exclusions"):
            self.screen()

    def test_an_exclusion_without_evidence_is_rejected(self):
        exclusions = self.records.manifest["systems"]["text"]["exclusions"]
        next(iter(exclusions.values()))["evidence"] = ""
        self.relock()
        with self.assertRaises(InvalidEvidence):
            self.screen()

    def test_overlap_with_training_tuning_or_pilot_is_rejected(self):
        for name in ("training", "tuning", "pilot"):
            with self.subTest(name), self.assertRaisesRegex(final_eval.Disqualified, name):
                self.screen(**{name: {marker("software-0")}})

    def test_answer_leakage_through_retrieval_or_memory_is_rejected(self):
        for store in ("retrieval", "memory"):
            with self.subTest(store), self.assertRaises(isolation.Contamination):
                self.screen(**{store: {"note": "It is sealed-answer-software-0."}})
        with self.assertRaisesRegex(final_eval.Disqualified, "one held answer"):
            self.screen(answers={})

    def test_a_leaked_persistent_memory_probe_is_rejected(self):
        row = self.records.capture["observations"][0]
        row["reset"]["probes"]["memory"] = "leaked"
        self.records.sync_inventory(row)
        with self.assertRaisesRegex(final_eval.Disqualified, "probe"):
            self.screen()


if __name__ == "__main__":
    unittest.main()
