import unittest

import fingerprint
import provenance
from provenance import Ineligible, Material

EMPEROR = (
    "The Emperor delegates the harbour survey to two Consuls.\n"
    "The Emperor merges their reports and names every disagreement."
)
RENAMED = EMPEROR.replace("Emperor", "Monarch").replace("Consuls", "Envoys")
WORKER_TRACE = (
    "worker one opened the tide table and copied the noon value.\n"
    "worker two checked the value against the printed almanac.\n"
    "worker three reported the agreed value to the chooser."
)
REORDERED = "\n".join(reversed(WORKER_TRACE.split("\n")))
EXPLANATION = "This clause matters because the tenant loses the renewal right without notice."
GENERAL = "High water at the north pier arrives before noon each spring."


def catalogue(*materials):
    return {material.identifier: material for material in materials}


class Provenance(unittest.TestCase):
    def setUp(self):
        self.catalogue = catalogue(
            Material("general", "independent_human"),
            Material("rendering", "ratio", ("general",), "rendering"),
            Material("teacher", "teacher_output"),
            Material("targets", "distillation_target"),
            Material("explanation", "model_written"),
            Material("cleaned", "independent_human", ("teacher",)),
            Material("mystery", "scraped"),
            Material("orphan", "independent_human", ("lost",)),
            *(Material(kind, "independent_human", artifact=kind)
              for kind in ("prompt", "profile", "program", "trace")),
        )
        self.reserved = [fingerprint.lines(text) for text in (EMPEROR, WORKER_TRACE, EXPLANATION)]

    def test_forbidden_origins_are_refused_at_every_training_stage(self):
        refused = ("rendering", "teacher", "targets", "explanation", "cleaned", "mystery",
                   "orphan", "prompt", "profile", "program", "trace")
        for stage in provenance.TRAINING_STAGES:
            for name in refused:
                with self.subTest(stage=stage, name=name), self.assertRaises(Ineligible):
                    provenance.admit(name, stage, self.catalogue)

    def test_general_source_stays_separate_from_its_ratio_rendering(self):
        for stage in provenance.TRAINING_STAGES:
            self.assertEqual(
                provenance.admit("general", stage, self.catalogue)["ancestry"], ["general"]
            )
        provenance.admit("rendering", "final_evaluation", self.catalogue)
        with self.assertRaises(Ineligible):
            provenance.admit("teacher", "final_evaluation", self.catalogue)

    def test_nothing_is_read_before_the_metadata_passes(self):
        read = []
        with self.assertRaises(Ineligible):
            provenance.load("teacher", "tuning", self.catalogue, read.append)
        self.assertEqual(read, [])

    def test_renamed_emperor_explanations_and_reordered_traces_are_caught(self):
        honest_looking = catalogue(Material("item", "independent_synthetic"))
        for name, text in (("renamed", RENAMED), ("explanation", EXPLANATION),
                           ("reordered", REORDERED)):
            with self.subTest(name), self.assertRaises(Ineligible):
                provenance.load("item", "tokenizer", honest_looking, lambda _, found=text: found, self.reserved)
        text, _ = provenance.load(
            "item", "tokenizer", honest_looking, lambda _: GENERAL, self.reserved
        )
        self.assertEqual(text, GENERAL)

    def test_upstream_weight_gaps_must_be_disclosed(self):
        silent = catalogue(Material("weights", "open_checkpoint"))
        with self.assertRaisesRegex(Ineligible, "disclose"):
            provenance.admit("weights", "adaptation", silent)
        disclosed = catalogue(Material(
            "weights", "open_checkpoint", upstream_known=("public-base",),
            upstream_gaps=("pretraining crawl filters unpublished",),
        ))
        self.assertEqual(
            provenance.admit("weights", "adaptation", disclosed)["upstream_gaps"],
            ["pretraining crawl filters unpublished"],
        )


if __name__ == "__main__":
    unittest.main()
