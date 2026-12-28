import hashlib
import json
import unittest
from dataclasses import replace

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


class ScopedModelCorpus(unittest.TestCase):
    def setUp(self):
        self.model = provenance.ModelCorpus(
            fingerprint="a" * 64, source="synthetic-public-corpus", revision="b" * 40,
            licence="CC0-1.0", content_sha256="c" * 64,
        )
        self.material = Material("open", "open_model_corpus", model_corpus=self.model)
        self.grant = {
            "fingerprint": self.model.fingerprint,
            "permission_use": "training",
            "stage": "pilot_pretraining",
            "expires_unix": 500,
            "model_corpus": self.model.identity(),
        }

    def document(self, entry):
        return json.dumps({"version": "princeps-long-context-grants/1", "entries": [entry]}).encode()

    def verified(self, entry, now=100):
        document = self.document(entry)
        return provenance.ModelCorpusPolicy(document, hashlib.sha256(document).hexdigest(), now)

    def test_open_model_corpus_requires_exact_authority_and_immutable_identity(self):
        policy = self.verified(self.grant)
        result = provenance.admit("open", "pilot_pretraining", catalogue(self.material), policy)
        self.assertEqual(result["ancestry"], ["open"])
        cases = (
            ("missing policy", self.material, None),
            ("substituted content", replace(self.material, model_corpus=replace(
                self.model, content_sha256="d" * 64,
            )), policy),
            ("mutable revision", replace(self.material, model_corpus=replace(
                self.model, revision="main",
            )), policy),
            ("wrong grant scope", self.material, self.verified({
                **self.grant, "permission_use": "evaluation",
            })),
            ("expired", self.material, self.verified(self.grant, now=500)),
        )
        for name, material, authorization in cases:
            with self.subTest(name=name), self.assertRaises(Ineligible):
                provenance.admit("open", "pilot_pretraining", catalogue(material), authorization)
        with self.assertRaisesRegex(Ineligible, "digest differs"):
            provenance.ModelCorpusPolicy(self.document(self.grant), "d" * 64, 100)
        for stage in ("pretraining", "pilot_development", "final_evaluation"):
            with self.subTest(stage=stage), self.assertRaises(Ineligible):
                provenance.admit("open", stage, catalogue(self.material), policy)

    def test_model_corpus_refuses_a_pinned_but_invalid_nonpilot_scope(self):
        policy = self.verified({**self.grant, "permission_use": "", "stage": "pretraining"})
        with self.assertRaisesRegex(Ineligible, "permitted pilot stage"):
            provenance.admit("open", "pretraining", catalogue(self.material), policy)

    def test_public_corpus_category_cannot_hide_teacher_or_transitive_origin(self):
        policy = self.verified(self.grant)
        for origin in ("teacher_output", "distillation_target", "ratio", "model_written", "legacy_emperor"):
            source = Material("source", origin)
            derived = replace(self.material, parents=("source",))
            with self.subTest(origin=origin), self.assertRaises(Ineligible):
                provenance.admit("open", "pilot_pretraining", catalogue(source, derived), policy)
        disguise = Material("disguise", "independent_synthetic", ("open",))
        with self.assertRaisesRegex(Ineligible, "conceals"):
            provenance.admit("disguise", "pilot_pretraining", catalogue(disguise, self.material), policy)


if __name__ == "__main__":
    unittest.main()
