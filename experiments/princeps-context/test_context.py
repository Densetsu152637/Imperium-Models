"""Synthetic checks of the cases, pins and gates. A word counter stands in for the tokenizer."""

import json
import tempfile
import unittest
from pathlib import Path

import cases
import gates

PINS = cases.load_pins()


def words(text: str) -> int:
    return len(text.split())


class Cases(unittest.TestCase):
    def test_development_export_is_frozen(self):
        data = cases.export_bytes(cases.DEVELOPMENT_SEED, PINS)
        self.assertEqual(cases.digest(data), PINS["development_export_sha256"])

    def test_every_family_and_stratum_has_its_paired_variants(self):
        all_cases = cases.recipes(cases.DEVELOPMENT_SEED, PINS)
        cells = {(c["family"], c["stratum"], c["variant"]) for c in all_cases}
        self.assertEqual(len(cells), len(cases.FAMILIES) * len(PINS["strata"]) * 3)
        self.assertEqual(len({c["case_id"] for c in all_cases}), len(all_cases))
        self.assertEqual(set(cases.FAMILIES), set(PINS["minimum_exact_accuracy"]))
        self.assertEqual(set(PINS["strata"]), set(PINS["latency"]["prefill_seconds_maximum"]))
        self.assertEqual(PINS["strata"]["native_1m"], PINS["native_minimum_input_tokens"])
        self.assertLessEqual(set(cases.VARIANTS[1:]), set(PINS["paired_controls"]))

    def test_no_case_is_a_single_key_lookup(self):
        for case in cases.recipes(cases.DEVELOPMENT_SEED, PINS):
            needed = 2 if case["variant"] == "evidence_removed" else 3
            self.assertGreaterEqual(len(case["planted"]), needed, case["case_id"])
            if case["variant"] == "main":
                places = [item["at"] for item in case["planted"]]
                self.assertGreater(max(places) - min(places), 0.5, case["case_id"])

    def test_materialised_length_order_and_dispersion(self):
        for family in cases.FAMILIES:
            case = cases.recipe(cases.DEVELOPMENT_SEED, family, 0, "short_2k", "main", PINS)
            text, tokens = cases.materialise(case, words)
            self.assertEqual(tokens, words(text))
            self.assertGreaterEqual(tokens, 2048)
            self.assertLess(tokens, 2048 + 64)
            offsets = [text.index(item["text"]) / len(text) for item in case["planted"]]
            for offset, item in zip(offsets, case["planted"]):
                self.assertAlmostEqual(offset, item["at"], delta=0.05)
            self.assertTrue(text.endswith(case["question"]))
            filler = [line for line in text.splitlines() if line.startswith("Log ")]
            self.assertEqual(len(filler), len(set(filler)))

    def test_controls_pair_with_the_main_case(self):
        for family in cases.FAMILIES:
            main, near, gone = (
                cases.recipe("s", family, 1, "native_1m", variant, PINS) for variant in cases.VARIANTS
            )
            short = cases.recipe("s", family, 1, "short_2k", "main", PINS)
            texts = [item["text"] for item in main["planted"]]
            self.assertEqual(texts, [item["text"] for item in short["planted"]])
            self.assertEqual(texts, [item["text"] for item in near["planted"]])
            self.assertEqual(main["expected"], near["expected"])
            self.assertEqual(len(gone["planted"]), len(texts) - 1)
            self.assertEqual(gone["expected"], cases.UNKNOWN)
            self.assertTrue(cases.score(main, f" {main['expected']}\n"))
            self.assertFalse(cases.score(main, main["expected"][:-1]))

    def test_edited_pins_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "pins.json")
            edited = dict(PINS, protected_short_regression_points=20)
            path.write_text(json.dumps(edited), encoding="utf-8")
            with self.assertRaises(ValueError):
                cases.load_pins(path)

    def test_final_tasks_stay_outside(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            cases.final_seed(cases.HERE / "seed.txt", PINS)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "seed.txt")
            path.write_text("held-by-custodian", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "commitment"):
                cases.final_seed(path, PINS)
            committed = dict(
                PINS, final_seed_commitment_sha256=cases.digest(b"held-by-custodian")
            )
            self.assertEqual(cases.final_seed(path, committed), "held-by-custodian")


class Gates(unittest.TestCase):
    RUN = {
        "measured_on_card": True,
        "native_input_tokens": 1_000_000,
        "answer_tokens": 32_768,
        "outcome": "completed",
    }

    def test_accounting_opens_no_gate(self):
        for receipts in (
            {},
            {"deployment_shape_run": dict(self.RUN, measured_on_card=False)},
            {"deployment_shape_run": dict(self.RUN, native_input_tokens=999_999)},
            {"deployment_shape_run": dict(self.RUN, answer_tokens=0)},
        ):
            for stage in ("full_training", "release"):
                with self.assertRaises(PermissionError):
                    gates.authorize(stage, receipts)

    def test_release_also_needs_trained_quality(self):
        receipts = {"deployment_shape_run": self.RUN}
        gates.authorize("full_training", receipts)
        with self.assertRaises(PermissionError):
            gates.authorize("release", receipts)
        gates.authorize("release", dict(receipts, trained_quality={"node": "N-9", "verdict": "pass"}))


if __name__ == "__main__":
    unittest.main()
