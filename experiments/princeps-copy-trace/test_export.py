"""Matched comparisons, incomplete arms, immutable case IDs and the earlier evidence index."""
from __future__ import annotations

import copy
import json
import re
import unittest
from dataclasses import replace

from export import SHAPES, export
from fixtures import HERE, FixtureError, load_cases


def read(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


class ExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases()
        self.document = read("records.json")
        self.report = export(self.cases, self.document)

    def test_case_ids_are_immutable(self) -> None:
        self.assertEqual(read("manifest.json"), self.report["case_digests"])

    def test_matched_shape_counts_by_condition(self) -> None:
        summary = self.report["shapes"]["dense-250m"]["generated"]["summary"]
        counts = {role: {name: (c["cases"], c["correct"], c["abstentions"])
                         for name, c in summary[role]["conditions"].items()} for role in summary}
        self.assertEqual({"unique": (7, 7, 0), "updated": (1, 1, 0),
                          "contradictory": (1, 1, 1), "missing": (1, 1, 1)}, counts["control"])
        self.assertEqual({"unique": (7, 5, 0), "updated": (1, 0, 0),
                          "contradictory": (1, 0, 0), "missing": (1, 0, 0)}, counts["candidate"])
        self.assertEqual({"warranted": 1, "missed": 0, "unwarranted": 0, "unrelated_changes": 0},
                         summary["control"]["revisions"])
        self.assertEqual({"warranted": 0, "missed": 1, "unwarranted": 0, "unrelated_changes": 0},
                         summary["candidate"]["revisions"])
        self.assertEqual(["identifier"], self.report["shapes"]["dense-250m"]["generated"]
                         ["unrelated_changes_from_control"])

    def test_unwarranted_revision_and_unrelated_change(self) -> None:
        cases = dict(self.cases)
        cases["port-updated"] = replace(cases["port-updated"], expected=b"80", witness=None)
        document = copy.deepcopy(self.document)
        edited = {r["case"]: r for r in document["record_sets"]["edited"]}
        edited["port"]["output"] = "port=81\n ok\n"
        edited["port-updated"]["output"] = "port=80\n changed\n"
        summary = export(cases, document)["shapes"]["dense-250m"]["generated"]["summary"]
        self.assertEqual({"warranted": 0, "missed": 0, "unwarranted": 1, "unrelated_changes": 1},
                         summary["candidate"]["revisions"])

    def test_teacher_and_generated_traces_stay_separate(self) -> None:
        dense = self.report["shapes"]["dense-250m"]
        self.assertNotEqual(dense["teacher"]["summary"]["candidate"],
                            dense["generated"]["summary"]["candidate"])

    def test_unmatched_shape_has_no_comparison(self) -> None:
        sparse = self.report["shapes"]["sparse-small"]["generated"]
        self.assertEqual(("incomplete", ["no control"]), (sparse["status"], sparse["missing"]))
        self.assertNotIn("summary", sparse)
        self.assertEqual({}, self.report["shapes"]["deployment-candidate"])

    def test_partial_control_is_incomplete(self) -> None:
        document = copy.deepcopy(self.document)
        document["record_sets"]["short"] = document["record_sets"]["baseline"][1:]
        document["runs"][0]["records"] = "short"
        entry = export(self.cases, document)["shapes"]["dense-250m"]["generated"]
        self.assertEqual(("incomplete", ["control lacks identifier"]),
                         (entry["status"], entry["missing"]))
        self.assertNotIn("summary", entry)

    def test_scaling_is_never_claimed(self) -> None:
        self.assertEqual("incomplete", self.report["scaling"]["comparison"])
        self.assertIsNone(self.report["scaling"]["claim"])
        self.assertIsNone(self.report["trained_gain"])
        document = copy.deepcopy(self.document)
        document["runs"] = [{"shape": shape, "kind": "generated", "role": role, "records": "baseline"}
                            for shape in SHAPES for role in ("control", "candidate")]
        complete = export(self.cases, document)["scaling"]
        self.assertEqual(("all_shapes_matched", None), (complete["comparison"], complete["claim"]))

    def test_origin_and_duplicate_runs_are_rejected(self) -> None:
        for change in ({"origin": "trained"}, {"runs": self.document["runs"][:1] * 2}):
            with self.subTest(change=list(change)), self.assertRaises(FixtureError):
                export(self.cases, {**self.document, **change})


class EvidenceTest(unittest.TestCase):
    def test_earlier_diagnostics_are_pinned_and_unavailable(self) -> None:
        items = read("evidence.json")["earlier_diagnostics"]
        self.assertTrue(items)
        for item in items:
            with self.subTest(item=item["id"]):
                self.assertEqual("unavailable", item["status"])
                self.assertTrue(item["reason"] and item["measurement_scope"])
                self.assertRegex(item["source"]["commit"], re.compile(r"^[0-9a-f]{40}$"))
                self.assertRegex(item["source"]["line_sha256"], re.compile(r"^[0-9a-f]{64}$"))

    def test_hand_checked_distinction_is_synthetic(self) -> None:
        example = read("evidence.json")["hand_checked_distinction"]
        self.assertEqual((True, False), (example["synthetic"], example["trained_gain"]))
        self.assertIn(example["case"], load_cases())


if __name__ == "__main__":
    unittest.main()
