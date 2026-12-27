"""Diagnoses against results computed by hand from the fixture bytes."""
from __future__ import annotations

import copy
import json
import unittest
from dataclasses import replace

from diagnose import diagnose
from fixtures import HERE, FixtureError, Source, Span, load_cases, parse_case, parse_record

COMBINING_DIAERESIS = chr(0x308)
NOT_UTF8 = bytes((255, 254))


def read(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


class DiagnoseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases()
        document = read("records.json")
        self.sets = {name: {r["case"]: parse_record(r) for r in records}
                     for name, records in document["record_sets"].items()}

    def record(self, case_id: str, literal: str, claim: dict | None = None):
        prefix = self.cases[case_id].prefix.decode()
        return parse_record({"case": case_id, "output": prefix + literal + "\n", "claim": claim})

    def test_hand_computed_results(self) -> None:
        for name, by_case in read("expected.json").items():
            for case_id, expected in by_case.items():
                with self.subTest(records=name, case=case_id):
                    result = diagnose(self.cases[case_id], self.sets[name][case_id])
                    self.assertEqual(expected, {key: result[key] for key in expected})

    def test_positions_hold_the_hand_checked_bytes(self) -> None:
        source = self.cases["multilingual"].sources[0].text
        self.assertEqual("Zoë 東京".encode(), source[7:18])

    def test_permitted_equivalent_is_not_normalization(self) -> None:
        case = self.cases["multilingual"]
        spelling = "Zoe" + COMBINING_DIAERESIS + " 東京"
        decomposed = self.record(case.id, spelling)
        self.assertEqual("incorrect", diagnose(case, decomposed)["verdict"])
        equivalent = replace(case, permitted=(spelling.encode(),))
        self.assertEqual("correct", diagnose(equivalent, decomposed)["verdict"])

    def test_log_names_bytes_offsets_and_conflicts(self) -> None:
        result = diagnose(self.cases["color-conflict"], self.sets["edited"]["color-conflict"])
        self.assertEqual(6, result["committed_offset"])
        self.assertEqual(9, result["literal_end"])
        self.assertIsNone(result["expected_hex"])
        self.assertEqual("726564", result["actual_hex"])
        self.assertEqual(["s1", "s2"], result["conflicting_sources"])
        self.assertEqual(self.cases["color-conflict"].digest, result["case_digest"])

    def test_unsupported_selections(self) -> None:
        case = self.cases["port"]
        for claim in (("s9", 5, 7), ("s1", 5, 99), ("s1", 0, 2), ("s1", 7, 5)):
            with self.subTest(claim=claim):
                record = self.record("port", "80", dict(zip(("source", "start", "end"), claim)))
                self.assertEqual("unsupported_selection", diagnose(case, record)["attribution"])

    def test_abstaining_on_supported_input_and_unterminated_literal(self) -> None:
        case = self.cases["port"]
        self.assertEqual("unwarranted_abstention",
                         diagnose(case, self.record("port", ""))["verdict"])
        cut = replace(self.sets["baseline"]["port"], committed=len(case.prefix) + 1)
        result = diagnose(case, cut)
        self.assertEqual(("incomplete", "38"), (result["verdict"], result["actual_hex"]))

    def test_future_text_and_sources_leave_the_result_unchanged(self) -> None:
        for name, records in self.sets.items():
            for case_id, record in records.items():
                with self.subTest(records=name, case=case_id):
                    case = self.cases[case_id]
                    before = diagnose(case, record)
                    tail = case.end + b"\nmax_len=9\nport=1\nx=9|"
                    extended = replace(record, output=record.output + tail,
                                       committed=len(record.output) + len(tail))
                    future = tuple(Source(f"late-{s.id}", case.prefix.split(case.end)[-1] + b"999",
                                          len(case.prefix) + 1, s.id) for s in case.sources)
                    self.assertEqual(before, diagnose(replace(case, sources=case.sources + future),
                                                      extended))

    def test_uncommitted_bytes_are_not_read(self) -> None:
        case, record = self.cases["port"], self.sets["baseline"]["port"]
        extended = replace(record, output=record.output + NOT_UTF8)
        self.assertEqual(diagnose(case, record), diagnose(case, extended))

    def test_output_that_does_not_extend_the_prefix_is_rejected(self) -> None:
        with self.assertRaises(FixtureError):
            diagnose(self.cases["port"], parse_record({"case": "port", "output": "host=80\n"}))

    def test_witness_must_hold_the_expected_literal(self) -> None:
        raw = copy.deepcopy(read("cases.json")["cases"][0])
        raw["witness"] = {"source": "s1", "start": 0, "end": 3}
        with self.assertRaises(FixtureError):
            parse_case(raw)
        self.assertEqual(Span("s1", 4, 14), self.cases["identifier"].witness)


if __name__ == "__main__":
    unittest.main()
