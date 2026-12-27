"""Tracing must observe without changing scores or output."""
from __future__ import annotations

import ast
import unittest

import scorer
from fixtures import HERE, TEXT_CLASSES, load_cases


class TracingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases()

    def test_every_text_class_has_a_case(self) -> None:
        self.assertEqual(set(TEXT_CLASSES), {case.text_class for case in self.cases.values()})

    def test_scores_and_output_are_identical_with_tracing_on_or_off(self) -> None:
        for case in self.cases.values():
            for prompt in (case.prefix, b"".join(s.text for s in case.sources) + case.prefix):
                with self.subTest(case=case.id, length=len(prompt)):
                    plain = scorer.generate(prompt, 12)
                    recorder = scorer.Recorder()
                    self.assertEqual(plain, scorer.generate(prompt, 12, recorder))
                    rows, output = plain
                    self.assertEqual([(len(prompt) + i, row, byte)
                                      for i, (row, byte) in enumerate(zip(rows, output))],
                                     recorder.steps)
                    teacher = scorer.Recorder()
                    self.assertEqual(scorer.score(prompt), scorer.score(prompt, teacher))
                    self.assertEqual(len(prompt), len(teacher.steps))

    def test_future_text_leaves_earlier_scores_unchanged(self) -> None:
        for case in self.cases.values():
            with self.subTest(case=case.id):
                before = scorer.score(case.prefix + b"first")
                after = scorer.score(case.prefix + b"SECOND, and longer")
                keep = len(case.prefix) + 1
                self.assertEqual(before[:keep], after[:keep])
                self.assertNotEqual(before[keep:], after[keep:len(before)])

    def test_scorer_cannot_reach_the_diagnosis(self) -> None:
        tree = ast.parse((HERE / "scorer.py").read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree)
                    if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
        self.assertEqual({"annotations", "Callable"}, imported)


if __name__ == "__main__":
    unittest.main()
