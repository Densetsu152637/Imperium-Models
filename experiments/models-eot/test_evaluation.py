import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluation import Outcome, load_manifest, paired_report


class EvaluationTest(unittest.TestCase):
    def manifest(self, retention_prompt):
        payload = {
            "calibration": [{"id": "c", "prompt": "Practice"}],
            "validation": [
                {"id": "v1", "prompt": "First", "answer": "1"},
                {"id": "v2", "prompt": "Second", "answer": "2"},
            ],
            "retention": [{"id": "r", "prompt": retention_prompt, "answer": "0"}],
            "loop": [{"id": "l", "prompt": "Loop"}],
        }
        data = json.dumps(payload).encode()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_bytes(data)
            return load_manifest(path, hashlib.sha256(data).hexdigest())

    def test_rejects_prompt_overlap_even_with_different_ids(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.manifest("  PRACTICE ")

    def test_report_pairs_cases_and_seeds_across_arms(self):
        splits = self.manifest("Retention")
        calls = []

        def runner(case, *, seed, max_tokens):
            calls.append((case.id, seed, max_tokens))
            return Outcome(correct=True, looped=False, thinking_tokens=2)

        result = paired_report(splits, runner, runner, runner, seed=34, max_tokens=3)
        self.assertEqual(calls[:2], calls[2:4])
        self.assertEqual(calls[:2], calls[4:])
        self.assertEqual(result["edited"]["loop"]["mean_thinking_tokens"], 2)
        self.assertEqual(result["loop_guard"]["retention"]["accuracy"], 1)
