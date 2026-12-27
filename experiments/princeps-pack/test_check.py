import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import check

INDEX = json.loads((check.HERE / "index.json").read_text(encoding="utf-8"))
CORRECT = next(n for n in INDEX["numbers"] if n["id"] == "all-mask-queries")


def repository(number: dict, markdown: str) -> list[str]:
    """Run the whole check on a temporary repository holding one number and one document."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        pack = root / "experiments" / "princeps-pack"
        pack.mkdir(parents=True)
        (pack / "index.json").write_text(json.dumps({"numbers": [number]}), encoding="utf-8")
        (root / "NOTES.md").write_text(markdown, encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        return check.check(root, pack)


class CheckTest(unittest.TestCase):
    def test_correct_entry_passes(self):
        self.assertEqual(repository(CORRECT, "CPU count: 5,483,520 mask queries.\n"), [])

    def test_planted_measured_entry_fails(self):
        for change in ({"presented_as": "measured-deployment"}, {"kind": "measurement"},
                       {"speed_claim": True}, {"parity": "device"}, {"includes": {}}):
            with self.subTest(change=change):
                self.assertTrue(repository({**CORRECT, **change}, "Nothing here.\n"))

    def test_planted_prose_claim_fails(self):
        for claim in ("Measured deployment result: 5,483,520 queries.",
                      "CPU count of 5483520 queries, decoded faster on the GPU.",
                      "The packer handled 5 483 520 queries in production."):
            with self.subTest(claim=claim):
                self.assertTrue(repository(CORRECT, claim + "\n"))

    def test_bound_inside_the_pack_needs_a_label(self):
        values = [n["value"] for n in INDEX["numbers"]]
        self.assertTrue(check.check_markdown("Latency fell with 16 bits.", values, True, "x"))
        self.assertEqual(check.check_markdown("Theoretical bound: 16 bits.", values, True, "x"), [])

    def test_repository_passes(self):
        self.assertEqual(check.check(), [])


if __name__ == "__main__":
    unittest.main()
