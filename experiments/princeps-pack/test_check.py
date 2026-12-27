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


def scan(markdown: str, in_pack: bool = False) -> list[str]:
    return check.check_markdown(markdown, INDEX["numbers"], in_pack, "x.md")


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
        self.assertTrue(scan("Latency fell with 16 bits.", in_pack=True))
        self.assertEqual(scan("Theoretical bound: 16 bits.", in_pack=True), [])

    def test_claim_in_a_heading_covers_what_stands_under_it(self):
        table = "| CPU count | Value |\n| --- | ---: |\n| Queries | 5,483,520 |\n"
        for head in ("## Measured deployment results\n\n", "## Measured deployment results\n",
                     "# GPU\n\n## Coverage\n\nIntroduction.\n\n"):
            with self.subTest(head=head):
                self.assertTrue(scan(head + table))
        self.assertEqual(scan("# GPU\n\nSetup.\n\n# Coverage\n\n" + table), [])

    def test_bound_outside_the_pack(self):
        for claim in ("Measured on GPU: 64 bytes per 32 rows, 16 bits per row.",
                      "## Score packing throughput\n\nEach choice takes 16 bits."):
            with self.subTest(claim=claim):
                self.assertTrue(scan(claim))
        for correct in ("Theoretical bound: 64 bytes per 32 rows, 16 bits per row.",
                        "## Score packing\n\nTheoretical bound: each choice takes 16 bits.",
                        "Measured on GPU: 16 bits per weight and 64 bytes per header."):
            with self.subTest(correct=correct):
                self.assertEqual(scan(correct), [])

    def test_repository_passes(self):
        self.assertEqual(check.check(), [])


if __name__ == "__main__":
    unittest.main()
