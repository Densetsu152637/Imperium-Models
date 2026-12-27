import unittest
from dataclasses import replace

import cases
import fixtures
import seal

# Regenerated from the pinned seed. A change here means IDs or hashes drifted.
GOLDEN_MANIFEST = "6c0a1d258a8d49704cd32cbb89c94b15c758368627983a2511d1f76e1645650c"
GOLDEN_FIRST_IDS = ["05cca73d76c531a0794c44d5", "083f5ea1d7d52529ac61adcb",
                    "0d31ea4c7911d00dd1485928"]


def renamed(source, identifier, content, family="elsewhere", origin=None, ops=None):
    nodes = ops or tuple((f"x-{name}", f"{op}-other-{identifier}") for name, op in source.ops)
    names = dict(zip((name for name, _ in source.ops), (name for name, _ in nodes)))
    edges = tuple((names[a], names[b]) for a, b in source.edges)
    return replace(source, identifier=identifier, family=family, content=content,
                   ancestry=(origin or f"origin:{identifier}",), ops=nodes, edges=edges)


class Sealing(unittest.TestCase):
    def setUp(self):
        self.sources = fixtures.sources()
        self.parser = self.sources[0]
        self.base = seal.features(self.parser)

    def test_ids_and_manifest_hash_regenerate_from_the_pinned_seed(self):
        first, again = seal.seal(self.sources), seal.seal(tuple(reversed(self.sources)))
        self.assertEqual(first, again)
        self.assertEqual(first["manifest_sha256"], GOLDEN_MANIFEST)
        self.assertEqual([t["id"] for t in first["manifest"]["tasks"][:3]], GOLDEN_FIRST_IDS)
        self.assertNotEqual(seal.seal(self.sources, "other-seed")["manifest_sha256"], GOLDEN_MANIFEST)

    def test_variants_share_their_source_split(self):
        tasks = seal.seal(self.sources)["manifest"]["tasks"]
        self.assertEqual(len(tasks), len(self.sources) * len(seal.VARIANTS))
        splits = {}
        for task in tasks:
            splits.setdefault(task["group"], set()).add(task["split"])
        self.assertTrue(all(len(found) == 1 for found in splits.values()))
        self.assertTrue({task["split"] for task in tasks} & set(seal.HELD_OUT))

    def test_disjoint_control_is_accepted(self):
        records = [seal.features(source) for source in self.sources]
        self.assertFalse([
            (i, j) for i, left in enumerate(records) for j, right in enumerate(records)
            if i < j and seal.overlap(left, right)
        ])
        self.assertEqual(len(seal.groups(self.sources)), len(self.sources))

    def test_renamed_reordered_and_derived_copies_are_grouped(self):
        copies = {
            "renamed": "def grow(crate, gap):\n    size = crate + gap * 2\n    return size",
            "reordered": "    return total\ndef widen(box, pad):\n    total = box + pad * 2",
            "derived": self.parser.content + "\nprint(widen(1, 2), 'checked twice over')",
        }
        for name, content in copies.items():
            with self.subTest(name):
                copy = renamed(self.parser, name, content)
                self.assertEqual(seal.overlap(self.base, seal.features(copy)), ("content",))
                self.assertEqual(len(seal.groups((self.parser, copy))), 1)

    def test_family_ancestry_and_workflow_each_group(self):
        other = self.sources[1]
        cases_ = {
            "family": replace(other, family=self.parser.family),
            "ancestry": replace(other, ancestry=(*other.ancestry, *self.parser.ancestry)),
            "workflow": renamed(self.parser, "twin", other.content,
                                ops=tuple((f"n{i}", op) for i, (_, op) in enumerate(self.parser.ops)),
                                ),
        }
        for reason, source in cases_.items():
            with self.subTest(reason):
                self.assertEqual(seal.overlap(self.base, seal.features(source)), (reason,))

    def test_a_shared_fragment_of_a_larger_workflow_is_overlap(self):
        larger = replace(
            self.sources[1],
            ops=(("a", "fetch"), ("b", "read"), ("c", "patch"), ("d", "test")),
            edges=(("a", "b"), ("b", "c"), ("c", "d")),
        )
        self.assertEqual(seal.overlap(self.base, seal.features(larger)), ("workflow",))

    def test_missing_provenance_is_rejected(self):
        for change in ({"family": " "}, {"family": "unknown"}, {"ancestry": ()},
                       {"category": ""}, {"content": ""}, {"ops": ()}):
            with self.subTest(change=change), self.assertRaises(seal.MissingProvenance):
                seal.seal((replace(self.parser, **change),))

    def test_prompts_carry_no_label_branch_name_or_future_evidence(self):
        for domain in cases.DOMAINS:
            for branch in cases.BRANCHES:
                stage = cases.world(branch)
                for checkpoint in range(len(stage["events"]) + 1):
                    text = cases.prompt(domain, branch, checkpoint).lower()
                    for forbidden in (*cases.BRANCHES, "expected", "answer"):
                        self.assertNotIn(forbidden, text)
                    for event in stage["events"][checkpoint:]:
                        if "bit" in event:
                            self.assertNotIn(f"{event['actor']} {event['id']}:", text)
            # Branches that share a history render byte-identical prompts.
            self.assertEqual(
                {cases.prompt(domain, branch, 0) for branch in cases.BRANCHES if branch != "backup"},
                {cases.prompt(domain, "neutral", 0)},
            )
            self.assertEqual(cases.prompt(domain, "withdrawal", 1), cases.prompt(domain, "update", 1))


if __name__ == "__main__":
    unittest.main()
