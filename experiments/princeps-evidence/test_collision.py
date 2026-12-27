import json
import unittest
from unittest import mock

import collision
import fingerprint
import fixtures
import seal


def record(source, **changes):
    fields = {
        "id": source.identifier, "family": source.family, "ancestry": list(source.ancestry),
        "category": source.category, "content": source.content,
        "ops": list(map(list, source.ops)), "edges": list(map(list, source.edges)),
    }
    return {**fields, **changes}


def shard(*records):
    return "".join(json.dumps(item) + "\n" for item in records).encode()


def lineage(*records):
    return {
        item["id"]: {"source": f"source:{item['id']}", "transforms": [], "inputs": []}
        for item in records
    }


class Collisions(unittest.TestCase):
    def setUp(self):
        sources = fixtures.sources()
        sealed = seal.seal(sources)
        self.exclusion = sealed["exclusion"]
        self.digest = sealed["manifest"]["exclusion_digest"]
        held = {entry["family"] for entry in self.exclusion["entries"]}
        self.held = [s for s in sources if seal.features(s)["family"] in held]
        self.open = [s for s in sources if s not in self.held]
        self.records = [record(source) for source in self.open[:3]]
        self.shards = (shard(*self.records[:2]), shard(self.records[2]))
        self.lineage = lineage(*self.records)
        ids = [item["id"] for item in self.records]
        self.splits = {"training": tuple(ids[:2]), "development": tuple(ids[2:])}

    def check(self):
        return collision.check(
            self.shards, self.lineage, self.splits, self.exclusion, self.digest
        )

    def verify(self, receipt):
        collision.verify(
            receipt, self.shards, self.lineage, self.splits, self.exclusion, self.digest
        )

    def test_disjoint_shards_get_an_opaque_receipt(self):
        receipt = self.check()
        self.verify(receipt)
        text = json.dumps(receipt)
        for source in self.held:
            for secret in (source.identifier, source.family, source.content.split()[0]):
                self.assertNotIn(f'"{secret}', text)
        self.assertEqual(receipt["records"], 3)
        self.assertEqual(len(receipt["shards"]), 2)

    def test_a_renamed_derivative_of_a_held_out_source_is_rejected(self):
        parser = fixtures.sources()[0]
        self.exclusion = {"version": seal.VERSION, "entries": [seal.features(parser)]}
        self.digest = fingerprint.digest(self.exclusion)
        renamed = "def grow(crate, gap):\n    size = crate + gap * 2\n    return size"
        self.assertNotIn("widen", renamed)
        disguised = {
            "id": "fresh", "family": "another-repo", "ancestry": ["origin:fresh"],
            "category": "independent_human", "content": renamed,
            "ops": [["x", "gather"]], "edges": [],
        }
        self.shards = (shard(disguised),)
        self.lineage = lineage(disguised)
        self.splits = {"training": ("fresh",), "development": ()}
        with self.assertRaisesRegex(collision.Collision, "held-out source by content"):
            self.check()

    def test_overlap_between_training_and_development_is_rejected(self):
        twin = record(self.open[0], id="twin")
        self.shards = (shard(self.records[0], twin),)
        self.lineage = lineage(self.records[0], twin)
        self.splits = {"training": (self.records[0]["id"],), "development": ("twin",)}
        with self.assertRaisesRegex(collision.Collision, "straddle"):
            self.check()

    def test_held_out_family_and_transformation_lineage_are_rejected(self):
        relabelled = record(self.open[0], family=self.held[0].family)
        self.shards = (shard(relabelled, self.records[1]), self.shards[1])
        with self.assertRaisesRegex(collision.Collision, "family"):
            self.check()
        self.shards = (shard(*self.records[:2]), self.shards[1])
        self.lineage[self.records[0]["id"]]["inputs"] = [self.held[0].ancestry[0]]
        with self.assertRaisesRegex(collision.Collision, "ancestry"):
            self.check()

    def test_a_shared_transform_is_not_shared_provenance(self):
        for item in self.records:
            self.lineage[item["id"]]["transforms"] = ["dedupe-v1"]
        self.verify(self.check())

    def test_a_shared_transform_input_still_straddles_the_splits(self):
        for item in (self.records[0], self.records[2]):
            self.lineage[item["id"]]["inputs"] = ["glossary-source"]
        with self.assertRaisesRegex(collision.Collision, "straddle the splits by ancestry"):
            self.check()

    def test_only_the_sealed_exclusion_manifest_clears_anything(self):
        sealed = self.exclusion
        for reason, exclusion, digest in (
            ("version", {"version": "bogus", "entries": []}, self.digest),
            ("sealed exclusion digest", {**sealed, "entries": []}, self.digest),
            ("sealed exclusion digest", sealed, "0" * 64),
        ):
            with self.subTest(reason), self.assertRaisesRegex(collision.Collision, reason):
                collision.check(self.shards, self.lineage, self.splits, exclusion, digest)
        bogus = {"version": "bogus", "entries": []}
        with self.assertRaisesRegex(collision.Collision, "version"):
            collision.check(
                self.shards, self.lineage, self.splits, bogus, fingerprint.digest(bogus)
            )

    def test_changed_or_reordered_shards_void_the_clearance(self):
        receipt = self.check()
        original = self.shards
        self.shards = (original[0] + b"\n", original[1])
        with self.assertRaisesRegex(collision.Collision, "shards"):
            self.verify(receipt)
        self.shards = tuple(reversed(original))
        with self.assertRaisesRegex(collision.Collision, "shards"):
            self.verify(receipt)

    def test_a_clearance_cannot_be_reused_under_the_same_exclusion_digest(self):
        receipt = self.check()
        self.lineage[self.records[0]["id"]]["transforms"] = ["cleanup-pass"]
        with self.assertRaisesRegex(collision.Collision, "lineage"):
            self.verify(receipt)
        self.lineage = lineage(*self.records)
        ids = [item["id"] for item in self.records]
        self.splits = {"training": tuple(ids[:1]), "development": tuple(ids[1:])}
        with self.assertRaisesRegex(collision.Collision, "splits"):
            self.verify(receipt)

    def test_a_changed_checker_voids_the_clearance(self):
        receipt = self.check()
        changed = mock.patch.object(collision, "checker_revision", return_value="0" * 64)
        with changed, self.assertRaisesRegex(collision.Collision, "checker_revision"):
            self.verify(receipt)

    def test_provenance_lists_given_as_strings_are_refused(self):
        self.lineage[self.records[0]["id"]]["inputs"] = "glossary-source"
        with self.assertRaisesRegex(collision.Collision, "inputs of .* must be a list of strings"):
            self.check()
        self.setUp()
        self.records[0]["ancestry"] = "x"
        self.shards = (shard(*self.records[:2]), shard(self.records[2]))
        with self.assertRaisesRegex(collision.Collision, "ancestry of .* must be a list of strings"):
            self.check()

    def test_incomplete_inputs_are_rejected(self):
        for name, broken in (
            ("lineage", lambda: self.lineage.pop(self.records[0]["id"])),
            ("split", lambda: self.splits.pop("development")),
        ):
            with self.subTest(name):
                self.setUp()
                broken()
                with self.assertRaises(collision.Collision):
                    self.check()
        self.setUp()
        partial = {key: value for key, value in self.records[0].items() if key != "ancestry"}
        self.shards = (shard(partial),)
        with self.assertRaises(collision.Collision):
            self.check()


if __name__ == "__main__":
    unittest.main()
