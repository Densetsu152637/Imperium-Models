"""Synthetic equivalence, explicit record forms and indexed candidate checks."""

import random
import unittest
from dataclasses import replace
from unittest.mock import patch

import collision
import fingerprint
import fixtures
import seal
from test_collision import lineage, record, shard


class LongContextIndex(unittest.TestCase):
    def test_index_agrees_with_all_pairs_including_partial_and_empty_features(self):
        rng = random.Random(582)
        corpus = [
            {
                "family": f"family-{rng.randrange(15)}",
                "ancestry": [f"parent-{item}" for item in rng.sample(range(80), rng.randrange(4))],
                "lines": [f"line-{item}" for item in rng.sample(range(40), rng.randrange(9))],
                "workflow": [f"op-{item}" for item in rng.sample(range(90), rng.randrange(3))],
            }
            for _ in range(100)
        ]
        index = seal.FeatureIndex()
        for number, item in enumerate(corpus):
            index.add(str(number), item)
        for item in corpus:
            expected = [
                (str(number), reasons) for number, other in enumerate(corpus)
                if (reasons := seal.overlap(item, other))
            ]
            self.assertEqual(list(index.matches(item)), expected)

    def test_disjoint_sources_do_not_generate_pair_comparisons(self):
        index = seal.FeatureIndex()
        for number in range(1000):
            index.add(str(number), {
                "family": str(number), "ancestry": [], "lines": [str(number)], "workflow": [],
            })
        with patch.object(seal, "overlap", wraps=seal.overlap) as compare:
            match = list(index.matches({
                "family": "new", "ancestry": [], "lines": ["30"], "workflow": [],
            }))
        self.assertEqual(match, [("30", ("content",))])
        compare.assert_called_once()

    def test_transitive_bridge_forms_one_component(self):
        left, middle, right, *_ = sorted(fixtures.sources(), key=lambda item: item.identifier)
        bridge = replace(middle, family=left.family, ancestry=right.ancestry)
        self.assertFalse(seal.overlap(seal.features(left), seal.features(right)))
        self.assertEqual(seal.groups((right, bridge, left)), ((left, bridge, right),))

    def test_plain_text_and_workflows_carry_distinct_evidence(self):
        first, second, *_ = fixtures.sources()
        plain_first = replace(first, ops=seal.PLAIN_TEXT, edges=())
        plain_second = replace(second, ops=seal.PLAIN_TEXT, edges=())
        self._clear(plain_first, plain_second)
        self.assertFalse(seal.features(plain_first)["workflow"])

        workflow_first = replace(first, ops=(("a", "retrieve"),), edges=())
        workflow_second = replace(second, ops=(("b", "retrieve"),), edges=())
        with self.assertRaisesRegex(collision.Collision, "straddle the splits by workflow"):
            self._clear(workflow_first, workflow_second)

        for source in (
            replace(first, ops=()),
            replace(first, ops=seal.PLAIN_TEXT, edges=(("$content", "$content"),)),
            replace(first, ops=(*seal.PLAIN_TEXT, ("b", "retrieve")), edges=()),
        ):
            with self.subTest(source=source.ops), self.assertRaises(seal.MissingProvenance):
                self._clear(plain_second, source)

    def test_lexically_empty_workflow_has_exact_coverage_across_forms(self):
        first, second, *_ = fixtures.sources()
        held = seal.features(replace(first, content="東京"))
        self.assertEqual(len(held["lines"]), 1)
        candidate = replace(second, content="東京", ops=seal.PLAIN_TEXT, edges=())
        exclusion = {"version": seal.VERSION, "entries": [held]}
        with self.assertRaisesRegex(collision.Collision, "held-out source by content"):
            self._check_against(candidate, exclusion)
        distinct = replace(candidate, content="大阪")
        self._check_against(distinct, exclusion)
        legacy = {"version": seal.VERSION, "entries": [{**held, "lines": []}]}
        with self.assertRaisesRegex(collision.Collision, "lexical gap"):
            self._check_against(distinct, legacy)

    @staticmethod
    def _check_against(candidate: seal.Source, exclusion: dict) -> None:
        item = record(candidate)
        collision.check(
            (shard(item),), lineage(item), {"training": (candidate.identifier,), "development": ()},
            exclusion, fingerprint.digest(exclusion),
        )

    @staticmethod
    def _clear(first: seal.Source, second: seal.Source) -> None:
        left, right = record(first), record(second)
        exclusion = {"version": seal.VERSION, "entries": []}
        collision.check(
            (shard(left, right),), lineage(left, right),
            {"training": (first.identifier,), "development": (second.identifier,)},
            exclusion, fingerprint.digest(exclusion),
        )


if __name__ == "__main__":
    unittest.main()
