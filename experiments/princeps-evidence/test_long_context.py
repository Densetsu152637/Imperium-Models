"""Synthetic equivalence, explicit record forms and indexed candidate checks."""

import random
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from dataclasses import replace
from pathlib import Path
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

    def test_duplicate_jsonl_names_are_refused_by_the_legacy_api(self):
        source, *_ = fixtures.sources()
        item = record(source)
        exclusion = {"version": seal.VERSION, "entries": []}
        splits = {"training": (source.identifier,), "development": ()}
        sealed = fingerprint.digest(exclusion)
        receipt = collision.check((shard(item),), lineage(item), splits, exclusion, sealed)
        collision.verify(receipt, (shard(item),), lineage(item), splits, exclusion, sealed)
        for name in ("content", "category"):
            ambiguous = b'{"' + name.encode() + b'":"duplicate fixture",' + shard(item)[1:]
            with self.subTest(name=name):
                with self.assertRaisesRegex(collision.Collision, "duplicate JSON field"):
                    collision.check((ambiguous,), lineage(item), splits, exclusion, sealed)
                with self.assertRaisesRegex(collision.Collision, "duplicate JSON field"):
                    collision.verify(receipt, (ambiguous,), lineage(item), splits, exclusion, sealed)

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


class OrdinaryModuleSources(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        source = Path(collision.__file__).parent
        for name in collision.CHECKER_SOURCES:
            shutil.copyfile(source / name, self.directory / name)

    def _python(self, script: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", "-E", "-S", "-c", textwrap.dedent(script)],
            cwd=self.directory, capture_output=True, text=True, check=False,
        )

    def test_import_rejects_a_same_named_package(self):
        command = "import collision; print(collision.checker_revision())"
        good = self._python(command)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(good.stdout.strip(), collision.checker_revision())
        package = self.directory / "seal"
        package.mkdir()
        (package / "__init__.py").write_text('"""Inert synthetic alternate package."""\n', encoding="utf-8")
        bad = self._python(command)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("seal has unexpected origin", bad.stderr)

    def test_loaded_checker_refuses_source_drift_after_import(self):
        output = self._python(r"""
            import json
            from pathlib import Path
            import collision
            import fingerprint
            import seal

            row = {
                "id": "ordinary-source", "family": "ordinary-family", "category": "independent_synthetic",
                "ancestry": ["ordinary-source"], "ops": [["$content", "plain-text"]], "edges": [],
                "content": "A wooden footbridge crosses the meadow.",
            }
            shards = ((json.dumps(row) + "\n").encode(),)
            lineage = {row["id"]: {"source": "ordinary-source", "inputs": [], "transforms": []}}
            splits = {"training": (row["id"],), "development": ()}
            exclusion = {"version": seal.VERSION, "entries": []}
            args = (shards, lineage, splits, exclusion, fingerprint.digest(exclusion))
            receipt = collision.check(*args)
            collision.verify(receipt, *args)
            with Path("fingerprint.py").open("ab") as source:
                source.write(b"\n# explicit in-process fixture drift\n")
            for check in (lambda: collision.check(*args), lambda: collision.verify(receipt, *args)):
                try:
                    check()
                except collision.Collision as error:
                    assert "checker source fingerprint.py changed after import" in str(error), str(error)
                else:
                    raise AssertionError("drifted checker source was accepted")
        """)
        self.assertEqual(output.returncode, 0, output.stderr)


if __name__ == "__main__":
    unittest.main()
