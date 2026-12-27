"""Known answers and refusals of the causal byte scorer (check 3)."""

import copy
import math
import unittest

import scorer
import test_compare
from candidates import ByteCandidate
from corpus import LeakageError

V = ByteCandidate.vocab_size
TASKS = {"copy": [3, 4]}


def uniform(prefix):
    return -math.log(V), {}


class Scorer(unittest.TestCase):
    def setUp(self):
        self.data = test_compare.small([
            test_compare.document("a", "confirmation", "ab\U000000e9"),
            test_compare.document("t", "train", "zz"),
        ])
        self.bytes = ByteCandidate()

    def record(self, model=uniform, split="confirmation", **changes):
        options = {"backbone": "fixture", "learned_families": [], "tasks": TASKS, **changes}
        record = scorer.collect(self.data, split, self.bytes, model, **options)
        record["cost"] = {"seconds": 2.0, "peak_memory_bytes": 1000}
        return record

    def score(self, record):
        return scorer.score(self.data, self.bytes, record, embed_dim=8)

    def test_uniform_model_known_answer_and_separate_work(self):
        result = self.score(self.record())
        self.assertAlmostEqual(result["bits_per_byte"], math.log2(V))
        self.assertAlmostEqual(result["nll_nats"], 4 * math.log(V))
        self.assertEqual((result["bytes"], result["target_tokens"]), (4, 4))
        self.assertEqual((result["bytes_per_second"], result["target_tokens_per_second"]), (2, 2))
        self.assertEqual(result["embedding_work"], {"lookups": 4, "scalar_reads": 32})
        self.assertEqual(result["output_work"], {"projections": 4, "macs": 4 * 8 * V})
        self.assertEqual(result["task_quality"]["copy"]["rate"], 0.75)

    def test_the_model_sees_only_the_prefix(self):
        seen = []

        def model(prefix):
            seen.append(len(prefix))
            return uniform(prefix)

        self.record(model)
        self.assertEqual(seen, [0, 1, 2, 3])

    def test_an_unnormalized_distribution_is_refused(self):
        with self.assertRaises(scorer.ScoreError):
            self.record(lambda prefix: (-1.0, {}))

    def test_refusals(self):
        good = self.record()

        def broken(change):
            record = copy.deepcopy(good)
            change(record)
            return record

        row = lambda r: r["ranges"][0]
        cases = {
            "range dropped": (scorer.MissingBytes, lambda r: r["ranges"].clear()),
            "byte dropped": (scorer.MissingBytes, lambda r: row(r)["ids"].pop()),
            "probability dropped": (scorer.MissingBytes, lambda r: row(r)["logprobs"].pop()),
            "id outside": (scorer.IncompatibleIds, lambda r: row(r)["ids"].__setitem__(0, V)),
            "control id": (scorer.IncompatibleIds, lambda r: row(r)["ids"].insert(0, 3)),
            "other vocabulary": (scorer.IncompatibleIds,
                                 lambda r: r["vocabulary"].update(vocab_size=1)),
            "held out learned": (LeakageError, lambda r: r.update(learned_families=["a"])),
            "undeclared": (LeakageError, lambda r: r.update(learned_families=None)),
            "train split": (LeakageError, lambda r: r.update(split="train")),
            "zero probability": (scorer.ZeroSupport,
                                 lambda r: row(r)["logprobs"].__setitem__(0, -math.inf)),
            "no task cases": (scorer.ZeroSupport, lambda r: r.update(tasks={"copy": [0, 0]})),
            "no tasks": (scorer.ZeroSupport, lambda r: r.update(tasks={})),
            "positive logprob": (scorer.ScoreError,
                                 lambda r: row(r)["logprobs"].__setitem__(0, 0.5)),
            "no cost": (scorer.ScoreError, lambda r: r["cost"].update(seconds=0)),
            "other corpus": (scorer.ScoreError, lambda r: r.update(corpus_sha256="0")),
        }
        for name, (error, change) in cases.items():
            with self.subTest(name), self.assertRaises(error):
                self.score(broken(change))

    def test_token_rate_gains_without_byte_rate_gains_are_rejected(self):
        control = self.score(self.record())
        finer = {**control, "target_tokens_per_second": 9.0}
        self.assertTrue(scorer.compare_scores(control, finer)["speed"].startswith("rejected"))
        faster = {**control, "bytes_per_second": 3.0}
        self.assertEqual(scorer.compare_scores(control, faster)["speed"], "faster")
        self.assertEqual(scorer.compare_scores(control, control)["speed"], "not faster")
        with self.assertRaises(scorer.ScoreError):
            scorer.compare_scores(control, {**control, "scored_sha256": "0"})

    def test_a_vocabulary_change_needs_matched_native_evidence(self):
        native = self.score(self.record())
        native["vocabulary"] = {**native["vocabulary"], "kind": "native"}
        adapted = {**native, "vocabulary": {"kind": "library", "name": "adapted"}}
        evidence = scorer.vocabulary_change_evidence(native, adapted)
        self.assertEqual(evidence["bits_per_byte_change"], 0)
        for first, second in (
            (adapted, native),
            (native, native),
            (native, {**adapted, "backbone": "retrained"}),
            (native, {**adapted, "scored_sha256": "0"}),
            ({**native, "split": "development"}, {**adapted, "split": "development"}),
        ):
            with self.assertRaises(scorer.ScoreError):
                scorer.vocabulary_change_evidence(first, second)


if __name__ == "__main__":
    unittest.main()
