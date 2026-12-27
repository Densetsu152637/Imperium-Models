"""Frozen boundaries, held-out families, comparison metrics and native controls (checks 2, 4)."""

import copy
import unittest
from unittest import mock

import candidates
import compare
import corpus
import make_corpus
import run
import vocabulary

FIXTURE = str(vocabulary.HERE / "fixture" / "tokenizer.json")
BYTES = {"kind": "bytes", "learned_families": []}
BPE = {"kind": "independent-bpe", "name": "bpe", "path": FIXTURE, "learned_families": []}


def small(documents):
    return corpus.Corpus(
        {"documents": documents, "frozen_sha256": corpus.freeze_digest(documents)})


def document(name, split, text, family=None, **extra):
    return {"id": name, "family": family or name, "language": "en", "task": "prose",
            "split": split, "text": text, **extra}


def run_compare(data, specs, **options):
    options = {"embed_dim": 4, "repeats": 1, "memory": False, **options}
    return compare.compare(data, specs, "development", **options)


class Frozen(unittest.TestCase):
    def test_committed_corpus_is_its_generator_output_and_frozen(self):
        data = make_corpus.data()
        loaded = corpus.load()
        self.assertEqual(loaded.digest, data["frozen_sha256"])
        changed = copy.deepcopy(data)
        changed["documents"][3]["text"] += " "
        with self.assertRaises(corpus.CorpusError):
            corpus.Corpus(changed)

    def test_a_moved_range_or_split_changes_the_digest(self):
        base = [document("a", "development", "hello", ranges=[[0, 5]])]
        for key, value in (("ranges", [[0, 4]]), ("split", "confirmation")):
            other = [{**base[0], key: value}]
            self.assertNotEqual(corpus.freeze_digest(base), corpus.freeze_digest(other))

    def test_ranges_must_be_inside_disjoint_and_on_characters(self):
        for ranges in ([[0, 0]], [[0, 9]], [[0, 2], [1, 3]], [[0, 1]]):
            with self.assertRaises(corpus.CorpusError, msg=ranges):
                small([document("a", "development", "\U000000e9ab", ranges=ranges)])

    def test_families_cannot_cross_splits_or_reach_vocabulary_learning(self):
        with self.assertRaises(corpus.LeakageError):
            small([document("a", "train", "x", "f"), document("b", "confirmation", "y", "f")])
        loaded = corpus.load()
        loaded.check_vocabulary_sources(["weather-notes"])
        for families in (["order-records"], ["tree-code", "weather-notes"], None):
            with self.assertRaises(corpus.LeakageError):
                loaded.check_vocabulary_sources(families)


class Metrics(unittest.TestCase):
    def setUp(self):
        self.data = small([document("a", "development", "abc 12")])

    def test_known_answers_for_bytes(self):
        report = run_compare(self.data, [BYTES], budgets=(2, 100))
        row = report["candidates"][0]["groups"]["en/prose"]
        self.assertEqual((row["bytes"], row["tokens"], row["tokens_per_byte"]), (6, 6, 1.0))
        self.assertEqual(row["context_coverage"], {"2": 2 / 6, "100": 1.0})
        self.assertEqual(report["candidates"][0]["cost"], {
            "vocab_size": 272, "embed_dim": 4, "embedding_params": 1088, "output_params": 1088,
            "embedding_lookups": 6, "output_macs": 6 * 4 * 272})
        self.assertGreaterEqual(min(row["encode_seconds"], row["decode_seconds"]), 0)

    def test_fewer_tokens_cover_more_bytes_but_score_the_same_bytes(self):
        report = run_compare(self.data, [BYTES, BPE], budgets=(2,), tied_output=True)
        raw, bpe = report["candidates"]
        self.assertEqual(bpe["groups"]["en/prose"]["tokens"], 5)  # a, bc, space, 1, 2
        self.assertEqual(bpe["groups"]["en/prose"]["context_coverage"], {"2": 0.5})
        self.assertEqual(raw["groups"]["en/prose"]["bytes"], bpe["groups"]["en/prose"]["bytes"])
        self.assertEqual(report["scored_sha256"], self.data.scored_digest("development"))
        self.assertEqual(bpe["cost"]["output_params"], 0)

    def test_every_candidate_is_grouped_by_language_and_task_with_memory(self):
        report = compare.compare(corpus.load(), [BPE], "confirmation", embed_dim=4, repeats=1)
        groups = report["candidates"][0]["groups"]
        self.assertIn("python/code", groups)
        self.assertIn("hi/prose", groups)
        self.assertTrue(all(row["peak_rss_bytes"] > 1 << 20 for row in groups.values()))

    def test_train_bytes_are_never_scored(self):
        with self.assertRaises(corpus.LeakageError):
            compare.compare(corpus.load(), [BYTES], "train", embed_dim=4)

    def test_leaking_or_lossy_candidates_are_rejected_and_the_others_stand(self):
        leaking = {**BPE, "learned_families": ["a"]}
        undeclared = {"kind": "bytes"}
        report = run_compare(self.data, [leaking, undeclared, BYTES])
        self.assertEqual([c["status"] for c in report["candidates"]],
                         ["rejected", "rejected", "ok"])
        self.assertIn("LeakageError", report["candidates"][0]["reason"])
        with mock.patch.object(candidates.ByteCandidate, "_decode", lambda self, ids: b"abc"):
            lossy = run_compare(self.data, [BYTES])
        self.assertIn("LossError", lossy["candidates"][0]["reason"])


class Control(unittest.TestCase):
    def test_control_results_are_withheld_without_the_pinned_file(self):
        data = corpus.load()
        report = run_compare(data, run.specs(None))
        self.assertTrue(report["control"].startswith("withheld"))
        self.assertFalse(any(c["control"] for c in report["candidates"]))
        wrong = run_compare(data, run.specs(FIXTURE))
        self.assertTrue(wrong["control"].startswith("withheld"))
        self.assertEqual(wrong["candidates"][0]["status"], "rejected")

    def test_a_checkpoint_with_its_own_vocabulary_needs_native_and_reference(self):
        data = corpus.load()
        own = {"id": "ckpt-1", "own_vocabulary": True}
        native = {"kind": "native", "name": "n", "path": FIXTURE, "checkpoint": "ckpt-1",
                  "learned_families": []}
        reference = run.specs(FIXTURE)[0]
        for specs in ([reference], [native], [{**native, "checkpoint": "other"}, reference]):
            with self.assertRaises(compare.ComparisonError):
                run_compare(data, specs, checkpoint=own)
        report = run_compare(data, [native, reference], checkpoint=own)
        self.assertEqual(len(report["candidates"]), 2)


if __name__ == "__main__":
    unittest.main()
