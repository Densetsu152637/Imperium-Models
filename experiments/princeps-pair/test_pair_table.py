"""Tables, gradients, checkpoints, geometry and record classes (checks 2, 4 and 6)."""

import json
import unittest
from pathlib import Path

import numpy as np

import evaluate
import pairs
from pair_table import InvalidLabel, PairTable, TableError

HERE = Path(__file__).resolve().parent
CODES, DIM = 16, 6


def table(kind="signed", seed=3):
    rng = np.random.default_rng(seed)
    return PairTable(kind, rng.normal(size=(CODES, DIM)))


def rows(seed=5):
    return np.random.default_rng(seed).normal(size=(pairs.SPAN, DIM))


def span_with(pair, start=30):
    return [0] * start + list(pair) + [0] * (30 - start)


class Lookup(unittest.TestCase):
    def test_lookup_and_matrix_agree_with_and_without_accumulation(self):
        labels = np.arange(16)
        for kind in ("mean", "signed"):
            item = table(kind)
            for accumulator in (None, rows()):
                looked = item.lookup(labels, accumulator)
                np.testing.assert_array_equal(looked, item.matrix(labels, accumulator))
                self.assertTrue(np.isfinite(looked).all())
            np.testing.assert_array_equal(
                item.lookup(labels, rows()), rows() + item.lookup(labels))

    def test_signed_and_mean_tables_differ_only_at_the_ambiguous_pairs(self):
        labels = np.arange(16)
        signed, mean = table("signed").lookup(labels), table("mean").lookup(labels)
        for start in range(0, pairs.SPAN, 2):
            flip = -1 if start in pairs.AMBIGUOUS_STARTS else 1
            np.testing.assert_array_equal(signed[start], mean[start])
            np.testing.assert_array_equal(signed[start + 1], flip * mean[start + 1])

    def test_label_boundaries_and_invalid_labels(self):
        item = table()
        for label in (0, CODES - 1):
            item.lookup(np.full(16, label))
            item.matrix(np.full(16, label))
        extremes = (-1, CODES, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
        bad = [np.full(16, value) for value in extremes]
        for labels in [*bad, np.zeros(15, dtype=int), np.zeros(16)]:
            for path in (item.lookup, item.matrix):
                with self.assertRaises(InvalidLabel):
                    path(labels)

    def test_non_finite_values_are_refused(self):
        broken = rows()
        broken[0, 0] = np.nan
        dictionary = np.zeros((CODES, DIM))
        dictionary[0, 0] = np.inf
        with self.assertRaises(TableError):
            PairTable("mean", dictionary)
        with self.assertRaises(TableError):
            table().labels(broken)
        with self.assertRaises(TableError):
            table().lookup(np.zeros(16, dtype=int), broken)


class Gradients(unittest.TestCase):
    """Against central differences of the reference under the declared estimator."""

    def check(self, gradient, function, point, step=1e-3):
        reference = np.zeros_like(point)
        for index in np.ndindex(point.shape):
            shift = np.zeros_like(point)
            shift[index] = step
            reference[index] = (function(point + shift) - function(point - shift)) / (2 * step)
        norm = np.linalg.norm(reference)
        self.assertGreater(norm, 0)
        self.assertAlmostEqual(np.linalg.norm(gradient) / norm, 1.0, places=6)
        cosine = np.sum(gradient * reference) / np.linalg.norm(gradient) / norm
        self.assertAlmostEqual(cosine, 1.0, places=6)

    def test_straight_through_input_gradient(self):
        cotangent = rows(9)
        for kind in ("mean", "signed"):
            item = table(kind)

            def surrogate(x, item=item):
                return float(np.sum(cotangent * (item.synthesis @ (item.analysis @ x))))

            self.check(item.input_gradient(cotangent), surrogate, rows())

    def test_dictionary_gradient_for_fixed_labels(self):
        cotangent, labels = rows(9), np.arange(16) % 5
        for kind in ("mean", "signed"):
            item = table(kind)

            def forward(dictionary, item=item):
                out = item.synthesis @ (item.gain * np.eye(CODES)[labels] @ dictionary)
                return float(np.sum(cotangent * out))

            self.check(item.dictionary_gradient(labels, cotangent), forward,
                       item.dictionary.astype(np.float64))


class Checkpoint(unittest.TestCase):
    def load(self, data, **changes):
        expected = {"kind": "signed", "codes": CODES, "dim": DIM, **changes}
        return PairTable.from_bytes(data, **expected)

    def test_round_trip_is_bit_exact(self):
        item = table()
        loaded = self.load(item.to_bytes())
        self.assertEqual((loaded.digest, loaded.to_bytes()), (item.digest, item.to_bytes()))
        np.testing.assert_array_equal(loaded.labels(rows()), item.labels(rows()))

    def test_incompatible_or_damaged_tables_are_rejected(self):
        data = table().to_bytes()
        for changes in ({"kind": "mean"}, {"codes": 8}, {"dim": 7}, {"gain": 0.5}):
            with self.assertRaises(TableError, msg=changes):
                self.load(data, **changes)
        for damaged in (data[:-1], data[:-1] + bytes([data[-1] ^ 1]), b"nonsense\n",
                        data.replace(b'"enabled": false', b'"enabled": true')):
            with self.assertRaises(TableError):
                self.load(damaged)


class Geometry(unittest.TestCase):
    def test_signed_outer_pairs_complete_the_stack_and_means_do_not(self):
        """The archived linear diagnostic, reproduced exactly. It is not trained evidence."""
        early = pairs.early_projector()
        self.assertEqual(np.linalg.matrix_rank(early), 20)
        for kind, rank in (("mean", 24), ("signed", 32)):
            stacked = np.vstack([early, pairs.analysis(kind)])
            self.assertEqual(np.linalg.matrix_rank(stacked), rank)

    def test_the_ordering_cue_replays_the_primary_reference_examples(self):
        for pair, cue in (((1, 3), -2), ((3, 1), 2), ((1, 2), -1), ((3, 2), 1)):
            self.assertEqual(pairs.reference_id_cue(span_with(pair)), cue)
        for start in pairs.AMBIGUOUS_STARTS:
            self.assertEqual(pairs.reference_id_cue(span_with((3, 1), start)), 2)
        with self.assertRaises(ValueError):
            pairs.reference_id_cue([0] * 31)


class Records(unittest.TestCase):
    def test_archived_results_are_never_trained_evidence(self):
        data = json.loads((HERE / "records.json").read_text(encoding="utf-8"))
        for record in data["records"]:
            self.assertIn(record["class"], ("archived-diagnostic", "historical-unverified"))
            self.assertTrue(record["inputs"])
            for digest in record["inputs"].values():
                self.assertRegex(digest, "^[0-9a-f]{64}$")
        self.assertEqual(evaluate.evaluate(dim=4, codes=8, blocks=2, seeds=[1])["evidence"],
                         "cpu-fixture")

    def test_only_signed_pair_and_order_contrasts_are_arms(self):
        self.assertEqual(pairs.PAIR_ARMS, ("omission", "mean", "signed", "sham"))
        self.assertEqual(pairs.CUE_ARMS,
                         ("omission", "mean", "signed", "signed_halves", "sham"))


if __name__ == "__main__":
    unittest.main()
