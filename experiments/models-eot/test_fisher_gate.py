import unittest

import numpy as np

from fisher_gate import fisher_delta, verify_edit


class FisherGateTest(unittest.TestCase):
    def setUp(self):
        self.start = np.array([[1.0, 0.0, 0.1], [1.0, 0.0, -0.1]])
        self.post = np.array([[0.0, 1.0, 0.1], [0.0, 1.0, -0.1]])
        self.tail = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])

    def test_one_row_edit_improves_tail_and_preserves_normal_predictions(self):
        head = np.array([[0.6, 0.6, 0.5], [0.0, 0.0, 0.0]])
        original = head.copy()
        delta = fisher_delta(self.start, self.tail, self.post, [0.5, 0.5])

        def score(weights):
            validation = np.argmax(self.tail @ weights.T, axis=1) == 1
            retention = np.argmax(np.vstack((self.start, self.post)) @ weights.T, axis=1) == 0
            return validation, retention

        accepted, gain, _, retention_change = verify_edit(head, 1, delta, score)
        self.assertTrue(accepted)
        self.assertEqual(gain, 1.0)
        self.assertEqual(retention_change, 0.0)
        np.testing.assert_array_equal(head[0], original[0])
        np.testing.assert_allclose(delta[:2], 0.0, atol=1e-12)
        self.assertAlmostEqual(self.tail.mean(axis=0) @ delta, 0.525)

    def test_retention_regression_reverts_edit(self):
        head = np.array([[0.6, 0.6, 0.5], [0.0, 0.0, 0.0]])
        original = head.copy()
        delta = fisher_delta(self.start, self.tail, self.post, [0.5, 0.5])

        def score(weights):
            predictions = np.argmax(self.tail @ weights.T, axis=1)
            return predictions == 1, predictions == 0

        accepted, gain, _, retention_change = verify_edit(head, 1, delta, score)
        self.assertFalse(accepted)
        self.assertEqual(gain, 1.0)
        self.assertEqual(retention_change, -1.0)
        np.testing.assert_array_equal(head, original)

    def test_score_exception_restores_original_row(self):
        head = np.zeros((2, 3))

        def score(weights):
            if weights[1, 2] > 0:
                raise RuntimeError("scoring failed")
            return [0, 0], [1]

        with self.assertRaisesRegex(RuntimeError, "scoring failed"):
            verify_edit(head, 1, [0.0, 0.0, 1.0], score)
        np.testing.assert_array_equal(head, np.zeros((2, 3)))

    def test_entangled_tail_signal_abstains(self):
        tail = np.array([[2.0, 1.0, 0.1], [2.0, 1.0, -0.1]])
        with self.assertRaisesRegex(ValueError, "protected span"):
            fisher_delta(self.start, tail, self.post, [0.5, 0.5])
