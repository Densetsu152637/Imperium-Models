import unittest

import uncertainty


def cells(sources, candidate, comparator, seeds=(1234, 1235, 1236)):
    return {
        f"s{i:02}": {seed: (candidate(i, seed), comparator(i, seed)) for seed in seeds}
        for i in range(sources)
    }


class Bounds(unittest.TestCase):
    """The worked precision examples of the Research report and intervention design."""

    def test_reported_family_floor(self):
        tail = uncertainty.family_tail((5 + 5 * 8) * 9)
        self.assertEqual(tail, 0.05 / 810)
        self.assertAlmostEqual(uncertainty.upper_limit(0, 964, tail), 0.01000436, places=8)
        self.assertAlmostEqual(uncertainty.upper_limit(0, 965, tail), 0.00999404, places=8)
        self.assertEqual(
            uncertainty.decide(uncertainty.paired_bounds(0, 0, 964, tail), -1), "inconclusive"
        )
        self.assertEqual(uncertainty.decide(uncertainty.paired_bounds(0, 0, 965, tail), -1), "pass")
        self.assertAlmostEqual(uncertainty.paired_bounds(0, 0, 60, tail)[0], -14.92, places=2)

    def test_bounds_are_antisymmetric_and_fail_wholly_below_the_floor(self):
        won = uncertainty.paired_bounds(30, 2, 100, 0.001)
        lost = uncertainty.paired_bounds(2, 30, 100, 0.001)
        self.assertAlmostEqual(won[0], -lost[1])
        self.assertEqual(uncertainty.decide(lost, -1), "fail")
        self.assertEqual(uncertainty.decide(None, -1), "inconclusive")
        with self.assertRaises(ValueError):
            uncertainty.paired_bounds(2, 2, 3, 0.001)


class Bootstrap(unittest.TestCase):
    def test_nearest_rank_is_clipped(self):
        ordered = [1, 2, 3, 4]
        self.assertEqual(
            [uncertainty.nearest_rank(ordered, q) for q in (0, 0.25, 0.26, 1, 2)], [1, 1, 2, 4, 4]
        )

    def test_draws_grow_until_each_tail_holds_ten(self):
        self.assertEqual(uncertainty.draws_for(0.05), 10_000)
        self.assertEqual(uncertainty.draws_for(0.05 / 405), 162_000)

    def test_seeded_interval_is_reproducible_and_counts_pairs(self):
        data = cells(30, lambda i, s: int(i % 3 != 0), lambda i, s: int(i % 5 != 0))
        first = uncertainty.bootstrap(data)
        self.assertEqual(first, uncertainty.bootstrap(dict(reversed(data.items()))))
        self.assertEqual((first["draws"], first["wins"], first["losses"]), (10_000, 12, 24))
        self.assertTrue(first["supported"])
        self.assertLess(first["interval"][0], first["difference"])
        self.assertGreater(first["interval"][1], first["difference"])

    def test_fewer_than_three_seeds_reports_per_seed_only(self):
        data = cells(30, lambda i, s: 1, lambda i, s: 0, seeds=(1234, 1235))
        report = uncertainty.bootstrap(data)
        self.assertIsNone(report["interval"])
        self.assertEqual(sorted(report["per_seed"]), [1234, 1235])
        self.assertFalse(report["supported"])

    def test_empty_degenerate_and_sparse_cells_are_unsupported(self):
        self.assertIsNone(uncertainty.bootstrap({})["difference"])
        self.assertFalse(uncertainty.bootstrap(cells(30, lambda i, s: 1, lambda i, s: 1))["supported"])
        sparse = cells(29, lambda i, s: i % 2, lambda i, s: 0)
        self.assertFalse(uncertainty.bootstrap(sparse)["supported"])


if __name__ == "__main__":
    unittest.main()
