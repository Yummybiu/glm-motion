import unittest

from view_audit import probe, calibrate, apply_cut, paired, order_votes


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.good = probe([(3, 0, 0)] * 21 + [(0, 3, 0)] * 23, (20, 21))
        self.flat = probe([(0, 0, 1)] * 44, (20, 21))

    def test_boundary_changes_position(self):
        p = self.good["placements"]
        self.assertTrue(all(x["joint"] for x in p))
        self.assertEqual([x["frames"].index(x["pair"][0]) for x in p], list(range(5)))
        self.assertEqual(self.good["negatives"], [0, 0])
        self.assertFalse(any(x["joint"] for x in self.flat["placements"]))

    def test_exclude_source_and_preserve_threshold_equality(self):
        ref = calibrate({1: self.flat, 2: self.flat, 3: self.good})
        decision = apply_cut(self.good, ref, 1)
        self.assertEqual(decision["cut"], self.good["placements"][2]["score"])
        self.assertTrue(all(decision["accepted"]))
        self.assertFalse(any(decision["false_positives"]))
        self.assertTrue(all(apply_cut(self.flat, ref, 3)["false_positives"]))

    def test_clip_and_placement_differ(self):
        a = {1: self.flat, 2: self.good, 3: self.flat}
        b = {1: self.good, 2: self.flat, 3: self.flat}
        self.assertEqual(paired(a, b), dict(gained=5, lost=5, better=1, worse=1, unchanged=1))
        with self.assertRaises(ValueError):
            paired(a, {1: self.good})
        with self.assertRaises(ValueError):
            paired(a, {**b, 3: dict(self.flat, reference=[20, 22])})

    def test_order_counts_and_validation(self):
        self.assertEqual(order_votes([0, 1, 1], [1, 1, -1]),
                         dict(pairs=3, forward=2, reverse=2, both=1))
        for a, b in (([], []), ([1], [2, 3]), ([1], [float("inf")])):
            with self.assertRaises(ValueError):
                order_votes(a, b)
        with self.assertRaises(ValueError):
            probe([(1, 2)] * 40, (15, 16))
