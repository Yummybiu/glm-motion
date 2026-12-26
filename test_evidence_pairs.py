import unittest

from evidence_pairs import EvidencePair, contrast, option_margin, relation, summarize
from evidence_pairs import fixed_order_contrast


class EvidenceTests(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual([relation(x, 50) for x in (49, 50, 51)], [0, 0, 1])
        with self.assertRaises(TypeError):
            relation(0.1, 4)

    def test_wrong_flip_and_stubborn_error(self):
        result = summarize([
            EvidencePair("a", 1, 0, 1, 0),
            EvidencePair("b", 0, 1, 1, 0),
            EvidencePair("c", 1, 1, 0, 0),
            EvidencePair("d", 0, 0, 0, 1),
        ])
        self.assertEqual(result["change"]["flipped"], 2)
        self.assertEqual(result["change"]["both_ok"], 1)
        self.assertEqual(result["same"]["flipped"], 1)
        self.assertEqual(result["same"]["both_wrong"], 1)
        self.assertEqual(result["same"]["both_ok"], 0)

    def test_exhaustive(self):
        from itertools import product
        pairs = [EvidencePair(str(i), *p)
                 for i, p in enumerate(product(range(2), repeat=4))]
        for group in summarize(pairs).values():
            self.assertEqual(group["n"], 8)
            self.assertEqual(group["flipped"], 4)
            self.assertEqual(group["both_ok"] + group["both_wrong"] +
                             group["lost"] + group["fixed"], group["n"])

    def test_reject(self):
        row = EvidencePair("k", 1, 0, 1, 0)
        for bad in ([], [row, row]):
            with self.assertRaises(ValueError):
                summarize(bad)
        with self.assertRaises(ValueError):
            EvidencePair("bad", 0, 1, 2, 0)
        for bad in ([], [[0, 0]], [[0, 0], [0, float("inf")]]):
            with self.assertRaises(ValueError):
                option_margin(bad)

    def test_order(self):
        x = [[5, 3], [9, 2]]
        y = [[5, 2], [9, 3]]
        self.assertEqual(option_margin(x), 2.5)
        self.assertEqual(contrast(x, y), 1)
        self.assertEqual(contrast(y, x), 0)
        self.assertEqual(contrast(x, x), 0)

    def test_same_order_budget(self):
        self.assertEqual(fixed_order_contrast([7, 5], [7, 4]), 1)
        self.assertEqual(fixed_order_contrast([5, 7], [4, 7], 0), 1)
        self.assertEqual(fixed_order_contrast([7, 4], [7, 5]), 0)
        self.assertEqual(fixed_order_contrast([7, 5], [7, 5]), 0)
        with self.assertRaises(ValueError):
            fixed_order_contrast([0, 1], [0, 1], 2)
        with self.assertRaises(ValueError):
            fixed_order_contrast([0, 1], [0, float("nan")])


if __name__ == "__main__":
    unittest.main()
