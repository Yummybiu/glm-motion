import itertools
import math
import unittest

from relation_pairs import joint, matched


class RelationEvaluation(unittest.TestCase):
    labels = ["++", "-+", "+-"]
    good = [(1., 2.), (-1., 1.), (2., -1.)]

    def test_independent(self):
        summary = joint(self.labels + [None], self.good + [(0, -3)])
        self.assertEqual((summary["n"], summary["unknown"], summary["correct"]), (3, 1, 3))
        self.assertEqual(summary["cells"]["--"]["n"], 0)

    def test_not_complements(self):
        result = matched(self.labels, [(v, -v) for v, _ in self.good], [[0, 1, 2]])
        self.assertEqual(result["correct"], 0)
        self.assertEqual(result["by_changed_predicate"][0]["change_correct"], 1)
        self.assertEqual(result["by_changed_predicate"][0]["stable_correct"], 0)

    def test_tie_included(self):
        margins = [(1, 0), *self.good[1:]]
        self.assertEqual(joint(self.labels, margins)["unresolved"], 1)
        q = matched(self.labels, margins, [[0, 1, 2]])
        self.assertEqual((q["n"], q["correct"], q["unresolved"]), (1, 0, 1))

    def test_swapped_signs_dont_count(self):
        q = matched(self.labels, [(-a, -b) for a, b in self.good], [[0, 1, 2]])
        for v in q["by_changed_predicate"].values():
            self.assertEqual((v["change_correct"], v["stable_correct"]), (0, 0))

    def test_all_possible_predictions(self):
        for row in itertools.product([-1, 0, 1], repeat=6):
            xs = list(zip(row[::2], row[1::2]))
            q = matched(self.labels, xs, [[0, 1, 2]])
            self.assertEqual(q["correct"], int(joint(self.labels, xs)["correct"] == 3))
            self.assertEqual(q["unresolved"], int(0 in row))
            self.assertEqual(q["by_changed_predicate"][1]["stable_correct"], int(row[0] == row[4] == 1))

    def test_empty(self):
        self.assertEqual(matched([], [], [])["n"], 0)
        self.assertEqual(joint([], [])["correct"], 0)

    def test_no_reuse(self):
        for groups in ([[1, 1]], [[0, 1], [0, 2]], [[0]], [[1, 2]]):
            with self.assertRaises(ValueError):
                matched(self.labels, self.good, groups)

    def test_bad_indices(self):
        for i in (-1, True, 4, 0.5):
            with self.assertRaises(ValueError):
                matched(self.labels, self.good, [[0, i]])
        with self.assertRaises(ValueError):
            matched(["++", None], self.good[:2], [[0, 1]])

    def test_bad_data(self):
        for v in (True, math.inf, math.nan, "1"):
            with self.assertRaises(ValueError):
                joint([None], [(v, 0)])
        with self.assertRaises(ValueError):
            joint(["?"], [(1, 1)])
        with self.assertRaises(ValueError):
            joint(["+-"], [])


if __name__ == "__main__":
    unittest.main()
