import itertools
import math
import unittest

from transition_eval import brackets, match


class TransitionEvalTest(unittest.TestCase):
    def test_direction(self):
        self.assertEqual(brackets(range(6), [1, 0, -1, -1, 0, 1], 3),
                         ([(0, 2, -1), (3, 5, 1)], []))

    def test_unknown(self):
        self.assertEqual(brackets([3, 4], [0, 0], 1), ([], [(3, 4)]))
        self.assertEqual(brackets(range(6), [0, 1, 0, 1, -1, 0], 3),
                         ([(3, 4, -1)], [(0, 1), (1, 3), (4, 5)]))

    def test_long_gap(self):
        self.assertEqual(brackets([0, .1, .3, 8], [1, 0, 0, -1], 1), ([], [(0, 8)]))

    def test_bad_clock(self):
        for t, y, h in [([], [], 1), ([0, 1], [1], 1), ([1, 1], [0, 1], 1),
                        ([1, 0], [1, 1], 1), ([0], [2], 1), ([0], [0], 0),
                        ([math.nan], [0], 1), ([0], [True], 1)]:
            with self.assertRaises(ValueError):
                brackets(t, y, h)

    def test_no_positive(self):
        self.assertEqual(match([], [], 1)["extra"], 0)
        self.assertEqual(match([], [(2, 1, 1)], 1)["extra"], 1)
        self.assertEqual(match([(0, 1, 1)], [], 1)["missed"], 1)

    def test_no_double_count(self):
        res = match([(5, 6, -1)], [(5, -1, .2), (6.1, -1, 1), (5.5, 1, 1)], .5)
        self.assertEqual((res["hit"], res["extra"], res["missed"]), (1, 2, 0))
        self.assertEqual(res["matches"], [(0, 0)])

    def test_direction_mismatch(self):
        out = match([(0, 1, -1)], [(.5, 1, 1)], 100)
        self.assertEqual((out["hit"], out["missed"], out["extra"]), (0, 1, 1))

    def test_tolerance(self):
        self.assertEqual(match([(1, 2, 1)], [(2.5, 1, .3)], .5)["hit"], 1)
        self.assertEqual(match([(1, 2, 1)], [(2.5, 1, .3)], .49)["hit"], 0)

    def test_cardinality_before_distance(self):
        ref = [(4, 5, 1), (7, 8, 1)]
        pred = [(5, 1, .7), (2, 1, .2)]
        self.assertEqual(match(ref, pred, 2),
                         dict(matches=[(0, 1), (1, 0)], hit=2, extra=0, missed=0, error=4.))

    def test_order(self):
        ref = [(4, 5, 1), (1, 3, -1)]
        pred = [(0, -1, 2), (2, -1, 3), (4, 1, 4)]
        for r in itertools.permutations(ref):
            for p in itertools.permutations(pred):
                out = match(r, p, 2)
                self.assertEqual((out["hit"], out["extra"], out["error"]), (2, 1, 0))
                for i, j in out["matches"]:
                    self.assertEqual(r[i][2], p[j][1])

    def test_invalid(self):
        for ref, p, tol in [([(1, 1, 1)], [], 0), ([(2, 1, 1)], [], 0),
                            ([(0, 2, 1), (1, 3, 1)], [], 1),
                            ([(0, 1, 0)], [], 0), ([], [(1, 2, 3)], 1),
                            ([], [(0, 1, math.inf)], 0), ([], [], -1)]:
            with self.assertRaises(ValueError):
                match(ref, p, tol)


if __name__ == "__main__":
    unittest.main()
