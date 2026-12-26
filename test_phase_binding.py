import unittest

from phase_binding import account, conditional_scores, gated_shift, plan, shift


class PhaseBinding(unittest.TestCase):
    def test_threshold_and_history(self):
        history = [0.04, 0.8, 0.1]
        self.assertEqual(shift(0.15, history), -1)
        self.assertEqual(shift(0.05, history), 1)
        self.assertEqual(shift(0.0501, history), 0)
        self.assertEqual(shift(0.1499, reversed(history)), 0)

    def test_plan(self):
        self.assertEqual(plan([17, 31, 56], -1), (17, 17, 31))
        self.assertEqual(plan([17, 31, 56], 1), (31, 56, 56))
        self.assertEqual(plan([17, 31, 56]), (17, 31, 56))

    def test_gated_direction(self):
        self.assertEqual(gated_shift(600, [11, 9], [12, 8]), -1)
        self.assertEqual(gated_shift(-600, [11, 9], [12, 8]), 1)
        self.assertEqual(gated_shift(40, [12, 8], [11, 9]), 0)
        self.assertEqual(gated_shift(600, [10, 8], [11, 9]), 0)
        self.assertEqual(gated_shift(0, [11, 9], [12, 8]), 0)
        with self.assertRaises(ValueError):
            gated_shift(0.05, [11, 9], [12, 8])

    def test_offset(self):
        raw = [[4, 10, 1], [2, 13, 0], [3, 10, 4]]
        moved = [[a + 4, b - 2, c + 5] for a, b, c in raw]
        for j in range(3):
            sc = conditional_scores(raw, j)
            self.assertEqual(sc, conditional_scores(moved, j))
            self.assertEqual(sc.index(max(sc)), j)

    def test_gains(self):
        base = dict(a=0, b=1, c=2, d=2, e=1)
        future = dict(a=1, b=0, c=2, d=0, e=1)
        valid = dict(a=[1], b=[1], c=[], d=[0, 2], e=[2])
        self.assertEqual(account(base, future, valid), dict(
            missed=2, rescued=1, lost=1, uncovered=1, original=2, selected=2))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            account({"a": 0}, {"b": 0}, {"a": [0]})
        with self.assertRaises(ValueError):
            shift(0.2, [1, 2, 3], 0)
        with self.assertRaises(ValueError):
            plan([1, 1, 2])
        with self.assertRaises(ValueError):
            conditional_scores([[0, 1, float("nan")]] * 3, 2)
