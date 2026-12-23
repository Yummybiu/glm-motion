import unittest
from itertools import product

from forecast_audit import gap_peaks, run, compare, choices, ceiling
from transfer_replay import evidence


def state(i):
    return (5, 0, 0) if i < 16 else (0, 5, 0)


class ForecastReplayTests(unittest.TestCase):
    def test_endpoints_and_empty_intervals(self):
        values = [None] * 28
        values[0], values[9], values[10], values[-1] = 99, 1, 2, 3
        self.assertEqual(gap_peaks(values), [1, 2, 3])
        self.assertEqual(gap_peaks([None] * 28), [None] * 3)
        self.assertEqual(run([None] * 28, state)["winner"]["selected"], 1)

    def test_six_reads_and_fusion(self):
        calls = []

        def read(i):
            calls.append(i)
            return state(i)

        pred = run([None] * 28, read, fuse=True)
        self.assertEqual(calls, [0, 9, 18, 27, 12, 15])
        self.assertEqual(pred["reads"], 6)
        self.assertEqual(pred["winner"]["pair"], [15, 18])
        self.assertEqual(run([0] * 39, state)["windows"][-1]["start"], 11)

    def test_changed_gap_may_narrow_interval(self):
        a, b = [0] * 28, [0] * 28
        a[8], b[12] = 5, 6
        result = compare(run(a, state), run(b, state), [15, 16])
        change = result["changes"][0]
        self.assertTrue(change["possible"] and change["selected"] and change["pair"])
        self.assertFalse(result["before"]["bracket"])
        self.assertTrue(result["after"]["bracket"])
        self.assertTrue(result["pair_changed"])
        self.assertFalse(result["window_changed"])

    def test_controlled_comparisons(self):
        a = run([0] * 28, state)
        self.assertFalse(compare(a, a, [2, 4])["changes"][0]["possible"])
        for bad in (run([None] * 28, state), run([1] * 30, state)):
            with self.assertRaises(ValueError):
                compare(a, bad, [3, 4])
        with self.assertRaises(ValueError):
            run([0] * 27, state)
        with self.assertRaises(ValueError):
            gap_peaks([float("inf")] * 28)

    def test_ceiling_matches_all_assignments(self):
        for n in (28, 29, 39, 46):
            for states in ([state(i) for i in range(n)], [(1, 0, 0)] * n,
                           [(i % 5, i % 3, 0) for i in range(n)]):
                grid = choices(states)
                for t in range(n - 1):
                    truth = (t, t + 1)
                    brute = any(evidence(max(rows, key=lambda w: w["score"])["pair"], truth)["bracket"]
                                for rows in product(*grid))
                    out = ceiling(grid, truth)
                    self.assertEqual(brute, out["can_win"])
                    self.assertLessEqual(out["can_win"], out["can_decode"])
                    self.assertLessEqual(out["can_decode"], out["can_read"])

    def test_tied_scores_prefer_earlier_window(self):
        def action(score, pair):
            return {"score": score, "pair": pair, "frames": [0, 3, 6, 9, 18, 27]}
        good, bad = action(1, [3, 6]), action(1, [0, 3])
        self.assertTrue(ceiling([[good] * 3, [bad] * 3], (4, 5))["can_win"])
        out = ceiling([[bad] * 3, [good] * 3], (4, 5))
        self.assertTrue(out["can_decode"])
        self.assertFalse(out["can_win"])
