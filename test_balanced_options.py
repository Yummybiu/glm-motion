import unittest
import numpy as np

from balanced_options import assign, batches, beliefs, corrections, observe


class BalancedTests(unittest.TestCase):
    def setUp(self):
        self.d = np.ones((18, 3, 18))
        self.d[:, :, 12:] = np.inf
        self.groups = batches(self.d)
        self.schedule = assign(self.groups)

    def test_balance_over_six_global_shifts(self):
        assignment = np.zeros((18, 6), dtype=int)
        for shift in range(6):
            used = set()
            def read(i, offset):
                self.assertNotIn(i, used)
                used.add(i)
                assignment[i, offset] += 1
                return np.roll(np.arange(6), -offset)
            aligned = observe(assign(self.groups, shift=shift), read)
            self.assertEqual(len(used), 18)
            np.testing.assert_array_equal(aligned, np.tile(np.arange(6), (3, 6, 1)))
        np.testing.assert_array_equal(assignment, np.ones((18, 6)))

    def test_source_group_cannot_change_own_correction(self):
        a = np.random.default_rng(4).normal(size=(3, 6, 6))
        raw = corrections(a)
        a[1] *= -2000.
        different = corrections(a)
        for mode, original in raw.items():
            np.testing.assert_allclose(original[1], different[mode][1], atol=1e-12)

    def test_known_slot_bias(self):
        base = np.eye(6)[:3, None] * 2.
        bias = np.array([15., 0., 0., 0., 0., 0.])
        scores = base + np.stack([np.roll(bias, i) for i in range(6)])
        variants = corrections(scores)
        for name in ("position", "mean", "median"):
            out = beliefs(self.schedule, scores, variants[name])
            for j, group in enumerate(self.schedule):
                np.testing.assert_array_equal(out[list(group)].argmax(1), [j]*6)

    def test_malformed_schedules(self):
        with self.assertRaises(ValueError):
            observe([self.schedule[0]]*3, self.fail)
        with self.assertRaises(ValueError):
            batches(self.d, 5)
        with self.assertRaises(ValueError):
            corrections(np.zeros((1, 6, 6)))
        with self.assertRaises(ValueError):
            assign(self.groups, shift=-1)
