import unittest

import numpy as np

from layer_probe import FrameProbe, paired_controls, score_pairs


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(11, 3, 8))
        self.s = ["S" + str(i // 2) for i in range(len(self.x))]
        self.q = [0, 7, 2]
        self.b = [2, 0, 10, 1, 5, 7, 8]

    def test_reference_implementation(self):
        d = FrameProbe(self.x, self.s).compare(self.q, self.b)
        self.assertEqual(d.shape, (3, 3, 7))
        for i, q in enumerate(self.q):
            allowed = [j for j in self.b if self.s[j] != self.s[q]]
            mu = self.x[allowed].mean((0, 1))
            centered = self.x - mu
            f = centered / np.linalg.norm(centered, axis=2, keepdims=True)
            for j, k in enumerate(self.b):
                if k in allowed:
                    expected = 1. - (f[q] @ f[k].T).max(1)
                    np.testing.assert_allclose(d[i, :, j], expected, atol=1e-12)
                else:
                    self.assertTrue(np.isinf(d[i, :, j]).all())

    def test_excluded_do_not_move_center(self):
        before = FrameProbe(self.x, self.s).compare([0], self.b)
        copy = self.x.copy()
        copy[[1, 3, 4, 6, 9]] = 200.
        after = FrameProbe(copy, self.s).compare([0], self.b)
        np.testing.assert_allclose(before, after)

    def test_affine_and_frame_order(self):
        before = FrameProbe(self.x, self.s).compare(self.q, self.b)
        after = FrameProbe(3 * self.x[:, ::-1] + 4, self.s).compare(self.q, self.b)
        np.testing.assert_allclose(before, after[:, ::-1], atol=1e-12)

    def test_single_clip_feature(self):
        z = FrameProbe(self.x[:, :1], self.s).compare(self.q, self.b)
        self.assertEqual(z.shape, (3, 1, 7))

    def test_reject_invalid_indices_and_sessions(self):
        probe = FrameProbe(self.x, self.s)
        for q in ([], [0, 0], [0, -1], [True], [0.9], [11]):
            with self.assertRaises(ValueError):
                probe.compare(q, self.b)
        with self.assertRaises(ValueError):
            probe.compare([0], [0, 1])
        with self.assertRaises(ValueError):
            FrameProbe(self.x, self.s[:2])
        with self.assertRaises(ValueError):
            FrameProbe(self.x * np.nan, self.s)
        with self.assertRaises(ValueError):
            FrameProbe(self.x * 0., self.s).compare(self.q, self.b)

    def test_pairs_fixed_for_each_representation(self):
        d = np.array([[.4, .8, .01], [.1, .3, .02], [.3, .9, .33]])[:, None, :]
        labels = [2, 4, 3]
        refs = [2, 4, 3]
        pairs = paired_controls(d, labels, refs)
        np.testing.assert_array_equal(pairs, [[1, 0], [1, 0], [0, 1]])
        np.testing.assert_array_equal(score_pairs(d, pairs), [-1, 1])
        e = d.copy()
        e[0, 0, 0] = .8
        e[1, 0, 0] = .5
        np.testing.assert_array_equal(score_pairs(e, pairs), [1, 0])
        e[0, 0, 1] = np.inf
        with self.assertRaises(ValueError):
            score_pairs(e, pairs)
        with self.assertRaises(ValueError):
            paired_controls(e, labels, refs)
        with self.assertRaises(ValueError):
            paired_controls(d, labels, [2, 2, 1])
        with self.assertRaises(ValueError):
            score_pairs(d, ([-1], [0], [1]))


if __name__ == "__main__":
    unittest.main()
