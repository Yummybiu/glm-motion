import unittest

import numpy as np

from motion_support import (acquire, coverage_matrix, distances, greedy,
                            transfer, uncertainty_weights, visual_support)
from support_review import review_order, revisit


class SupportTests(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(3).normal(size=(18, 3, 12, 2))
        self.d = distances(x, [str(i // 2) for i in range(18)])

    def test_mirror_and_no_self(self):
        x = np.random.default_rng(2).normal(size=(3, 3, 12, 2))
        x[2] = x[0, ::-1][:, [i ^ 1 for i in range(12)]]
        x[2, :, :, 0] *= -1
        d = distances(x, ["a", "a", "b"])
        self.assertTrue(np.isposinf(d[0, :, :2]).all())
        np.testing.assert_array_equal(d[0, :, 2], np.zeros(3))
        with self.assertRaises(ValueError):
            coverage_matrix(d, 2)

    def test_greedy_against_slow(self):
        a = coverage_matrix(self.d)
        plan = greedy(a, 12)
        self.assertEqual(plan, greedy(a, 12, plan[:4]))
        for i, j in enumerate(plan):
            score = lambda c: a[:, list(plan[:i]) + [c]].max(1).sum()
            self.assertAlmostEqual(score(j), max(map(score, range(a.shape[1]))))
        with self.assertRaises(ValueError):
            greedy(a, 12, prefix=(0, 0))

    def test_no_unread_scores(self):
        used = []
        def read(i, off):
            used.append((i, off))
            return list(range(6))
        result = acquire(self.d, read, 12, first=7)
        self.assertEqual(result.first, greedy(coverage_matrix(self.d), 7))
        self.assertEqual(used, [(i, o) for i in result.chosen for o in (0, 3)])
        self.assertEqual(len(set(used)), 24)
        p, refs = transfer(self.d[:, :, result.chosen], result.beliefs)
        for i, nn in enumerate(refs):
            self.assertTrue(all(result.chosen[j] // 2 != i // 2 for j in nn.ravel()))
        self.assertTrue((uncertainty_weights(p) >= 1).all())

    def test_invalid_rows_and_insufficient_evidence(self):
        with self.assertRaises(ValueError):
            visual_support(lambda _: (1., 1.))
        with self.assertRaises(ValueError):
            transfer(self.d[:, :, :3], np.eye(3))
        with self.assertRaises(ValueError):
            acquire(self.d, self.fail, 2, first=2)
        with self.assertRaises(ValueError):
            transfer(self.d, np.ones((18, 2)))

    def test_review_after_initial_only(self):
        chosen = tuple(range(9))
        reads = []
        def observe(i, alternate, shift):
            reads.append((i, alternate, shift))
            return [1., 0., 0.] if not alternate else [0., 6., 0.]
        result, selected = revisit(self.d, chosen, observe, 3)
        self.assertEqual(reads[:9], [(i, False, 0) for i in chosen])
        self.assertEqual(reads[9:], [(chosen[j], True, 0) for j in selected])
        self.assertEqual(sum(result.argmax(1)==1), 3)
        with self.assertRaises(ValueError):
            review_order(np.zeros_like(self.d), chosen, result)
        with self.assertRaises(ValueError):
            revisit(self.d, chosen, observe, 10)
