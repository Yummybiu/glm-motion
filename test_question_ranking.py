"""Scalar reference and counterexamples for strict retrieval."""
import itertools
import unittest

import numpy as np

from question_ranking import audit


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.t = np.array([[[1, 0], [0, 0], [0, 1]]])
        self.x = np.array([[[8, 7], [1, 9], [2, 8]]])

    def test_assignment_can_ignore_a_non_event(self):
        m = audit(self.x, self.t)
        self.assertEqual((m.first, m.second, m.both, m.exclusive_assignment), (1, 0, 0, 1))
        self.assertEqual(m.all_pairwise_win, 3)

    def test_assignment_can_hide_common_preference(self):
        x = [[[7, 6], [0, 0], [4, 5]]]
        m = audit(x, self.t)
        self.assertEqual((m.first, m.second, m.same_best, m.exclusive_assignment), (1, 0, 1, 1))

    def test_equality_is_not_a_hit(self):
        m = audit(np.zeros_like(self.x), self.t)
        self.assertEqual((m.first, m.second, m.both, m.same_best), (0, 0, 0, 0))
        self.assertEqual((m.ties_first, m.ties_second, m.assignment_ties), (1, 1, 1))

    def test_order_invariance(self):
        for p in itertools.permutations(range(3)):
            self.assertEqual(audit(self.x[:, p], self.t[:, p]), audit(self.x, self.t))

    def test_constant_does_not_rerank(self):
        self.assertEqual(audit(self.x + [100, -10], self.t), audit(self.x, self.t.astype(bool)))

    def test_direction_and_swapped_labels(self):
        for t in [self.t, self.t[:, :, ::-1]]:
            self.assertEqual(audit(t, t).both, 1)
            m = audit(1-t, t)
            self.assertEqual((m.both, m.exclusive_assignment, m.all_pairwise_win), (0, 0, 0))

    def test_shared_positive_and_negative(self):
        t = np.array([[[1, 0], [0, 0], [0, 1], [1, 1]]])
        self.assertEqual(audit(t, t).all_pairwise_win, 8)
        x = t.copy()
        x[0, -1] = 0
        m = audit(x, t)
        self.assertEqual((m.first, m.second, m.exclusive_assignment), (0, 0, 1))

    def test_invalid(self):
        for x, t in [(self.x[0], self.t[0]), (self.x, self.t[:, :2]), (self.x, self.t*2),
                     (self.x, self.t*0), (self.x, self.t.astype(float)+0.1),
                     (self.x*np.nan, self.t), (self.x[:0], self.t[:0])]:
            with self.assertRaises(ValueError):
                audit(x, t)

    def test_multiple_exclusives_against_scalar_oracle(self):
        rng = np.random.default_rng(301)
        t = np.tile([[1, 0], [0, 1], [0, 0], [1, 1], [0, 1], [1, 0]], (100, 1, 1))
        x = rng.integers(-5, 6, t.shape)
        both = assignment = n = 0
        for v, y in zip(x, t):
            wins = [v[i, q] > v[j, q] for i, j, q in itertools.product(range(6), range(6), range(2))
                    if y[i, q] and not y[j, q]]
            n += sum(wins)
            both += all(wins)
            assignment += all(v[i, 0]+v[j, 1] > v[i, 1]+v[j, 0] for i in [0, 5] for j in [1, 4])
        m = audit(x, t)
        self.assertEqual((m.both, m.exclusive_assignment, m.all_pairwise_win), (both, assignment, n))


if __name__ == "__main__":
    unittest.main()
