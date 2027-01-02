from itertools import product
from math import exp, tanh
from statistics import median
import unittest

import numpy as np

from anchor_paths import around


def enumerate_law(scores, locks, cost, sharp, side):
    # The first score belongs to the free anchor.
    z = [tanh(x / median(map(abs, scores))) / 2 for x in scores[1:]]
    n = len(z)
    total = np.zeros(n + 1)
    best = np.full(n + 1, -np.inf)
    obs = np.zeros((n, n + 1))
    for states in product((0, 1), repeat=n):
        if any(v and 2 * states[j-1] - 1 != v for j, v in locks):
            continue
        v = (0,) + states
        change = sum(a != b for a, b in zip(v, states))
        logw = (sum((2 * a - 1) * b for a, b in zip(states, z)) - cost * change) * sharp
        idx = next((i for i in range(n) if states[i]), n)
        best[idx] = max(logw, best[idx])
        total[idx] += exp(logw)
        obs[:, idx] += exp(logw) * np.array(states)
    np.testing.assert_allclose(total / total.sum(), side.probability, atol=1e-12)
    np.testing.assert_allclose(best, side.path, atol=1e-12)
    np.testing.assert_allclose(obs / total.sum(), list(side._joint()), atol=1e-12)
    for tolerance, acc in product((0, 1, n + 1), (.5, .84, 1.)):
        def score(mass):
            return max([0.] + [sum(mass[d:min(n, d+tolerance+1)])
                              for d in range(n) if best[d] > -np.inf])
        for tick, ph, gain in side.probes(tolerance=tolerance, accuracy=acc):
            j = side.clock.index(tick)
            yes = obs[j] * acc + (total - obs[j]) * (1.-acc)
            value = (score(yes) + score(total-yes) - score(total)) / total.sum()
            np.testing.assert_allclose([ph, gain], [obs[j].sum()/total.sum(), value], atol=1e-12)


class PassageTests(unittest.TestCase):
    def test_exact_conditional_law_both_directions(self):
        points = [-.1, -.2, .4, .5, -.8, -.3, 1.]
        for k, sharp in ((0., 1.), (2., .6), (1., 3.)):
            for clamp in ([], [(1, 0), (3, -1)], [(1, -1), (2, 1), (4, -1)], [(6, 1)]):
                right = around(points, 0, cost=k, sharpness=sharp, edits=clamp).right
                left = around(points[::-1], 6, cost=k, sharpness=sharp,
                              edits=[(6-i, sign) for i, sign in clamp]).left
                for d in (left, right):
                    enumerate_law(points, clamp, k, sharp, d)
                    self.assertEqual(list(d.readable),
                                     [j not in dict(clamp) for j in range(1, 7)])

    def test_locked_first_and_missing(self):
        states = [1., -1., -.2, -.3, 1.]
        proof = [(0, 1), (1, -1), (3, -1), (4, 1)]
        prob = around(states, 2, edits=proof)
        for rule in ('risk', 'median', 'mode', 'path', 'symmetric'):
            self.assertEqual(prob.propose(rule), (0, 1, 3, 4))
        self.assertEqual(list(prob.options()), [])
        partial = around(states, 2, observed=[True, False, True, True, True], edits=[(0, 1)])
        self.assertIsNone(partial.propose())
        self.assertEqual([x[0] for x in partial.options()], [3, 4])

    def test_no_grip_mass_and_short_inputs(self):
        for scores in ([0], [1., -1.], [-1.] * 200):
            out = around(scores, 0, cost=70., sharpness=100.)
            self.assertIsNone(out.propose())
            self.assertTrue(all(g == 0. for i, p, g in out.options()))
            self.assertTrue(np.all(np.isfinite(out.right.probability)))
            self.assertAlmostEqual(out.left.probability[-1], 1.)
        self.assertIsNone(around([-1., -1., -1.], 1).propose('path'))

    def test_risk_cannot_put_a_known_grip_inside(self):
        model = around([.1] * 11, 5, cost=1.2, edits=[(4, 1), (6, 1)])
        self.assertEqual(model.propose(), (4, 5, 5, 6))
        self.assertAlmostEqual(model.left.confidence(), 1.)
        self.assertTrue(all(g < 1e-12 for _, _, g in model.options()))

    def test_joint_gain_is_conditional_on_other_side(self):
        model = around([.3, .1, -.1, -.1, .2, -.4, .2], 3)
        options = dict((i, g) for i, _, g in model.options(tolerance=0))
        for t, _, value in model.right.probes(tolerance=0):
            self.assertAlmostEqual(options[t], value * model.left.confidence(tolerance=0))
        self.assertTrue(max(options.values()) > .01)
        self.assertTrue(all(g < 1e-12 for i, _, g in model.options(accuracy=.5)))

    def test_missing_and_malformed(self):
        for kw in (dict(edits=[(0, 1)]), dict(edits=[(1, -1), (1, -1)]),
                   dict(edits=[(1, False)]), dict(edits=[(2, 0)]), dict(sharpness=0),
                   dict(observed=[True]), dict(observed=[True, False], edits=[(1, 1)]),
                   dict(cost=float('inf')), dict(cost=True), dict(observed=[0, 1])):
            with self.assertRaises(ValueError):
                around([1, 2], 0, **kw)
        model = around([1, 2], 0)
        with self.assertRaises(ValueError):
            model.propose('risk', tolerance=-1)
        with self.assertRaises(ValueError):
            model.propose('typo')
        with self.assertRaises(ValueError):
            list(model.options(accuracy=0.))
        with self.assertRaises(ValueError):
            model.right.probability[1] = 3
        with self.assertRaises(ValueError):
            around([float('nan')], 0)


if __name__ == '__main__':
    unittest.main()
