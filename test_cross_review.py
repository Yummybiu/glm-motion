from dataclasses import replace
import unittest

import numpy as np

from cross_review import apply_review, plan_review
from motion_support import distances, transfer


class ReviewTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(63)
        self.s = tuple(str(i // 2) for i in range(18))
        self.d = distances(rng.normal(size=(18, 3, 12, 2)), self.s)
        self.p = rng.dirichlet([1, 2, 3], 18)

    def test_never_use_query_session_scores(self):
        plan = plan_review(self.d, self.s, self.p, "0")
        a, refs = apply_review(self.d[:2], self.s, self.p, "0", plan)
        altered = self.p.copy()
        altered[:2] = np.nan
        self.assertEqual(plan, plan_review(self.d, self.s, altered, "0"))
        b, new_refs = apply_review(self.d[:2], self.s, altered, "0", plan)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(refs, new_refs)
        self.assertTrue((refs > 1).all())
        for i, rows in zip(plan.revised, plan.sources):
            for row in rows:
                self.assertTrue(all(self.s[j] not in ("0", self.s[i]) for j in row))

    def test_zero_and_all(self):
        baseline = plan_review(self.d, self.s, self.p, "new", 0)
        got = apply_review(self.d, self.s, self.p, "new", baseline)
        expected = transfer(self.d, self.p)
        np.testing.assert_allclose(got[0], expected[0])
        plan = plan_review(self.d, self.s, self.p, "new", 18)
        twice, _ = apply_review(self.d, self.s, self.p, "new", plan)
        np.testing.assert_allclose(twice, transfer(self.d, expected[0])[0])

    def test_bad_reference_plan(self):
        plan = plan_review(self.d, self.s, self.p, "0")
        bad = replace(plan, estimates=((1., 0., 0.),) + plan.estimates[1:])
        for group, item in (("1", plan), ("0", bad)):
            with self.assertRaises(ValueError):
                apply_review(self.d[:2], self.s, self.p, group, item)
        with self.assertRaises(ValueError):
            plan_review(self.d, self.s, self.p, "0", 18)
        with self.assertRaises(ValueError):
            plan_review(self.d, self.s, self.p, "0", policy="unknown")
