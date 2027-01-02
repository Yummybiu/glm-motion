import unittest

import numpy as np

from heldout_margin import HeldOutMargin


class MarginTest(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1., .013], [1., .008], [1., 0.]], dtype=np.float16)
        self.y, self.people = (-1, 1, -1), ('b', 'c', 'a')

    def test_half_scores_fail_on_nearly_parallel_examples(self):
        v = self.x.astype(np.float64)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        cos = v[:2] @ v[2]
        self.assertGreater(cos[1], cos[0])
        self.assertEqual(*cos.astype(np.float16))
        model = HeldOutMargin(self.x, self.people, self.y, 'a', 'phone', k=1)
        out = model.score(self.x[2:], 'a', 'phone')
        self.assertGreater(out[0], 0)
        self.assertAlmostEqual(out[0], cos[1] - cos[0], places=9)

    def test_size_imbalance_and_block_boundary(self):
        rng = np.random.default_rng(128)
        x = rng.standard_normal((84, 36)).astype(np.float16)
        q = rng.standard_normal((260, 36)).astype(np.float16)
        y = rng.choice([-1, 0, 1], size=len(x))
        people = ['abc'[j % 3] for j in range(len(x))]
        for k in (1, 3, 5):
            model = HeldOutMargin(x, people, y.tolist(), 'a', 'head', k=k)
            unit = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)
            cos = unit(q.astype(float)) @ unit(x.astype(float)).T
            def ref(sign):
                mask = (y == sign) & (np.array(people) != 'a')
                return np.sort(cos[:, mask], axis=1)[:, -k:].mean(axis=1)
            expected = ref(1) - ref(-1)
            actual = model.score(q, 'a', 'head')
            self.assertTrue(np.allclose(actual, expected, atol=6e-7, rtol=0))
            self.assertTrue(np.allclose(model.score(q[:1], 'a', 'head'), actual[:1], atol=6e-7))

    def test_never_use_current_user_or_unknowns(self):
        x = np.vstack((self.x, [0., 0.]))
        h = HeldOutMargin(x, (*self.people, 'b'), (*self.y, 0), 'a', 'head', k=1)
        self.assertGreater(h.score([[1., 0.]], 'a', 'head')[0], 0.)
        with self.assertRaises(ValueError):
            HeldOutMargin(x, (*self.people, 'b'), (*self.y, 0), 'a', 'head', k=2)

    def test_guardrails(self):
        model = HeldOutMargin(self.x, self.people, self.y, 'a', 'head', k=1)
        for obj in ([[0., 0.]], [[0., np.nan]], [1., 2.], [[1.]], [[1., 2., 3.]]):
            with self.assertRaises(ValueError):
                model.score(obj, 'a', 'head')
        for person, claim in (('a', 'phone'), ('b', 'head')):
            with self.assertRaises(ValueError):
                model.score(self.x, person, claim)
        for labels in ((True, -1, 1), (2, 1, -1), (1, -1)):
            with self.assertRaises(ValueError):
                HeldOutMargin(self.x, self.people, labels, 'a', 'phone', k=1)


if __name__ == '__main__':
    unittest.main()
