import itertools
import math
import random
import unittest

from verified_rerank import Ranking, Rule


def full(v, q, rule):
    # Independent exhaustive calculation. Use tightest possible upper bound
    # only in the actual algorithm.
    if not v:
        return "empty", None, None
    b = rule.allowance
    if rule.mode == "correction":
        scores = {i: v[i] + sorted((-b, b, q[i]))[1] for i in v}
    else:
        scores = {i: min(v[i] + b, q[i]) for i in v}
    best = max(scores.values())
    if best <= rule.threshold:
        return "below", None, None
    winners = [i for i in scores if scores[i] == best]
    if len(winners) != 1:
        return "tie", None, best
    return "selected", winners[0], best


def reader(data):
    return lambda ids: {i: data[i] for i in reversed(ids)}


class RerankTests(unittest.TestCase):
    def verify(self, v, q, rule, batch):
        r = Ranking(v, rule)
        ans = r.run(reader(q), batch=batch)
        self.assertTrue(ans.exact)
        self.assertEqual((ans.status, ans.site, ans.score), full(v, q, rule))
        seen = [i for i, _ in r.evidence]
        self.assertEqual((ans.reads, ans.total), (len(set(seen)), len(v)))
        self.assertEqual(seen, sorted(v, key=lambda i: (-rule.upper(v[i]), i))[:len(seen)])
        if ans.max_unread is not None:
            if ans.score is None:
                self.assertLessEqual(ans.max_unread, rule.threshold)
            else:
                self.assertLess(ans.max_unread, ans.score)
        self.assertEqual(r.run(None), ans)

    def test_enumerate(self):
        grid = (-1.0, 0.0, 1.0)
        for n in range(4):
            for x in itertools.product(grid, repeat=n*2):
                v = dict(enumerate(x[:n]))
                q = dict(enumerate(x[n:]))
                for mode in ("support", "correction"):
                    for width in (1, 2, 4):
                        self.verify(v, q, Rule(1.0, mode), width)

    def test_float_roundoff_and_nonzero_thresholds(self):
        rng = random.Random(71)
        for mode in ("support", "correction"):
            for b in (0, 0.3, 1, 1000):
                for _ in range(30):
                    v = {31*i: rng.gauss(0, 1) for i in range(rng.randrange(1, 90))}
                    q = {i: rng.gauss(0, 1) for i in v}
                    self.verify(v, q, Rule(b, mode, rng.gauss(0, 1)), rng.randrange(1, 12))
        near = math.nextafter(1.0, 0.0)
        self.verify({0: 1., 1: near}, {0: 1., 1: 2.}, Rule(1), 1)

    def test_unread_can_tie(self):
        r = Ranking({3: 2., 2: 1.}, Rule(1.))
        p = r.run(reader({3: 0.}), limit=1)
        self.assertEqual((p.status, p.site, p.score, p.max_unread), ("review", None, None, 2.0))
        self.assertEqual(r.offer(), (2,))
        self.assertEqual(r.run(reader({2: 999.})).status, "tie")

    def test_budget_and_resume(self):
        r = Ranking({0: 0.0, 4: .5, 1: -.6}, Rule(1.0, "support"))
        read = reader({0: .7, 4: -2, 1: 80.0})
        self.assertFalse(r.run(read, limit=0).exact)
        self.assertFalse(r.run(read, limit=1, batch=3).exact)
        replay = Ranking({0: 0.0, 4: .5, 1: -.6}, Rule(1., "support"))
        replay.accept(r.evidence)
        ans = r.run(read)
        self.assertEqual(replay.run(read), ans)
        self.assertEqual((ans.site, ans.reads, ans.total), (0, 2, 3))
        with self.assertRaises(ValueError):
            r.accept([(1, 80.)])

    def test_zero_cost_denial(self):
        r = Ranking({3: -3., 8: -1.}, Rule(1.))
        self.assertEqual((r.run(None).status, r.evidence), ("below", ()))

    def test_bad_batch_is_atomic(self):
        for data in ([], [(0, .1), (1, math.nan)], [(0, 1), (0, 2)],
                     [(2, 1)], [(1, 2), (0, 3)], [(False, 1)]):
            r = Ranking({0: 2, 1: 1.}, Rule(2))
            with self.assertRaises(ValueError):
                r.accept(data)
            self.assertFalse(r.evidence)
        for response in ({}, {False: 1}, {0: 1, 1: 2}):
            with self.assertRaises(ValueError):
                r.run(lambda _: response)
            self.assertFalse(r.evidence)

    def test_invalid_data(self):
        for v in [math.nan, math.inf, -math.inf, "4", True]:
            with self.assertRaises(ValueError):
                Ranking({1: v}, Rule(1))
            with self.assertRaises(ValueError):
                Rule(v)
        for n in (-1, 0.1, False):
            with self.assertRaises(ValueError):
                Ranking({n: 0}, Rule(2))
            with self.assertRaises(ValueError):
                Ranking({}, Rule(1)).run(None, limit=n)
        with self.assertRaises(ValueError):
            Ranking({1: 1.e308}, Rule(1.e308))
        with self.assertRaises(ValueError):
            Rule(-1)
        with self.assertRaises(ValueError):
            Rule(1, "invalid")
        with self.assertRaises(ValueError):
            Ranking({}, Rule(1)).run(None, batch=0)


if __name__ == "__main__":
    unittest.main()
