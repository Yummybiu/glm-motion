import itertools
import operator
import unittest
from duration_bounds import Span, Probe, compare, decide, duration, split


class TestDurationBounds(unittest.TestCase):
    def test_exhaustive_integer_support(self):
        ops = ["lt", "le", "eq", "ge", "gt"]
        spans = [Span(i, j) for i in range(6) for j in range(i, 6)]
        for a, b in itertools.product(spans, repeat=2):
            samples = [j - i for i in range(a.lo, a.hi + 1)
                       for j in range(b.lo, b.hi + 1)]
            nonnegative = [z for z in samples if z >= 0]
            if not nonnegative:
                with self.assertRaises(ValueError):
                    duration(a, b)
                continue
            bounds = duration(a, b)
            self.assertEqual(set(range(bounds.lo, bounds.hi + 1)), set(nonnegative))
            for op, t in itertools.product(ops, range(7)):
                y = [getattr(operator, op)(v, t) for v in nonnegative]
                expected = "match" if all(y) else "review" if any(y) else "exclude"
                self.assertEqual(compare(bounds, op, t), expected)
                verdict = "review" if min(samples) < 0 else expected
                self.assertEqual(decide(a, b, op, t), verdict)

    def test_synthetic_30fps(self):
        a, b = Span(30, 120), Span(630, 660)
        self.assertEqual(duration(a, b), Span(510, 630))
        self.assertEqual(decide(a, b, "ge", 600), "review")
        self.assertEqual(decide(a, b, "gt", 630), "exclude")
        self.assertEqual(decide(a, b, "ge", 510), "match")
        self.assertEqual(split(a, b, "ge", 600),
                         Probe("start", 75, ("review", "exclude")))
        self.assertIsNone(split(a, b, "le", 630))
        self.assertEqual(split(a, b, "lt", 600).branches, ("review", "match"))
        self.assertEqual(split(Span(30, 30), Span(629, 630), "ge", 600),
                         Probe("end", 629, ("exclude", "match")))

    def test_order_conflicts_are_not_negative_results(self):
        a, b = Span(4, 12), Span(5, 6)
        self.assertEqual(decide(a, b), "review")
        self.assertEqual(decide(a, b, "gt", 100), "review")
        self.assertEqual(split(a, b).branches[1], "order_conflict")
        with self.assertRaises(ValueError):
            decide(Span(7, 9), b)
        self.assertEqual(decide(Span(6, 6), Span(6, 6), "eq", 0), "match")

    def test_true_probes_resolve_every_exact_pair(self):
        for x in range(8):
            for y in range(x, 12):
                a, b = Span(0, 7), Span(0, 11)
                for _ in range(8):
                    p = split(a, b, "eq", 3)
                    if p is None:
                        break
                    if p.event == "start":
                        a = a.observed(p.at, x <= p.at)
                    else:
                        b = b.observed(p.at, y <= p.at)
                self.assertEqual(decide(a, b, "eq", 3),
                                 "match" if y - x == 3 else "exclude")

    def test_reject_invalid_input(self):
        for bad in [0.0, -1, False, "0", None]:
            with self.assertRaises(ValueError):
                Span(bad, 2)
            with self.assertRaises(ValueError):
                compare(Span(0, 3), "eq", bad)
        with self.assertRaises(ValueError):
            Span(4, 2)
        for pair in [("any", 1), ("==", 1)]:
            with self.assertRaises(ValueError):
                compare(Span(0, 4), *pair)
        for t, state in [(0, 1), (4, True), (0, False)]:
            with self.assertRaises(ValueError):
                Span(1, 4).observed(t, state)
