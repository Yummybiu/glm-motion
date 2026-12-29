import unittest
from dataclasses import FrozenInstanceError
from itertools import product

from duration_bounds import Span
from episode_check import Episode, Observation, check, example


class EpisodeCheckTest(unittest.TestCase):
    def setUp(self):
        self.x = Episode(1, Span(2, 5), Span(7, 10))
        self.old = [Observation(2, -1), Observation(5, 1),
                    Observation(7, 1), Observation(10, -1)]

    def test_synthetic_trace(self):
        a, b, c = example(10, "ge")
        self.assertEqual([v.status for v in (a, b, c)], ["review", "match", "review"])
        self.assertEqual((a.result.duration, b.result.duration), (Span(9, 16), Span(11, 15)))
        self.assertEqual(b.added, (1, 14))
        self.assertEqual(c.original, c.result)
        self.assertIn("interior_disagreement", c.reasons)
        self.assertEqual(c.max_gap, 3)

    def test_reusing_the_frames_for_a_new_question(self):
        for op, wanted in [("gt", "review"), ("ge", "match"), ("lt", "exclude"),
                           ("le", "review"), ("eq", "review")]:
            with self.subTest(op=op):
                self.assertEqual(example(11, op)[1].status, wanted)

    def test_one_inner_support(self):
        x = Episode(-1, Span(0, 1), Span(1, 5))
        rows = [Observation(0, 1), Observation(1, -1), Observation(5, 1)]
        r = check(x, rows, [Observation(3, -1)], "ge", 2)
        self.assertEqual(r.status, "match")
        self.assertEqual(r.result.end, Span(3, 5))
        self.assertEqual(r.result.duration, Span(2, 5))

    def test_both_brackets_get_tighter(self):
        r = check(self.x, self.old, [Observation(3, -1), Observation(8, -1)])
        self.assertEqual(r.result, Episode(1, Span(3, 5), Span(7, 8)))
        self.assertEqual(r.max_gap, 2)
        self.assertEqual(len(r.observations), 6)

    def test_no_invented_endpoint(self):
        with self.assertRaises(ValueError):
            check(self.x, self.old[:-1], self.old[-1:])
        with self.assertRaises(ValueError):
            check(self.x, [self.old[0], Observation(3, -1), *self.old[1:]])

    def test_unknown(self):
        for t, label in [(3, "start"), (6, "interior"), (8, "end")]:
            with self.subTest(t=t):
                rec = check(self.x, self.old, [Observation(t, 0)])
                self.assertEqual(rec.status, "review")
                self.assertIn(label + "_unknown", rec.reasons)
                self.assertEqual(rec.original, rec.result)

    def test_several_crossings(self):
        rows = [Observation(3, 1), Observation(4, -1), Observation(8, -1), Observation(9, 1)]
        r = check(self.x, self.old, rows)
        self.assertEqual(r.reasons, ("start_multiple_changes", "end_multiple_changes"))
        self.assertEqual(r.result, self.x)

    def test_conflicting_original(self):
        r = check(self.x, [Observation(2, 1)] + self.old[1:], [Observation(3, -1)])
        self.assertIn("start_disagreement", r.reasons)
        self.assertEqual(r.status, "review")

    def test_excluded_hypothesis_keeps_conflict(self):
        r = check(self.x, self.old, [Observation(6, -1)], "ge", 9)
        self.assertEqual(r.status, "exclude")
        self.assertEqual(r.reasons, ("interior_disagreement",))

    def test_immutable(self):
        r = check(self.x, self.old)
        self.old.clear()
        self.assertEqual(len(r.observations), 4)
        with self.assertRaises(FrozenInstanceError):
            r.observations[0].value = 0

    def test_bad_input(self):
        for v in [-2, 2, True, False, 1.0, "1", None]:
            with self.subTest(value=v), self.assertRaises(ValueError):
                Observation(1, v)
        for t in [-1, False, 1.5, "2"]:
            with self.subTest(time=t), self.assertRaises(ValueError):
                Observation(t, 1)
        for span in [Span(1, 1), Span(8, 10)]:
            with self.assertRaises(ValueError):
                Episode(1, span, Span(7, 11))
        with self.assertRaises(ValueError):
            Episode(0, Span(2, 4), Span(5, 8))
        with self.assertRaises(TypeError):
            check(None, self.old)
        with self.assertRaises(TypeError):
            Episode(1, None, Span(7, 11))

    def test_no_double_payment(self):
        for times in [[1], [11], [3, 3], [5], [8, 4]]:
            with self.subTest(times=times), self.assertRaises(ValueError):
                check(self.x, self.old, [Observation(t, 1) for t in times])
        with self.assertRaises(TypeError):
            check(self.x, self.old, [(3, 1)])

    def test_exhaustive_small_path(self):
        for values in product((-1, 0, 1), repeat=7):
            for target in (-1, 1):
                x = Episode(target, Span(0, 2), Span(4, 6))
                old = [Observation(i, values[i]) for i in (0, 2, 4, 6)]
                more = [Observation(i, values[i]) for i in (1, 3, 5)]
                r = check(x, old, more)
                good = (
                    values[0] == values[-1] == -target
                    and values[2:5] == (target, target, target)
                    and 0 not in values
                )
                self.assertEqual(r.status == "match", good)
                if good:
                    self.assertEqual(r.result.start.hi, values.index(target))
                    self.assertEqual(r.result.end.lo, 6 - values[::-1].index(target))
                else:
                    self.assertEqual(r.result, x)


if __name__ == "__main__":
    unittest.main()
