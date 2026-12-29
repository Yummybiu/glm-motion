import itertools
import unittest
from episode_proof import Reading, trace_path
from duration_bounds import Span


class TestProof(unittest.TestCase):
    def test_hidden_reversal(self):
        q = trace_path([Reading(i, observed, state) for i, (observed, state)
                        in enumerate(zip([1, -1, 1, -1, 1], [1, -1, -1, -1, 1]))])
        self.assertEqual([t.kind for t in q], ["fall", "negative", "rise"])
        self.assertEqual(q[1].internal, (1, 2, 3))
        self.assertEqual(q[1].conflicts, (2,))
        self.assertEqual(q[1].review_reasons(), ("review", ("observations_disagree",)))
        self.assertEqual(q[1].review_reasons("ge", 5)[0], "exclude")
        self.assertEqual(q[0].review_reasons(), ("match", ()))
        self.assertEqual(q[2].review_reasons(), ("match", ()))

    def test_short_and_censored(self):
        self.assertEqual(trace_path([Reading(6, 0, -1)]), ())
        seq = [Reading(7, 0, -1), Reading(10, 1, 1), Reading(16, -1, -1)]
        edge, gap, end = trace_path(seq)
        self.assertEqual(gap.bounds, Span(0, 9))
        self.assertEqual(gap.internal, (10,))
        self.assertEqual(gap.unknown, (7,))
        self.assertEqual(gap.review_reasons("gt", 0, 5),
                         ("review", ("unknown_observation", "large_gap", "threshold_uncertain")))
        self.assertEqual(edge.review_reasons()[0], "review")
        self.assertEqual(end.review_reasons(gap_limit=6), ("match", ()))
        self.assertEqual(len(trace_path(seq[1:])), 1)
        with self.assertRaises(ValueError):
            _ = end.bounds
        with self.assertRaises(ValueError):
            end.review_reasons("eq", 1)
        with self.assertRaises(ValueError):
            end.review_reasons(gap_limit=0)

    def test_change_direction_and_threshold(self):
        q = trace_path([Reading(j, v, v) for j, v in zip([2, 4, 9, 11], [-1, 1, 1, -1])])
        self.assertEqual(q[1].kind, "positive")
        self.assertEqual(q[1].bounds, Span(5, 9))
        self.assertEqual(q[1].review_reasons("gt", 5)[0], "review")
        self.assertEqual(q[1].review_reasons("ge", 5)[0], "match")
        self.assertEqual(q[1].review_reasons("ge", 10)[0], "exclude")
        self.assertEqual(q[1].review_reasons("lt", 5)[0], "exclude")

    def test_invalid(self):
        for v in [(1, True, 1), (1, 1, 0), (True, 0, 1), (0, 2, 1), (-1, 1, -1)]:
            with self.assertRaises(ValueError):
                Reading(*v)
        row = Reading(1, 0, -1)
        for rows in ([], [1], [row, row], [row, Reading(0, 1, 1)]):
            with self.assertRaises(ValueError):
                trace_path(rows)

    def test_all_paths(self):
        for n in range(1, 10):
            for seq in itertools.product([-1, 1], repeat=n):
                rows = [Reading(i * 2, s, s) for i, s in enumerate(seq)]
                traces = trace_path(rows)
                changes = sum(a != b for a, b in zip(seq, seq[1:]))
                self.assertEqual(len(traces), max(0, 2 * changes - 1))
                self.assertTrue(all(t.review_reasons() == ("match", ()) for t in traces))
                for j, t in enumerate(traces):
                    if not t.is_event:
                        self.assertEqual(t.start, traces[j - 1].start)
                        self.assertEqual(t.end, traces[j + 1].start)
                        expect = -1 if t.kind == "negative" else 1
                        self.assertTrue(t.internal)
                        self.assertTrue(all(seq[f // 2] == expect for f in t.internal))


if __name__ == "__main__":
    unittest.main()
