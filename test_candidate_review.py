import unittest

from candidate_review import Candidate, Evidence, review, twice


class TestCandidateReview(unittest.TestCase):
    def setUp(self):
        self.a = Candidate(1, 2, 4, 8, 9, 2.0)
        self.b = Candidate(10, 11, 12, 14, 15, 1.0)

    @staticmethod
    def reject(item):
        return Evidence(item.action, item.action+1, True)

    def test_timing(self):
        for ts in [(2, 2, 4, 8, 9), (1, 2, 9, 8, 10), (1, 2, 4, 8, 8)]:
            with self.assertRaises(ValueError):
                Candidate(*ts, 1)
        self.assertEqual(Candidate(1, 2, 2, 2, 3, 1).frames, (1, 2, 2, 2, 3))

    def test_no_budget_no_read(self):
        self.assertEqual(review([self.a], self.fail, budget=0).reason, 'unreviewed')
        with self.assertRaises(ValueError):
            review([], self.fail, budget=-1)

    def test_move_all_five_points(self):
        r = review([self.b, self.a], self.reject, budget=1)
        self.assertEqual(r.candidate, self.b)
        self.assertEqual(r.reason, 'unreviewed')
        self.assertEqual(r.used, (Evidence(4, 5, True),))

    def test_do_not_blacklist_the_whole_break(self):
        c = Candidate(1, 2, 5, 8, 9, 1)
        self.assertEqual(review([self.a, c], self.reject, budget=1).candidate, c)

    def test_keep_leader(self):
        def probe(c):
            self.assertEqual(c, self.a)
            return Evidence(4, 4, False)
        result = review([self.b, self.a], probe, budget=2)
        self.assertEqual(result.reason, 'not_excluded')
        self.assertEqual(len(result.used), 1)

    def test_ties_and_rejection(self):
        c = Candidate(1, 2, 5, 8, 9, 1)
        self.assertEqual(review([self.b, c], self.fail, budget=1).reason, 'tied')
        self.assertEqual(review([self.a, self.b, c], self.reject, budget=1).reason, 'tied')
        self.assertIsNone(review([self.b], self.reject, budget=1).candidate)
        self.assertIsNone(review([Candidate(*c.frames, 0.)], self.fail, budget=1).candidate)

    def test_binding_and_margin(self):
        self.assertTrue(twice(2, -1))
        self.assertFalse(twice(2, 0))
        self.assertFalse(twice(-2, 1))
        with self.assertRaises(ValueError):
            twice(float('nan'), 1)
        with self.assertRaises(ValueError):
            review([self.b], lambda c: Evidence(4, 5, True), budget=1)
        with self.assertRaises(ValueError):
            review([self.a, self.a], self.reject, budget=1)
