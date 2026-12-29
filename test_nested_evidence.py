import itertools
import unittest

from nested_evidence import compare, outcome, summarize


class NestedEvidenceTests(unittest.TestCase):
    def test_complete_truth_table(self):
        for a, b in itertools.product([-2., 0, 1.5], repeat=2):
            got = outcome(a, b)
            if not a or not b:
                self.assertEqual(got, "tie")
            elif a < 0 < b:
                self.assertEqual(got, "conflict")
            else:
                self.assertEqual(got, int(a > 0)+int(b > 0))

    def test_denominators(self):
        a = summarize([None, 0, 0, 1, 1, 2, 2, 2], [
            (0, 0), (-1, -1), (1, -1), (1, -2), (-1, 2), (0, 1), (-1, 1), (2, 3)])
        self.assertEqual((a["known"], a["unknown"], a["both_correct"]), (7, 1, 3))
        self.assertEqual(a["totals"], [2, 2, 3])
        self.assertEqual(a["hits"], [1, 1, 1])
        self.assertEqual(a["false_single"], 1)
        self.assertEqual((a["same_conflicts"], a["same_ties"]), (1, 1))
        self.assertEqual((a["all_conflicts"], a["all_ties"]), (2, 1))
        self.assertEqual(a["correct_change"], 1)
        self.assertEqual((a["should_agree"], a["should_change"]), (5, 2))
        self.assertAlmostEqual(a["macro"], 4/9)

    def test_missing_class_is_not_perfect(self):
        self.assertIsNone(summarize([None], [(0, 1)])["macro"])
        self.assertIsNone(summarize([0, 2], [(-1, -1), (1, 1)])["macro"])
        self.assertIsNone(summarize([], [])["macro"])

    def test_paired_counts(self):
        a = compare([None, 0, 0, 1, 1, 1, 2],
                    [(1, 1), (-1, 0), (-1, -1), (1, -1), (1, -1), (-1, -1), (1, 1)],
                    [(1, 1), (-1, -1), (1, 1), (0, -1), (1, -1), (1, -1), (-1, 1)])
        self.assertEqual(a["should_change"], dict(rescued=1, damaged=1, still_correct=1, still_wrong=0))
        self.assertEqual(a["should_agree"], dict(rescued=1, damaged=2, still_correct=0, still_wrong=0))

    def test_bad_inputs(self):
        for v in [True, "A", None, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                outcome(1, v)
        for v in [-1, 3, False, "2", 1.0]:
            with self.assertRaises(ValueError):
                summarize([v], [(1, 2)])
        for truth, pairs in [([0], []), ([], [(0, 3)]), ([1], [(1,)]), ([1], [(2, 1, -1)])]:
            with self.assertRaises(ValueError):
                summarize(truth, pairs)
        with self.assertRaises(ValueError):
            compare([1], [(1, 2)], [])

    def test_each_known_row_has_one_outcome(self):
        labels = [0, 1, 2, None]*9
        pairs = list(itertools.product([-1, 0, 1], repeat=2))*4
        a = summarize(labels, pairs)
        self.assertEqual(sum(sum(r.values()) for r in a["matrix"].values()), len(labels)-a["unknown"])
        b = compare(labels, pairs, [(0, 0)]*len(labels))
        self.assertEqual(sum(v["damaged"] for v in b.values()), a["both_correct"])


if __name__ == "__main__":
    unittest.main()
