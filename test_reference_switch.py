import unittest

import numpy as np

from reference_switch import change_score, factorial, retrieve


class SwitchTest(unittest.TestCase):
    def setUp(self):
        self.target = np.array([[[0, 1], [1, 0]]])
        self.scores = np.eye(2)[self.target]

    def test_both_controls_change(self):
        out = factorial(self.scores, self.target)
        self.assertEqual(out, dict(blocks=1, correct=4, tied=0, by_question=[2, 2],
                                   both_questions=2, both_references=2, all_four=1,
                                   interaction_positive=1))

    def test_question_only(self):
        a = self.scores.copy()
        a[:, 1] = a[:, 0]
        result = factorial(a, self.target)
        self.assertEqual(result["both_questions"], 1)
        self.assertEqual(result["both_references"], 0)
        self.assertEqual(result["interaction_positive"], 0)

    def test_reference_only(self):
        a = self.scores.copy()
        a[:, :, 1] = a[:, :, 0]
        result = factorial(a, self.target)
        self.assertEqual(result["both_questions"], 0)
        self.assertEqual(result["both_references"], 1)

    def test_one_and_two_reversals(self):
        self.assertEqual(factorial(self.scores[:, ::-1], self.target)["correct"], 0)
        self.assertEqual(factorial(self.scores[:, ::-1, ::-1], self.target)["correct"], 4)

    def test_invalidate_ties(self):
        a = self.scores.copy()
        a[0, 0, 0] = 1.
        out = factorial(a, self.target)
        self.assertEqual((out["tied"], out["correct"], out["all_four"]), (1, 3, 0))
        self.assertEqual(out["interaction_positive"], 1)

    def test_wrong_structure(self):
        for bad in (np.zeros_like(self.target), self.target + 1, self.target[0]):
            with self.assertRaises(ValueError):
                factorial(self.scores, bad)
        for bad in (self.scores[0], self.scores[0:0], self.scores * np.nan):
            with self.assertRaises(ValueError):
                factorial(bad, self.target)

    def test_change(self):
        x = change_score([2, -3, 0], [[-1, 1], [-5, 6], [0, 1]])
        np.testing.assert_equal(x, [[1, -1], [-3, 3], [0, 0]])
        with self.assertRaises(ValueError):
            change_score([1, 2], [1, -1])

    def test_flexible_cases(self):
        gold = np.array([[[1, 0], [0, 1]], [[1, 1], [0, 0]], [[0, 1], [0, 1]]])
        x = np.array([[[3, 0], [0, 2]], [[2, 1], [0, -1]], [[1, 2], [0, 2]]])
        out = retrieve(x, x, gold)
        self.assertEqual((out["joint"], out["split"], out["split_hit"]), (3, 1, 1))
        self.assertEqual(out["total"]["hit"], 5)
        self.assertEqual(out["total"]["correct"], 6)
        self.assertEqual(out["questions"][1]["positive"], 2)

    def test_detail_cannot_change_slot(self):
        x = np.array([[[2, 1], [0, 2]]])
        y = np.array([[[1, 0], [0, 1]]])
        d = np.array([[[-1., np.nan], [np.nan, 1.]]])
        out = retrieve(x, d, y)
        self.assertEqual((out["split_selected"], out["split_hit"]), (1, 0))
        self.assertEqual(out["total"]["hit"], 1)
        with self.assertRaises(ValueError):
            retrieve(x, -d[..., ::-1], y)

    def test_abstain_on_ties(self):
        x = np.ones((1, 2, 2))
        y = np.array([[[1, 0], [0, 0]]])
        a = retrieve(x, x, y)["total"]
        b = retrieve(x, x, y, fallback=True)["total"]
        self.assertEqual((a["hit"], a["false_return"], a["tied"]), (0, 0, 2))
        self.assertEqual((b["hit"], b["false_return"]), (1, 1))

    def test_wrong_return_reasons(self):
        x = np.array([[[0., 1.], [0., 1.]]])
        y = np.array([[[1, 0], [0, 0]]])
        r = retrieve(x, x, y)["total"]
        self.assertEqual((r["hit"], r["wrong_slot"], r["false_return"]), (0, 1, 1))
        self.assertEqual(r["correct"], 0)

    def test_invalid_input(self):
        x = np.ones((2, 2, 2))
        for a, b, y in [(x, x[:1], x), (x[:0], x[:0], x[:0]), (x, x, x + 1),
                        (x[0], x[0], x[0]), (x * np.nan, x, x)]:
            with self.assertRaises(ValueError):
                retrieve(a, b, y)


if __name__ == "__main__":
    unittest.main()
