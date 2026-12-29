import unittest

import numpy as np

from selective_evidence import additive_control, audit, contrasts


class TestSelectiveEvidence(unittest.TestCase):
    def setUp(self):
        self.s = np.array([[[1, 1], [1, -1], [-1, 1], [-1, -1]]], dtype=float)

    def test_both_slots(self):
        a = audit(self.s)
        self.assertEqual((a["correct"], a["mixed_both"], a["same_both"]), (8, 2, 2))
        self.assertEqual((a["target_both"], a["distractor_both"]), (4, 4))
        self.assertEqual(a["all_eight"], 1)
        self.assertEqual(a["distractor_abs"], 0)
        self.assertEqual(a["target_abs"], 2)

    def test_always_wrong_slot(self):
        a = audit(self.s[:, :, ::-1])
        self.assertEqual((a["target_direction"], a["distractor_flips"]), (0, 4))
        self.assertEqual((a["mixed_both"], a["same_both"]), (0, 2))
        self.assertEqual(a["interaction_positive"], 0)

    def test_preference_without_accuracy(self):
        a = audit(self.s + 3)
        self.assertEqual(a["mixed_rank_both"], 1)
        self.assertEqual(a["target_direction"], 4)
        self.assertEqual(a["target_both"], 0)
        self.assertEqual(a["distractor_flips"], 0)
        self.assertEqual(a["distractor_both"], 2)

    def test_one_changed_answer(self):
        self.s[0, 1, 1] = 0.5
        a = audit(self.s)
        self.assertEqual((a["correct"], a["distractor_flips"]), (7, 1))
        self.assertEqual((a["mixed_both"], a["same_both"]), (1, 2))
        self.assertEqual((a["target_both"], a["distractor_both"]), (3, 3))

    def test_ties_never_succeed(self):
        a = audit(np.zeros((2, 4, 2)))
        self.assertEqual((a["ties"], a["correct"]), (16, 0))
        self.assertEqual(a["target_both"] + a["distractor_both"], 0)
        self.assertEqual(a["mixed_rank_both"], 0)

    def test_swapping_slots_preserves_counts(self):
        x = np.arange(-3, 5).reshape(1, 4, 2)
        self.assertEqual(audit(x), audit(x[:, [0, 2, 1, 3], ::-1]))

    def test_indices(self):
        vals = contrasts(np.arange(8).reshape(1, 4, 2))
        self.assertEqual([x[0].tolist() for x in vals],
                         [[0, 2, 1, 5], [4, 6, 3, 7], [0, 4, 1, 3], [2, 6, 5, 7]])

    def test_invalid(self):
        for x in [self.s[0], [], np.zeros((0, 4, 2)), self.s * np.nan, self.s * np.inf]:
            with self.assertRaises(ValueError):
                audit(x)


class TestAdditiveControl(unittest.TestCase):
    def test_additive_scores_unchanged(self):
        s = [[1, -1], [3, 1], [-2, -4]]
        np.testing.assert_allclose(additive_control(s, [0, 1, 1]), s)

    def test_offsets_exclude_whole_session(self):
        s = [[4, -4], [10, 0], [1, 3]]
        got = additive_control(s, ["x", "x", "y"])
        np.testing.assert_allclose(got, [[-1, 1], [4, 6], [6.5, -2.5]])
        np.testing.assert_allclose(got.mean(1), np.mean(s, axis=1))

    def test_invalid_groups_and_scores(self):
        for groups in [[1, 1], [0], [1, np.nan], [[1], [2]]]:
            with self.assertRaises(ValueError):
                additive_control([[0, 1], [1, 1]], groups)
        for scores in [[[0], [1]], [[0, 0], [1, np.nan]], [[1, 0, 1], [0, 1, 1]]]:
            with self.assertRaises(ValueError):
                additive_control(scores, [0, 1])


if __name__ == "__main__":
    unittest.main()
