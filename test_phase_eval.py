"""Synthetic fixtures only. No weights, recordings or network required."""

import unittest

from phase_glm import QUESTIONS, STATES, prompts

from choose_evidence import select_pair, two_scores, verify_past
from phase_eval import evidence, paired_retrieval, paired_delta, rotation_readout, phase_counts
from phase_replay import ball_low, candidate_scores, replay, toy
from progression import transition_score
from relations import contact_margins, directed_scores, frame_interventions, undo_positions


class RetrievalTests(unittest.TestCase):
    def test_uncertain_contact_is_not_a_witness(self):
        self.assertEqual(evidence([0, 3, 5, 7], 2, 6, (8, 20)), (True, False))
        self.assertEqual(evidence([0, 3, 5, 7], 2, 6, (8, 20), True), (False, False))
        self.assertEqual(evidence([3, 4, 5, 7], 2, 6, (8, 20)), (False, False))
        self.assertEqual(evidence([6, 10, 14, 18], 2, 6, (8, 20), relaxed=True), (False, True))

    def test_strict_interval_and_malformed_ids(self):
        self.assertEqual(evidence([0, 2, 6, 7], 2, 6, (8, 20), True), (True, False))
        self.assertEqual(evidence([8, 9, 10, 20], 2, 6, (8, 20)), (False, True))
        for ids in ([1, 7, 7, 8], [1, 2, 3], [-1, 2, 3, 4], [3, 2, 1, 0], [1, 1.5, 3, 4]):
            with self.assertRaises(ValueError):
                evidence(ids, 2, 6, (8, 20))

    def test_tied_negative_at_first_and_second(self):
        lab = {"a": (1, 0), "b": (0, 1), "c": (0, 0)}
        res = paired_retrieval({"a": (4, 0), "b": (1, 2), "c": (4, 0)}, lab)
        self.assertEqual((res["both"], res["stable"], res["ties"], res["top2"]), (0, 1, 1, 1))
        fail = paired_retrieval({"a": (4, 0), "b": (4, 2), "c": (4, 0)}, lab)
        self.assertFalse(fail["top2"])

    def test_incomplete_and_nonfinite(self):
        for val in ({}, {"a": (0, float("nan"))}):
            with self.assertRaises(ValueError):
                paired_retrieval(val, {"a": (1, 0)})
        with self.assertRaises(ValueError):
            paired_retrieval({"a": (1, 0)}, {"a": (1, 1)})
        self.assertEqual(paired_retrieval({"a": (1, 0)}, {"a": (1, 0)})["possible"], 0)

    def test_switch_does_not_guarantee_success(self):
        r = paired_retrieval({"a": (1, 2), "b": (2, 1)}, {"a": (1, 0), "b": (0, 1)})
        self.assertEqual((r["changed"], r["wrong_change"], r["both"]), (1, 1, 0))
        self.assertEqual(phase_counts([r, r])["wrong_change"], 2)

    def test_pairs_and_rotations(self):
        left = {"t1": {"both": 1}, "t2": {"both": 0}}
        right = {"t2": {"both": 1}, "t1": {"both": 0}}
        self.assertEqual(
            paired_delta(left, right), dict(won=["t1"], lost=["t2"], both=[], neither=[])
        )
        with self.assertRaises(ValueError):
            paired_delta(left, {})
        keys = list("abcd")
        rows = [(keys[j:] + keys[:j], [10, 0, 0, 0]) for j in range(4)]
        self.assertEqual(list(rotation_readout(rows, keys).values()), [2.5] * 4)
        with self.assertRaises(ValueError):
            rotation_readout(rows[::-1], keys)


class ObservationTests(unittest.TestCase):
    def test_query_swap_and_rotation(self):
        left, right = [prompts(q) for q in QUESTIONS]
        for (p1, q1), (p2, q2) in zip(left, right):
            self.assertEqual(p1, p2)
            self.assertEqual(q1.replace(QUESTIONS[0], ""), q2.replace(QUESTIONS[1], ""))
        for i, (_, suffix) in enumerate(prompts()):
            for j, letter in enumerate("ABC"):
                self.assertIn(letter + "=" + STATES[(i + j) % 3], suffix)
        with self.assertRaises(ValueError):
            prompts(" ")

    def test_position_bias_cancels(self):
        self.assertEqual(
            undo_positions([[15, 1, 2], [11, 2, 5], [12, 5, 1]]), (25 / 3, 13 / 3, 16 / 3)
        )
        self.assertEqual(undo_positions([[8, 1], [4, 5]]), (6.5, 2.5))
        with self.assertRaises(ValueError):
            undo_positions([[1, 2, 3], [3, 1, 2]])

    def test_unknown_and_missing(self):
        self.assertEqual(contact_margins([2, 1, 8]), (-6, -7))
        self.assertEqual(directed_scores([(2, -2), None, (-3, 3), None]), (2, -1e6))
        self.assertEqual(transition_score([3, None, -1, 0], "ends"), (3, -1e6))
        self.assertEqual(transition_score([3, None, -1, 0], "middle"), (-1e6, -1e6))
        with self.assertRaises(ValueError):
            transition_score([1, 2, 3, float("inf")], "ends")

    def test_drop_is_not_an_absolute_classification(self):
        a = [-1, -1, -6, -6]
        self.assertEqual(transition_score(a, "middle"), (5, 1))
        self.assertEqual(transition_score(a, "contrast"), (5, 1))
        self.assertEqual(transition_score(frame_interventions(a)["reverse"], "middle"), (-5, 1))
        self.assertEqual(transition_score([3, 2, 1, 0], "contrast")[0], 0)
        self.assertEqual(transition_score(frame_interventions(a)["still"], "ends")[0], 0)

    def test_fixed_views_and_interventions(self):
        item = toy()
        for method in ("middle", "contrast", "ball"):
            r = replay(item, method, strict=True, common_follow=True)
            self.assertEqual((r["pick0"], r["pick1"], r["both"]), ("a", "c", 1))
        for order in ("still", "reverse"):
            self.assertEqual(replay(item, order=order, strict=True)["both"], 0)
        with self.assertRaises(ValueError):
            candidate_scores([], "middle")

    def test_calibrated_camera_direction(self):
        self.assertEqual(ball_low([2, 3], [3, 1]), 3)
        for second in (None, [3, 5], [2, 2], [1, 0]):
            self.assertIsNone(ball_low([2, 3], second))
        item = toy()
        item["centers"] = {k: None for k in item["centers"]}
        r = replay(item, "ball", common_follow=True)
        self.assertIsNone(r["pick0"])
        self.assertEqual((r["release"], r["top2"]), (0, 0))
        with self.assertRaises(ValueError):
            replay(item, "ball")

    def test_selection_and_fallback(self):
        self.assertEqual(select_pair([2, 4, 0, 3]), ((1, 2), True))
        self.assertEqual(select_pair([1, 1, 1, 1]), ((0, 3), True))
        self.assertEqual(select_pair([None, None, 1, 2]), ((0, 3), False))
        self.assertEqual(two_scores([(5, -5), (3, -3), (-2, 2), (-1, 1)], (1, 2)), (2, -3))
        with self.assertRaises(ValueError):
            two_scores([(0, 1)] * 4, (0, 1))

    def test_past_observations(self):
        ts = [i * 40000 for i in range(20)]
        r = {"history": list(range(16)), "delta": 160000}
        self.assertTrue(verify_past(r, 19, ts))
        for i in (15, 16, 20):
            with self.assertRaises(ValueError):
                verify_past(r, i, ts)
        r["history"][4] = 3
        with self.assertRaises(ValueError):
            verify_past(r, 19, ts)
