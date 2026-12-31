import unittest
from itertools import product

from revisit_score import Margins, Observation, changes, score, select


class RevisitTest(unittest.TestCase):
    def test_bias_and_tie(self):
        self.assertEqual(select(Margins(13, 9), 6, 9), 6)
        self.assertEqual(select(Margins(-3, -3), 6, 9), 9)

    def test_complete_table(self):
        for a, b, q, side, read in product((False, True), repeat=5):
            ref = (Observation(0, a), Observation(9, b))
            result = score(ref, q, 9 if side else 0, Margins(int(read), int(not read)))
            hits = [r.frame for r in ref if r.holds == q]
            self.assertEqual(result.possible, bool(hits))
            self.assertEqual(result.reached, (9 if side else 0) in hits)
            self.assertEqual(result.joint, result.recommended in hits if hits
                             else result.recommended is None)

    def test_wrong_location_fails_even_for_correct_yes(self):
        ref = (Observation(0, True), Observation(2, False))
        self.assertFalse(score(ref, True, 2, Margins(3, -2)).joint)

    def test_unknown_illegal_and_invalid(self):
        with self.assertRaises(ValueError):
            Observation(0, None)
        with self.assertRaises(ValueError):
            select(Margins(0, 0), 5, 5)
        with self.assertRaises(ValueError):
            Margins(float("nan"), 0)
        with self.assertRaises(ValueError):
            score((Observation(1, True), Observation(5, True)), True, 3, Margins(1, 2))

    def test_rejects_misalignment(self):
        with self.assertRaises(ValueError):
            changes({"first": None}, {"second": None})

    def test_damage_is_not_cancelled(self):
        ref = (Observation(10, True), Observation(40, False))
        ok = score(ref, True, 10, Margins(1, 0))
        miss = score(ref, True, 40, Margins(0, 1))
        empty = (ref[1], Observation(42, False))
        reject = score(empty, True, 42, Margins(0, 1))
        fp = score(empty, True, 42, Margins(1, 0))
        d = changes({0: ok, 1: miss, 2: reject}, {0: miss, 1: ok, 2: fp})
        self.assertEqual(d, dict(positive=2, negative=1, gained=1, lost=1,
                                 added_fp=1, removed_fp=0))
        with self.assertRaises(ValueError):
            changes({0: ok}, {0: fp})
