from itertools import product
import unittest

from reversal_audit import audit_reversal


class ReversalAuditTest(unittest.TestCase):
    def score(self, values, picks, flip=True, **kwargs):
        return audit_reversal("ABC", values, kwargs.pop("obs", values),
                              kwargs.pop("hits", [True] * 3), kwargs.pop("direction", 1),
                              picks, flip_direction=flip, **kwargs)

    def test_same_pair_requires_switch(self):
        good = self.score([7, 87, 85], [0, 1])
        self.assertEqual((good["subset"], good["gold"], good["joint"]), ("one", (0, 1), 1))
        bad = self.score([7, 87, 85], [0, 0])
        self.assertEqual((bad["position_switched"], bad["source_switched"], bad["joint"]), (0, 1, 0))

    def test_both_edges_match(self):
        row = self.score([0, 80, 160], [0, 0])
        self.assertEqual((row["subset"], row["gold"], row["source_change"], row["joint"]),
                         ("two", (0, 0), 1, 1))

    def test_missing_evidence(self):
        r = self.score([0, 80, 80], [0, 1], obs=[0, None, 80])
        self.assertEqual((r["answer"], r["joint"]), (1, 0))
        r = self.score([0, 79, 81], [2, 2], hits=[True, False, True])
        self.assertEqual((r["subset"], r["answer"], r["support"]), ("none", 1, 0))

    def test_reverse_only(self):
        self.assertEqual(self.score([0, 80, 81], [0, 2], False)["subset"], "existence")
        r = self.score([0, 80, 0], [0, 0], False)
        self.assertEqual((r["subset"], r["source_change"], r["joint"]), ("both_positive", 1, 1))

    def test_exhaustive_position_and_identity(self):
        for states in product((-80, -1, 0, 79, 80), repeat=3):
            for s, flip in product((-1, 1), (False, True)):
                def selected(seq, direction):
                    hits = [i for i in (0, 1) if (seq[i+1] - seq[i]) * direction >= 80]
                    return min(hits, default=2)
                expected = (selected(states, s), selected(states[::-1], -s if flip else s))
                r = self.score(states, expected, flip, direction=s)
                self.assertEqual(r["gold"], expected)
                self.assertEqual(r["joint"], 1)
                self.assertEqual(r["source_change"], r["source_switched"])

    def test_reject_bad_fields(self):
        for options in (dict(flip=1), dict(hits=[True, 0, True]), dict(direction=True),
                        dict(gap=0), dict(obs=[0, 1]), dict(direction=0)):
            with self.assertRaises(ValueError):
                self.score([0, 1, 2], [2, 2], **options)
        with self.assertRaises(ValueError):
            self.score([0, 1, 2], [0, 3])
        with self.assertRaises(ValueError):
            audit_reversal("ABA", [0]*3, [0]*3, [True]*3, 1, [2, 2], flip_direction=True)
