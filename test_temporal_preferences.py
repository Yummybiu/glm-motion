import unittest
from temporal_preferences import Choice, preferences, audit_choices


class PairTests(unittest.TestCase):
    def test_reject_ties_and_disagreement(self):
        rows = preferences("a", "q", (1, 2, 3, 4), [[1, 2], [1, -1], [1, 0], [-1, -2]])
        self.assertEqual(rows, (Choice("a", "q", 1, 4, True),))
        self.assertEqual(audit_choices(rows), ({"a": (1, 0)}, {}))

    def test_hold_evidence_fixed(self):
        rows = (Choice("a", "q", 2, 6, True), Choice("a", "r", 3, 6, False),
                Choice("b", "r", 2, 6, False))
        self.assertFalse(audit_choices(rows)[1])
        counts, flips = audit_choices((*rows, Choice("a", "r", 2, 6, False)))
        self.assertEqual(counts, {"a": (1, 2), "b": (0, 1)})
        self.assertEqual(flips, {("a", 2, 6): {"q": True, "r": False}})

    def test_bad_inputs(self):
        for ts in ([1, 1], [4, 3], [0, 1, 2]):
            with self.assertRaises(ValueError):
                preferences("a", "q", ts, [[1, 2], [-1, -2]])
        for m in ([[0], [-1]], [[1, 2], [-1, float("nan")]]):
            with self.assertRaises(ValueError):
                preferences("a", "q", [1, 2], m)
        row = Choice("a", "q", 1, 2, True)
        with self.assertRaises(ValueError):
            audit_choices([row, row])


if __name__ == "__main__":
    unittest.main()
