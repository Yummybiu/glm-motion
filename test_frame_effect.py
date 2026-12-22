import unittest
import numpy as np
from frame_effect import replay, summarize


class SelectionTests(unittest.TestCase):
    def test_stability_and_flip(self):
        old = [4, 0, 1, 2, 1, 0, 0, 0, 1]
        new = [3, 1, 2, 1, 1, 0, 0, 0, 1]
        got = replay(range(9), old, new, [0, 8])
        self.assertTrue(got[0]["guaranteed"])
        self.assertFalse(got[0]["changed"])
        self.assertTrue(got[1]["changed"])
        self.assertFalse(got[1]["guaranteed"])
        self.assertEqual(got[3]["before"], 7)

    def test_empty_slots_and_labels(self):
        data = dict(times=[0, 3], baseline=[2, 1], variant=[1, 2],
                    windows=[dict(span=[0, 3], matched=True), dict(span=[0, 3])])
        grouped = summarize([data])
        self.assertEqual(grouped["matched"], grouped["unknown"])
        self.assertEqual(grouped["unknown"]["available"], 0)
        self.assertEqual(grouped["unknown"]["changed_windows"], 0)

    def test_equality_is_not_strict(self):
        slots = replay(range(9), [0, 2] * 4 + [0], [1] * 9, [0, 8])
        self.assertFalse(any(s["guaranteed"] for s in slots))

    def test_perturbation_bound(self):
        rng = np.random.default_rng(422)
        for _ in range(100):
            a = rng.normal(size=81)
            b = a + rng.normal(scale=.12, size=81)
            for s in replay(np.arange(81), a, b, [0, 80]):
                if s["guaranteed"]:
                    self.assertEqual(s["before"], s["after"])

    def test_invalid(self):
        for times in ([0, 1, 1], [0, 1, float("nan")], [3, 2, 1]):
            with self.assertRaises(ValueError):
                replay(times, [0] * 3, [1] * 3, [0, 1])


if __name__ == "__main__":
    unittest.main()
