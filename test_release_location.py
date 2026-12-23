import unittest
from release_location import locate


class LocationTests(unittest.TestCase):
    def test_all_positions(self):
        a, b = (9, 1, 0), (1, 9, 0)
        for j in range(5):
            vals = [a] * (j + 1) + [b] * (5 - j)
            frames = [i * 3 + 7 for i in range(6)]
            answer = locate(frames, vals)
            self.assertEqual(answer["gap"], j)
            self.assertEqual(answer["pair"], frames[j : j + 2])
            self.assertEqual(answer["score"], 16)
            self.assertEqual(answer["midpoint"], 8.5 + 3 * j)
            self.assertEqual(locate(frames, vals[::-1])["score"], -16)

    def test_no_evidence_is_not_a_positive_score(self):
        q = locate(list(range(6)), [(0, 0, 9)] * 6)
        self.assertEqual(q["gap"], 2)
        self.assertEqual(q["score"], 0)
        self.assertEqual(q["change"], 0)
        with self.assertRaises(ValueError):
            locate([1] * 6, [(1, 0, 0)] * 6)
        with self.assertRaises(ValueError):
            locate(list(range(6)), [(1, 0, 0)] * 5)
