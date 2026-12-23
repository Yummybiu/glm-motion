import unittest

from pair_order import inputs, question, scan, compare, independent


def raw(value):
    return [[value, 0.0, -1.0], [0.0, -1.0, value], [-1.0, value, 0.0]]


class PairOrderTests(unittest.TestCase):
    def test_indices_and_roles(self):
        self.assertEqual(inputs(5), [(0, 3), (1, 4)])
        self.assertEqual(inputs(5, True), [(3, 0), (4, 1)])
        self.assertEqual(len(question()), 3)
        self.assertTrue(all("同一物体" in suffix for _, suffix in question()))

    def test_reversal_common_timeline(self):
        f = scan(12, [raw(5) if i == 3 else raw(-1) for i in range(9)])
        b = scan(12, [raw(6) if i == 6 else raw(-2) for i in range(9)])
        result = compare(f, b, (4, 6))
        self.assertEqual(f["pair"], [3, 6])
        self.assertEqual(b["pair"], [6, 9])
        self.assertTrue(result["forward"]["bracket"])
        self.assertFalse(result["reverse"]["bracket"])
        self.assertTrue(result["reverse"]["hit"])
        self.assertEqual(result["same_last"], -1)
        self.assertEqual(result["same_first"], 1)

    def test_ties_and_missing_neighbours(self):
        a = scan(5, [raw(0), raw(0)])
        self.assertEqual((a["ties"], a["pair"]), (2, [0, 3]))
        r = compare(a, a, (1, 3))
        self.assertIsNone(r["same_first"])
        self.assertIsNone(r["same_last"])

    def test_independent_readers_use_identical_candidates(self):
        states = [(1, 0, 0), (3, 0, 0), (0, 0, 0), (0, 3, 0), (0, 2, 0)]
        out = independent(states)
        backward = independent(states, reverse=True)
        self.assertEqual(backward['drop']['scores'], [-x for x in out['drop']['scores']])
        self.assertEqual(out["first"]["pair"], [1, 4])
        self.assertEqual(out["last"]["pair"], [0, 3])
        self.assertEqual(out["drop"]["pair"], [1, 4])
        with self.assertRaises(ValueError):
            independent([(0, 1)] * 5)

    def test_bad_data(self):
        for n, rows in [(3, []), (5, [raw(2)]), (4, [raw(1)[:2]]), (4, [raw(float("inf"))])]:
            with self.assertRaises(ValueError):
                scan(n, rows)
        a = scan(6, [raw(1)] * 3)
        for ref in [(-1, 1), (0, 4), (4, 6), (4, 4)]:
            with self.assertRaises(ValueError):
                compare(a, a, ref)
        with self.assertRaises(ValueError):
            compare(a, scan(4, [raw(0)]), (0, 2))
