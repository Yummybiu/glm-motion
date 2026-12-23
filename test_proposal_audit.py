import unittest

from proposal_audit import proposals, audit, indices, rank, reread, search, assess_search
from transfer_replay import best_gap, contact_drop


class ProposalAuditTests(unittest.TestCase):
    def test_hits_and_ceiling(self):
        low = [None] * 80
        low[40], low[45], low[60], low[10] = 1.0, 0.99, 0.7, 0.5
        c = proposals(low)
        self.assertEqual(c, [40, 60, 10])
        self.assertTrue(audit(c, [37, 43])["first"])
        self.assertTrue(audit(c, [59, 61])["recoverable"])
        self.assertTrue(audit(c, [20, 21])["missed"])
        self.assertFalse(audit(c, [42, 44])["first"])

    def test_ties_and_boundaries(self):
        c = proposals([None] * 100)
        self.assertEqual(c, [49, 58, 40])
        self.assertEqual(proposals([0] * 40), [6, 15, 24])
        for bad in ([0] * 32, [0] * 41 + [float("nan")]):
            with self.assertRaises(ValueError):
                proposals(bad)
        with self.assertRaises(ValueError):
            indices([6, 7, 32])

    def test_reuse_and_direction(self):
        calls = []

        def read(i):
            calls.append(i)
            return (5, 1, 0) if i < 50 else (1, 5, 0)

        c = [20, 50, 29]
        result = rank(c, read)
        self.assertEqual(result["unique"], len(set(calls)))
        self.assertEqual(len(calls), len(set(calls)))
        self.assertLess(len(calls), 18)
        self.assertEqual(result["methods"]["direction"]["adjacent"], [49, 51])
        self.assertEqual(result["methods"]["direction"]["interval"], [47, 53])
        self.assertEqual(result["methods"]["cv"]["candidate"], 0)
        self.assertIsNone(result["methods"]["cv"]["adjacent"])

    def test_no_hidden_reads(self):
        calls = []

        def read(i):
            calls.append(i)
            return (8, 1, 0) if i <= 12 else (1, 8, 0)

        def choose(states):
            self.assertEqual(calls, [0, 9, 18, 27])
            return best_gap(contact_drop(states))

        r = reread([0, 9, 18, 27], read, choose)
        self.assertEqual(calls, [0, 9, 18, 27, 12, 15])
        self.assertEqual(r["pair"], [12, 15])
        with self.assertRaises(ValueError):
            reread([0, 9, 18, 27], read, lambda s: -1)

    def test_width_can_change_the_result(self):
        def read(i):
            return (5, 1, 0) if i < 6 else (1, 5, 0)

        fixed = search(28, read, lambda _: 1)
        dynamic = search(28, read)
        self.assertEqual(fixed["winner"]["pair"], [0, 9])
        self.assertEqual(dynamic["winner"]["pair"], [3, 6])
        self.assertTrue(dynamic["state_support"])
        old = assess_search(fixed, [5, 6])
        self.assertTrue(old["hit"] and old["bracket_at_nine"])
        self.assertFalse(old["bracket"] or old["reachable"])
        self.assertTrue(assess_search(dynamic, [5, 6])["bracket"])

    def test_boundaries_ties_and_cache(self):
        calls = []

        def read(i):
            calls.append(i)
            return (1, 4, 0)

        r = search(39, read)
        self.assertEqual([w["start"] for w in r["windows"]], [0, 9, 11])
        self.assertEqual(r["winner"]["start"], 0)
        self.assertEqual(max(calls), 38)
        self.assertEqual(r["reads"], 18)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertLess(r["unique"], r["reads"])
        self.assertFalse(r["state_support"])
        with self.assertRaises(ValueError):
            search(27, read)

    def test_location_without_state_change(self):
        r = search(28, lambda i: (2, 3 if i < 6 else 6, 0))
        self.assertTrue(assess_search(r, [5, 6])["bracket"])
        self.assertFalse(r["state_support"])
