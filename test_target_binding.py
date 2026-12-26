import unittest

import numpy as np

from target_budget import anchors, sparse, indexed, spend, shift_slots
from target_binding import joint, locate, matches, support, paired, track_rules, early_ranks
from target_binding import hand_descriptor, combine_features, first_pair, position_baselines
from target_questions import ask
from target_contest import prompt, decode, assign


def abc(a, b, c):
    return [[a, b, c], [b, c, a], [c, a, b]]


class Targets(unittest.TestCase):
    def setUp(self):
        self.ix = [0, 4, 8, 12, 16, 20]
        self.ref = [6, 8, 13, 16]
        self.c, self.f, self.u = [2, 0, 1], [0, 2, 1], [0, 1, 2]

    def test_intervals(self):
        self.assertEqual(support(self.ix, self.ref), [2, 3])
        self.assertEqual(support(self.ix, [6, 8, 13, 22]), [])
        self.assertEqual(support(self.ix, [6, 9, 11, None]), [])
        self.assertEqual(support([7, 8, 9, 12, 15, 18], self.ref), [])
        with self.assertRaises(ValueError):
            support([0, 1, 2, 3, 3, 5], self.ref)
        with self.assertRaises(ValueError):
            support(self.ix, [8, 8, 9, None])

    def test_first_visible_interval(self):
        self.assertTrue(matches(joint(abc(0, 4, 1)), self.ix, self.ref))
        self.assertFalse(matches(joint(abc(0, 1, 4)), self.ix, self.ref))
        self.assertFalse(joint(abc(1, 4, 4))["accept"])
        self.assertFalse(joint(abc(2, 2, 1))["accept"])

    def test_pair_evidence(self):
        s = [self.u, self.c, self.f, self.u, self.u, self.c]
        self.assertEqual(locate(s)["held"], 1)
        self.assertTrue(matches(locate(s), self.ix, self.ref))
        self.assertFalse(matches(locate(s), self.ix, [1, 8, 10, 12]))
        self.assertFalse(locate([self.f, self.u] + [self.c] * 4)["accept"])
        self.assertFalse(locate([self.u] * 6)["accept"])
        with self.assertRaises(ValueError):
            locate([self.f, self.c])

    def test_earliest_differs_from_strongest(self):
        seq = [[4, 0, 0], self.f, self.u, [0, 4, 0], self.c, self.c]
        self.assertEqual(locate(seq)["free"], 3)
        self.assertEqual(first_pair(seq)["free"], 1)
        self.assertIsNone(first_pair([self.u] * 6)["free"])

    def test_ranking_is_not_a_decision(self):
        a = joint(abc(0, 3, 1))
        b = joint(abc(0, 1, 2))
        c = joint(abc(4, 1, 1))
        stats = paired([(True, a, b), (True, a, c), (False, c, c), (False, c, b)])
        self.assertEqual(stats["ranks_first"], 2)
        self.assertEqual(stats["switch"], 1)
        self.assertEqual(stats["other_fp"], 2)
        self.assertEqual(stats["both"], 2)

    def test_track(self):
        im = np.zeros((6, 60, 100, 3), dtype=np.uint8)
        im[-1] += 250
        hand = np.full((1, 21, 2), 10)
        boxes = [(5, 5, 15, 15)]*5 + [(30, 30, 38, 38)]
        res = track_rules(im, boxes, [hand]*6)
        for key in ("move", "color", "relative", "hand", "missing"):
            self.assertTrue(res[key]["accept"])
        self.assertFalse(res["appear"]["accept"])
        missing = track_rules(im, boxes, [hand]*5 + [[]])
        self.assertFalse(missing["hand"]["accept"])
        self.assertTrue(missing["missing"]["accept"])
        self.assertTrue(track_rules(im, [None]+boxes[1:], [[]]*6)["appear"]["accept"])
        self.assertFalse(any(x["accept"] for x in track_rules(im, [None]*6, [hand]*6).values()))
        with self.assertRaises(ValueError):
            track_rules(im, [(1, 1, 120, 50)]*6, [hand]*6)

    def test_rotate(self):
        self.assertEqual(len(ask("joint", "cup")), 3)
        self.assertNotEqual(ask("single", "cup"), ask("single", "hat"))
        self.assertEqual(len(prompt("contest", ("book", "cup"))), 3)
        self.assertEqual(decode(abc(2, 1, 0))["choice"], 0)
        self.assertEqual(decode(abc(2, 1, 0), True)["choice"], 1)
        self.assertIsNone(decode(abc(1, 1, 0), True)["choice"])
        with self.assertRaises(ValueError):
            prompt("actor", ("cup", "cup"))

    def test_early_competition(self):
        ims = np.zeros((4, 50, 100, 3), dtype=np.uint8)
        a = [(10, 10, 20, 20), (40, 10, 50, 20), None, None]
        b = [(60, 15, 70, 25)] * 4
        z = early_ranks(ims, [a, b], [[]] * 4)
        self.assertEqual(z, dict(move=0, appear=None, color=None, nearest=None))
        self.assertEqual(early_ranks(ims, [b, a], [[]] * 4)["move"], 1)
        with self.assertRaises(ValueError):
            early_ranks(ims, [a, b], [[]] * 5)

    def test_budget_gate(self):
        a, b, c = [decode(x) for x in (abc(4, 1, 0), abc(1, 4, 0), abc(0, 0, 2))]
        self.assertEqual(assign([a, c, a, c], 0, 0), 0)
        self.assertIsNone(assign([a, b, a, c], 1, 0))
        self.assertIsNone(assign([c]*4, 1, 0))
        self.assertIsNone(assign([b]*4, -1, 0))
        with self.assertRaises(ValueError):
            assign([a]*5, 0, 0)

    def test_hand_order(self):
        p = np.zeros((21, 2))
        q = np.ones((21, 2)) * 12
        empty = hand_descriptor([], 100, 60)
        self.assertEqual(len(empty), 87)
        self.assertEqual(sum(empty), 1.)
        two = hand_descriptor([p, q], 100, 60)
        np.testing.assert_allclose(two, hand_descriptor([2*q, 2*p], 200, 120))
        self.assertAlmostEqual(np.linalg.norm(two), 1.)
        with self.assertRaises(ValueError):
            hand_descriptor([p, q, p], 100, 60)

    def test_two_views(self):
        a, b = np.ones((3, 6, 2)), np.ones((3, 6, 8))
        x = combine_features(a, b)
        self.assertEqual(x.shape, (3, 6, 10))
        np.testing.assert_allclose(np.linalg.norm(x, axis=2), 2.**.5)
        with self.assertRaises(ValueError):
            combine_features(a, b[:1])

    def test_endpoint_control(self):
        x = np.array([[1., 0.]] * 6)
        self.assertIsNone(position_baselines(x)["interior"])
        for i in range(1, 5):
            v = x.copy()
            v[i] = (0., 2.)
            self.assertEqual(position_baselines(v), dict(change=i+1, interior=i+1))
        with self.assertRaises(ValueError):
            position_baselines(np.zeros_like(x))

    def test_selection(self):
        self.assertEqual(anchors(21), [0, 5, 10, 15, 20])
        r = sparse(21, [0, 1, 10, 1])
        self.assertEqual(r["fixed"], [0, 5, 8, 10, 15, 20])
        self.assertEqual(r["diff"], [0, 5, 10, 12, 15, 20])
        with self.assertRaises(ValueError):
            spend(anchors(21), 5)
        with self.assertRaises(ValueError):
            sparse(21, [1, 2, -1, 3])
        for n in range(10, 120):
            for seq in sparse(n, [1, 2, 0, 3]).values():
                self.assertEqual(len(set(seq)), 6)
                self.assertTrue(set(anchors(n)).issubset(seq))

    def test_shared_support(self):
        a = [0]*21
        a[3] = 1
        o, n = indexed(a, [])
        self.assertEqual(n, 0)
        self.assertEqual(len(set(tuple(v) for v in o.values())), 1)
        rows = [dict(t=i, origin=i-2, linear=x, e2d=y)
                for i, x, y in [(5, 99, 99), (7, 2, 0), (9, 0, 3)]]
        o, n = indexed(a, rows)
        self.assertEqual(n, 2)
        for k, t in (("linear", 7), ("e2d", 9), ("dense", 3)):
            self.assertIn(t, o[k])
        with self.assertRaises(ValueError):
            indexed(a, rows + rows)
        with self.assertRaises(ValueError):
            indexed(a, [dict(t=8, origin=7, linear=1, e2d=2)])

    def test_shift_one_real_frame(self):
        rows = shift_slots(last=41, held=12, pivot=15, after=21)
        self.assertEqual([r.index(15) for r in rows], [1, 2, 3, 4])
        for a, b in zip(rows, rows[1:]):
            self.assertEqual(len(set(a) & set(b)), 5)
            self.assertTrue(a[0] == 0 and a[5] == 41 and len(set(a)) == 6)
        with self.assertRaises(ValueError):
            shift_slots(20, 1, 12, 17)


if __name__ == "__main__":
    unittest.main()
