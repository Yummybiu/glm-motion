"""No videos, model weights, network or optional packages needed."""

import unittest
from transfer_replay import (
    expand,
    best_gap,
    contact_drop,
    evidence,
    ceiling,
    combine,
    paired,
    ranks,
    hand_rule,
    gap_scores,
    select,
)
from secondlook import fpn_frame, fpn_scores, split_choice
from release_checks import (
    ordered_change,
    replay,
    event_readout,
    source_changes,
    triad,
    retrieve_once,
)
from relations import undo_positions
from transfer_prompts import state, pick, event, body_control


class TestExtraViews(unittest.TestCase):
    def setUp(self):
        self.base = [0, 9, 18, 27]
        self.more = [[3, 6], [12, 15], [21, 24]]

    def test_interior_and_no_double_dipping(self):
        seen = []

        def fetch(i):
            self.assertNotIn(i, seen)
            seen.append(i)
            return (int(i <= 12), int(i > 12), 0)

        r = replay(self.base, self.more, fetch)
        self.assertEqual(seen, [0, 9, 18, 27, 12, 15])
        self.assertEqual(r["pair"], [12, 15])
        self.assertEqual(r["ordered"], 2)

    def test_selector_cannot_read_future(self):
        seen = []

        def fetch(t):
            seen.append(t)
            return (1, -1, 0)

        def choose(x, y):
            self.assertEqual(len(x), len(y))
            self.assertEqual(list(x), seen)
            return 0

        r = replay(self.base, self.more, fetch, choose)
        self.assertEqual(r["frames"], [0, 3, 6, 9, 18, 27])

    def test_full_index_caches_all_windows(self):
        seen = []

        def score(i):
            self.assertNotIn(i, seen)
            seen.append(i)
            return (3 if i <= 44 else -3, 0, 7)

        hit = retrieve_once(123, score)
        self.assertEqual(hit["proposals"], 8)
        self.assertEqual(hit["unique"], len(range(0, 123, 9)) + 2)
        self.assertEqual(hit["pair"], [42, 45])
        self.assertEqual(seen[:14], list(range(0, 123, 9)))
        self.assertGreater(len(hit["tied_starts"]), 1)
        self.assertTrue(hit["window"][0] <= 44 < hit["window"][1])

    def test_short_clip_and_shift(self):
        for size, offset in [(54, 0), (57, 3), (99, 1)]:
            with self.assertRaises(ValueError):
                retrieve_once(size, lambda i: (1, 1, 1), offset=offset)
        hit = retrieve_once(61, lambda i: (1, 1, 1), lambda x, y: -1, offset=6)
        self.assertEqual(hit["unique"], 7)
        self.assertEqual(hit["window"], (6, 60))

    def test_zero_extra_budget(self):
        r = replay(self.base, self.more, lambda i: (0, 0, 0), lambda x, y: -1)
        self.assertEqual(r["frames"], self.base)

    def test_invalid_plans(self):
        for j in [True, 3, -2, 0.1]:
            with self.assertRaises(ValueError):
                expand(self.base, self.more, j)
        for m in [[], [[3, 6], [13, 11], [21, 24]], [[3, 6], [12, 15], [21, 27]]]:
            with self.assertRaises(ValueError):
                expand(self.base, m, 0)

    def test_option_templates(self):
        self.assertEqual(len(pick("bowling", 7)), 6)
        self.assertIn("F=第6张到第7张。", pick("bowling", 7)[0][1])
        self.assertIn("A=第2张到第3张。", pick("object", 4)[1][1])
        for d in ("object", "bowling"):
            self.assertEqual(len(event(d)), 3)
            self.assertEqual(len(state(d)), 3)
        self.assertNotEqual(body_control(), state("bowling"))
        with self.assertRaises(ValueError):
            pick("object", 7)

    def test_order_and_noise(self):
        obs = [(4.0, 1.0, -2.0), (2.0, 1.0, -2.0), (3.0, 1.0, -2.0), (1.0, 4.0, -2.0)]
        self.assertEqual(contact_drop(obs), [2, -1, 5])
        self.assertEqual(ordered_change(obs), 6)
        self.assertEqual(ordered_change(obs[::-1]), 1)
        self.assertEqual(ordered_change([(1, 0, 0), (3, 0, 0)]), -2)

    def test_invalid_states(self):
        for obs in [[], [(0, 1, 0)], [(0, 1, 0), (0, float("nan"), 0)]]:
            with self.assertRaises(ValueError):
                contact_drop(obs)

    def test_logit_rotation_and_ties(self):
        self.assertEqual(undo_positions([[6, 4, 3], [4, 3, 6], [3, 6, 4]]), (6, 4, 3))
        self.assertEqual(event_readout([2, 2, 0]), 2)
        self.assertEqual(event_readout([1, 0, 3]), 2)
        self.assertEqual(triad(3, 1, 3), 0)

    def test_missing_detector(self):
        self.assertIsNone(best_gap([None] * 6, False))
        self.assertEqual(best_gap([None] * 6), 2)
        self.assertEqual(best_gap([0, 1, 1, 0]), 1)
        self.assertEqual(ranks([None, 1, None]), [0] * 3)
        self.assertEqual(combine([4, 2], [None, None]), [0.5, -0.5])

    def test_bracket_is_not_midpoint(self):
        self.assertEqual(evidence((0, 18), (8, 9)), dict(hit=True, bracket=False, error=0.5))
        self.assertTrue(evidence((6, 12), (8, 9))["bracket"])
        self.assertFalse(evidence(None, (8, 9))["hit"])
        self.assertTrue(evidence((6, 9), (11, 12))["hit"])
        with self.assertRaises(ValueError):
            evidence((6, 6), (8, 9))

    def test_constant_inputs(self):
        item = dict(skin=0.05, present=1, grip=1.0, state=[4.0, 3.0, 1.0], clip=0.0)
        pair = dict(gray=0, flow=0, match=1.0, change=0)
        scores = gap_scores([item] * 4, [pair] * 3, "s")
        sel = select(scores, [4.0, 2.0, 0.0])
        self.assertEqual(sel["cv"], 1)
        self.assertEqual(sel["relation"], 1)
        self.assertEqual(sel["direct"], 0)
        self.assertLess(hand_rule([item] * 4, [pair] * 3, pair)["heuristic"], 0)

    def test_geometric_observations(self):
        item = dict(
            state=[4.0, 2.0, 1.0],
            clip=0.2,
            detector=None,
            lane=None,
            baseline=None,
            dist=None,
            wrist=[None, 0.2],
        )
        pair = dict(gray=0, flow=0, match=1.0, change=0)
        s = gap_scores([item, dict(item, wrist=[-0.3, -0.1])], [pair], "u")
        self.assertEqual(s["gap"], [None])
        self.assertEqual(s["detector"], [None])
        self.assertAlmostEqual(s["pose"][0], 0.38)

    def test_radius_and_missing_joint(self):
        points = [[10.0, 10.0, 0.1] for _ in range(17)]
        points[10][2] = 0.9
        a = fpn_frame([([0, 0, 50, 100], points)], [[6, 6, 14, 14, 0.8]])
        self.assertAlmostEqual(a[3], -0.04)
        self.assertIsNone(fpn_frame([], []))
        b = fpn_frame([], [[5, 2, 11, 8, 0.5]])
        self.assertIsNone(b[3])
        f = fpn_scores([a, b, None])
        self.assertEqual(f["fpn_low"], [10.0, None])
        self.assertEqual(f["fpn_gap"], [None, None])

    def test_refinement_indices(self):
        s = [3, 7, 2]
        a = [3, 1, 2, 4, 8]
        self.assertEqual(split_choice(s, 1, a, "local"), 3)
        self.assertEqual(split_choice(s, 1, a, "global"), 4)
        self.assertEqual(split_choice(s, 0, a, "parent"), 3)

    def test_matched_sources(self):
        result = source_changes({"a": [1, 1], "b": [0]}, {"a": [1, 0], "b": [1]})
        self.assertEqual(result["delta"], -0.25)
        self.assertEqual(result["lost"], 1)
        with self.assertRaises(ValueError):
            source_changes({"a": [1]}, {"b": [1]})

    def test_oracle(self):
        c = ceiling([[1, 0], [1, 1], [0, 0]])
        self.assertEqual(c, dict(any=2, always=1, never=1, uniform=0.5))
        result = paired([1, 1, 0], [1, 0, 1])
        self.assertEqual((result["won"], result["lost"]), (1, 1))
        with self.assertRaises(ValueError):
            paired([1], [1, 0])
        with self.assertRaises(ValueError):
            ceiling([[1], [0, 1]])


if __name__ == "__main__":
    unittest.main()
