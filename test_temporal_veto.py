import unittest
from itertools import product
from math import inf
from random import Random
from relations import undo_positions
from temporal_veto import evidence, margin, strict_question, strongest, threshold
from veto_eval import aligned_windows, at_recall, compare, equal_grid, paired, rank_auc
from release_gate import gate_scores, tail_value
from rescue_readout import rescue_scores
from release_window import read_window, summarize
from unittest.mock import patch
from directional_readout import (
    middle_reversed,
    compare_directions,
    state_contrast,
    leave_group_threshold,
    phased_windows,
    shared_tail_pairs,
)

H = (9, 2, 1)
F = (2, 9, 1)
U = (1, 2, 9)


class TemporalVetoTests(unittest.TestCase):
    def test_return_candidate_pair(self):
        s = summarize([H, H, F, H, H, H])
        self.assertEqual(s["ordered_pair"], (0, 2))
        self.assertTrue(s["recommend"]["rescue"])
        self.assertFalse(s["recommend"]["last_two"])
        self.assertNotIn("checked", s["recommend"])
        self.assertLess(s["contact"][2], 0)

    @patch("release_window.read_rotations", return_value=H)
    @patch("release_window.read_states", side_effect=lambda a, b, frames, domain: list(frames))
    def test_no_implicit_extra_calls(self, states, rotations):
        x = [H, H, F, H, H, H]
        a = read_window(None, None, x)
        self.assertEqual(a["visual_tokens"], 1080)
        rotations.assert_not_called()
        self.assertEqual([len(c.args[2]) for c in states.call_args_list], [4, 2])
        b = read_window(None, None, x, double_read=True)
        self.assertEqual(b["visual_tokens"], 2160)
        self.assertEqual(b["states"], x)
        self.assertTrue(b["recommend"]["checked"])
        self.assertEqual(rotations.call_count, 1)
        self.assertEqual(rotations.call_args.args[2], x)
        with self.assertRaises(ValueError):
            read_window(None, None, x[:-1])

    def test_order_intervention(self):
        orig = list(range(6))
        self.assertEqual(middle_reversed(orig), [0, 4, 3, 2, 1, 5])
        self.assertEqual(middle_reversed(middle_reversed(orig)), orig)
        self.assertEqual(compare_directions(U, H, F), dict(strict=7, contrast=14, average=-0.5))
        a = [H, H, H, F, F, F]
        self.assertEqual(state_contrast(a)["contrast_drop"], 14)
        self.assertEqual(state_contrast(a[::-1])["endpoint_drop"], -14)
        self.assertEqual(state_contrast([H, H, F, H, H, H])["endpoint_drop"], 0)

    def test_ignore_self(self):
        old = {"a": -9, "b": 2, "c": 3, "d": 4}
        self.assertEqual(leave_group_threshold(old, "a"), 3)
        self.assertEqual(leave_group_threshold(old, "z"), 2)
        self.assertEqual(leave_group_threshold(dict(old, a=100), "a"), 3)
        with self.assertRaises(ValueError):
            leave_group_threshold({"a": 2, "b": 3}, "a")

    def test_fixed_stride(self):
        pre, shifts, post = phased_windows(70, 71, 138)
        self.assertEqual(len(shifts), 5)
        for j, row in enumerate(shifts):
            self.assertLessEqual(row[j], 70)
            self.assertGreaterEqual(row[j + 1], 71)
        for x in [pre, *shifts, post]:
            self.assertEqual([b - a for a, b in zip(x, x[1:])], [3] * 5)
        with self.assertRaises(ValueError):
            phased_windows(7, 9, 100)

    def test_matched_jump(self):
        pairs = shared_tail_pairs(40, 100)
        for i, (r, j) in enumerate(pairs):
            self.assertEqual(r[3:], j[3:])
            self.assertEqual([y - x for x, y in zip(j, r)], [9, 9, 9, 0, 0, 0])
            self.assertEqual(j[0] < 40, i == 0)
            self.assertGreaterEqual(r[0], 40)
        for a in [(40, 73), (8, 100), (40, 100, 0)]:
            with self.assertRaises(ValueError):
                shared_tail_pairs(*a)

    def test_rescue_and_remove_order(self):
        x = [H, H, F, H, H, H]
        q = rescue_scores(x, 0, 0, 0)
        self.assertGreater(q["rescue"], 0)
        self.assertLess(q["last_two"], 0)
        self.assertNotIn("checked", q)
        self.assertLess(rescue_scores(x, 0, 0, 0, U)["checked"], 0)
        self.assertGreater(rescue_scores(x, 0, 0, 0, H)["checked"], 0)
        wrong = rescue_scores([F, H, H, H, H, H], 0, 0, 0)
        self.assertLess(wrong["rescue"], 0)
        self.assertGreater(wrong["any_order"], 0)
        self.assertGreater(wrong["opposite"], 0)
        with self.assertRaises(ValueError):
            rescue_scores(x, 0, inf, 0)

    def test_alignment(self):
        pre, p, post = aligned_windows(70, 71, 130)
        self.assertEqual(pre[:3], p[:3])
        self.assertEqual(p[3:], post[3:])
        self.assertGreater(p[3] - p[2], pre[1] - pre[0])
        self.assertEqual(pre[-1], 70)
        self.assertEqual(post[0], 71)

    def test_uniform(self):
        self.assertEqual(equal_grid(37), [0, 7, 14, 22, 29, 36])
        for n in range(6, 101):
            g = equal_grid(n)
            self.assertEqual([g[0], g[-1]], [0, n - 1])
            self.assertEqual(sorted(set(g)), g)

    def test_reject_short(self):
        for n in [False, 5, 4.1]:
            with self.assertRaises(ValueError):
                equal_grid(n)
        for args in [(3, 4, 8), (8, 7, 12), (9, 11, 12)]:
            with self.assertRaises(ValueError):
                aligned_windows(*args)

    def test_order(self):
        x = [H, H, H, F, F, F]
        self.assertEqual(evidence(x)["ordered"], 7)
        self.assertLess(evidence(x[::-1])["ordered"], 0)
        self.assertEqual(evidence(x)["unordered"], evidence(x[::-1])["unordered"])
        self.assertEqual(evidence(x)["drop"], 14)
        self.assertEqual(evidence(x[::-1])["drop"], 0)

    def test_linear_pair(self):
        r = Random(350)
        for n in range(2, 13):
            for _ in range(100):
                a, b = [[r.randrange(-4, 5) for _ in range(n)] for _ in range(2)]
                s, i, j = strongest(a, b)
                self.assertLess(i, j)
                self.assertEqual(s, min(a[i], b[j]))
                self.assertEqual(
                    s, max(min(a[i], b[j]) for i, j in product(range(n), repeat=2) if i < j)
                )

    def test_same_endpoints(self):
        a = [H, H, F, H, H, H]
        b = [H] * 6
        for k in ("last", "ends"):
            self.assertEqual(evidence(a)[k], evidence(b)[k])
        self.assertGreater(evidence(a)["ordered"], evidence(b)["ordered"])
        self.assertEqual(tail_value(a), tail_value(b))
        x = gate_scores(a, 0)
        self.assertEqual(x["pair"], (0, 2))
        self.assertGreater(x["gate"], 0)
        self.assertLess(gate_scores(b, 0)["gate"], 0)

    def test_unknown_and_false_transition(self):
        a = [H, H, U, H, H, H]
        self.assertLess(evidence(a)["ordered"], 0)
        self.assertGreater(gate_scores(a, 0)["gate"], 0)
        self.assertLess(margin(U), 0)
        self.assertEqual(margin((3, 2, 3)), 0)

    def test_gate_order_control(self):
        a = [F, F, F, H, H, H]
        x = gate_scores(a, 0)
        self.assertGreater(x["bag_gate"], 0)
        self.assertLess(x["gate"], 0)
        self.assertGreater(x["reverse_gate"], 0)
        self.assertLess(x["tail"], 0)

    def test_calibration_and_ties(self):
        self.assertEqual(threshold(list(range(46)), 43 / 46), 3)
        self.assertEqual(
            at_recall([1.0, 2.0, 2.0, 4.0], [2.0, 1.0], 0.5), dict(threshold=2.0, tp=3, fp=1)
        )
        self.assertEqual(rank_auc([0.5], [0.5]), 0.5)
        self.assertEqual(compare([2, 4, 3], [3, 2, 3]), [1, 1, 1])

    def test_missed_positives_count(self):
        v = paired(
            [True, False, True, False], [True, True, False, False], [False, False, True, False]
        )
        self.assertEqual(v["tp"], dict(n=2, baseline=1, recommended=1, added=1, removed=1))
        self.assertEqual(v["fp"]["removed"], 1)

    def test_rotations(self):
        for d in ["bowling", "object"]:
            self.assertEqual(len(strict_question(d)), 3)
        self.assertEqual(undo_positions([H, H[1:] + H[:1], H[2:] + H[:2]]), H)

    def test_validation(self):
        for fn, args in [
            (threshold, ([], 1)),
            (threshold, ([inf], 0.9)),
            (margin, ([1, 2],)),
            (evidence, ([H] * 5,)),
            (strongest, ([1], [1, 2])),
            (paired, ([True], [True], [0])),
            (gate_scores, ([H] * 6, inf)),
            (rank_auc, ([], [0.5])),
        ]:
            with self.assertRaises(ValueError):
                fn(*args)
