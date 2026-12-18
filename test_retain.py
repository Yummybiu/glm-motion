"""Dependency-light regression checks for causal caching and pin exclusion."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from retain_forecast import (DECISIONS, forecasts, history, measure, pick,
                             proximity, risk)
from retain_roles import TIPS, affinity, load_hands
from retain_score import class_counts, paired, stats, timing_class
from retain_report import failure_groups
from retain_switch import active_strategies, assign, rank, summary
from retain_tracks import prefixes


class CausalInputs(unittest.TestCase):
    def test_suffix_not_seen(self):
        hands = np.zeros((30, 2, 26, 2))
        hands[:, :, 1] = np.arange(30)[:, None, None]
        h = history(hands, 14)
        hands[15:] = 999
        np.testing.assert_equal(h, history(hands, 14))
        self.assertEqual((h[0, 0, 0], h[-1, 0, 0]), (3, 14))
        with self.assertRaises(ValueError):
            history(hands, 10)

    def test_zero_offscreen_and_sequence(self):
        with TemporaryDirectory() as p:
            file = Path(p)/"hands.csv"
            row = ",".join(["0", "0", "-6", "8"]+["0"]*100)
            file.write_text("000000.jpg,"+row)
            hands = load_hands(file)
            self.assertTrue(np.isnan(hands[0, 1]).all())
            np.testing.assert_allclose(hands[0, 0, 1], [-2.1, 2.8])
            file.write_text("000001.jpg,"+row)
            with self.assertRaises(ValueError):
                load_hands(file)

    def test_prefix_tracker(self):
        seen = []

        def tracker(frames, pts):
            seen.append((len(frames), frames[-1]))
            xy = np.repeat(pts[None], len(frames), axis=0)
            xy[-1, 0, 0] += frames[-1]
            return xy, np.zeros(xy.shape[:2], bool)

        from unittest.mock import patch
        with patch("retain_tracks.transport", side_effect=lambda xy, _: xy[:, 0]):
            out = prefixes(tracker, list(range(25)), [50., 50.])
        self.assertEqual(seen, [(d+1, d) for d in DECISIONS[1:]])
        self.assertEqual([out[str(d)][0] for d in DECISIONS], [50+d for d in DECISIONS])

    def test_hold_and_shift(self):
        history_ = np.full((12, 2, 2), np.nan)
        history_[-1, 0] = [7, 8]
        model = np.repeat(np.array([0., 1., 2., 4.])[:, None, None], 4, axis=1).reshape(4, 2, 2)+100
        out = forecasts(history_, model)
        self.assertEqual(out["velocity"], out["hold"])
        self.assertEqual(out["anchored"][0][-1], [11., 12.])
        self.assertIsNone(out["original"][1])
        history_[-2, 0] = [6, 10]
        self.assertEqual(forecasts(history_, None)["velocity"][0][-1], [11., 0.])
        with self.assertRaises(ValueError):
            forecasts(history_, model+np.nan)

    def test_fingertip_translation(self):
        hand = np.full((2, 26, 2), np.nan)
        hand[0, 1] = [40., 10.]
        hand[0, TIPS[0]] = [20., 30.]
        self.assertEqual(proximity(hand, [0, 30]), [20., None])
        self.assertEqual(proximity(hand, [0, 30], [[[20., 10.]]*3, None]), [0., None])
        self.assertEqual(risk([None, None]), 0)
        self.assertEqual(risk([None, 0]), 1)

    def test_pinch_rewards_two_fingers(self):
        p = np.zeros((1, 26, 2))
        high = affinity([0, 0], p, TIPS[:3])
        p[0, list(TIPS[1:])] = 100
        self.assertGreater(high, affinity([0, 0], p, TIPS[:3]))

    def test_no_wrist_is_quality_only(self):
        hand = np.full((2, 26, 2), np.nan)
        pred = forecasts(np.full((12, 2, 2), np.nan), np.zeros((4, 2, 2)))
        v = measure(np.zeros((30, 30, 3), np.uint8), [10., 10.], hand, pred)
        self.assertEqual(set(v["risks"].values()), {0.})
        decision = pick({str(d): v for d in DECISIONS})
        self.assertEqual(decision["quality"], 16)
        self.assertEqual({decision[n] for n in pred}, {16})

    def test_one_slot(self):
        views = {str(d): dict(quality=float(d == 0)*.4, risks={"hold": float(d == 12)})
                 for d in DECISIONS}
        picked = pick(views)
        self.assertEqual((picked["hold"], picked["quality"], picked["fixed8"]), (12, 0, 8))
        with self.assertRaises(ValueError):
            pick({**views, "20": views["0"]})


class PartAssignment(unittest.TestCase):
    def test_timing_headroom(self):
        ends = {str(d): [12., 0.] for d in DECISIONS}
        self.assertEqual(timing_class(ends, [0, 0]), "always")
        self.assertEqual(timing_class(ends, [80, 0]), "never")
        ends["4"] = [40., 0.]
        self.assertEqual(timing_class(ends, [0, 0]), "depends")
        with self.assertRaises(ValueError):
            timing_class({"0": [0, 0]}, [0, 0])

    def test_optional_external_model(self):
        names = ["quality", "fixed8", "hold", "velocity"]
        self.assertEqual(active_strategies(names), names)
        with self.assertRaises(ValueError):
            active_strategies(names+["anchored"])

    def test_counterfactual_partition(self):
        start = {k: dict(test=err) for k, err in enumerate([0, 90, 50, 10, 30])}
        end = {k: dict(test=err, oracle=best)
               for k, (err, best) in enumerate([(4, 1), (99, 1), (23, 21), (32, 22), (52, 51)])}
        source = {k: dict(coverage=v) for k, v in enumerate([0, 2, 30, 1, 2])}
        groups = failure_groups(start, end, source, "test")
        self.assertEqual(sorted(groups.values()), [1]*5)

    def test_exclude_and_fallback(self):
        choices = [dict(xy=[0, 0], joint=.5, fingers=1), dict(xy=[35, 0], joint=.5, fingers=0)]
        order = rank(choices, "joint")
        p = assign(choices, order, [12, 0])
        self.assertEqual((p["old"], p["new"], p["changed"]), (0, 1, True))
        p = assign(choices[:1], [0], [2, 2])
        self.assertTrue(p["fallback"])
        self.assertEqual(p["new"], 0)
        self.assertFalse(assign(choices, order, [16, 0])["matched"])

    def test_paired_by_person(self):
        rows = {"u_1": dict(a=2, b=45), "u_2": dict(a=22, b=12), "v_1": dict(a=0, b=99)}
        self.assertEqual(paired(rows, "a", "b"), dict(win=2, loss=1, people_up=1,
                                                     people_tied=1, people_down=0))
        self.assertEqual(stats(rows, "a")["methods"]["b"]["p12"], 1)
        self.assertEqual(stats({}, "a"), {"n": 0})

    def test_both_assignments_and_alerts(self):
        rows = {"u_1": dict(top=dict(new=1, old=20, wrong=60)),
                "v_1": dict(top=dict(new=1, old=2, wrong=60))}
        c = summary(rows)["methods"]["top"]
        self.assertEqual((c["both"], c["p12"]), (1, 2))
        c = class_counts([(True, {"test": risk([24])}), (False, {"test": risk([25])})])
        self.assertEqual((c["alerts"]["test"]["tp"], c["alerts"]["test"]["fp"]), (1, 0))
