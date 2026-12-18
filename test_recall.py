"""Deterministic tests without model weights or recordings."""
import unittest

from PIL import Image

from recall_rgb import sharpness
from recall_views import HISTORY, FIXED, choose, pose_lag, windows
from recall_score import (case_diagnostic, chosen, compare, distribution,
                          pair_diagnostics, reader_control, results, summarize, trigger)


def packet(name, x, y, action=1, clip=1):
    return dict(asset="v", candidate=name, glm=[x, y], scope=[action, action],
                clip=clip, answers=["宽", "梁"])


def sample():
    meta = {k: dict(clip="v", person="p", side=k) for k in ("front", "rear", "other")}
    rows = dict(front=packet("front", 2, 1), rear=packet("rear", -1, 2, clip=-1),
                other=packet("other", -2, -2, clip=-1))
    return meta, rows


class RecallTests(unittest.TestCase):
    def test_offline_manual_never_in_history(self):
        plans = windows(2151, True)
        self.assertEqual(plans["manual"], (2151, 2179, 2191))
        self.assertEqual(plans["original"], (2151, 2155, 2159))
        for d in HISTORY:
            self.assertEqual(plans[str(d)], (2151+d, 2151, 2159))
        self.assertNotIn("manual", windows(2151, False))
        with self.assertRaises(ValueError):
            choose({4: 1.0})

    def test_two_hands_and_translation(self):
        poses = {d: [[490, 300], [510, 300]] for d in (*HISTORY, 0, 8)}
        poses[-4] = [[400, 300], [600, 300]]
        poses[-8] = [[770, 300], [990, 300]]
        self.assertEqual(pose_lag(poses), (-4, "two"))
        poses[-4] = [None, [540, 300]]
        self.assertEqual(pose_lag(poses), (FIXED, "two"))

    def test_fallbacks_and_ties(self):
        poses = {d: [None, None] for d in (*HISTORY, 0, 8)}
        self.assertEqual(pose_lag(poses), (FIXED, "no_anchor"))
        poses[0] = [[15, 5], None]
        self.assertEqual(pose_lag(poses), (FIXED, "no_history"))
        poses[-8] = [[1, 2], None]
        poses[-16] = [[20, 50], None]
        self.assertEqual(pose_lag(poses), (-8, "one"))
        self.assertEqual(choose({-12: 2, -4: 2}), -12)

    def test_rgb_sharpness(self):
        image = Image.new("RGB", (10, 10))
        self.assertEqual(sharpness(image), 0)
        image.putpixel((2, 3), (255, 255, 255))
        self.assertGreater(sharpness(image), 0)

    def test_trigger_and_budget(self):
        stable = packet("r", -1, -2)
        self.assertFalse(trigger(stable))
        self.assertTrue(trigger(dict(stable, scope=[1, 0])))
        self.assertTrue(trigger(dict(stable, glm=[-2, 1])))
        row = {"original": stable}
        self.assertEqual(chosen(row, {"pose": -4}, "pose", True), "original")
        self.assertEqual(chosen(row, {"pose": -4}, "pose", False), "-4")
        with self.assertRaises(ValueError):
            chosen(row, {"pose": 4}, "pose", False)
        with self.assertRaises(ValueError):
            chosen(row, {}, "manual", False)

    def test_recovering_wheel_does_not_resolve_distractor(self):
        meta, rows = sample()
        first = results(meta, rows)
        self.assertTrue(first["wrong"]["rear"])
        rows["rear"] = packet("rear", -1, -2, clip=-1)
        change = results(meta, rows)
        self.assertTrue(change["single"]["rear"])
        self.assertFalse(change["accepted"]["rear"])
        self.assertTrue(change["missing"]["rear"])
        rows["other"] = packet("other", 1, -2, action=-1, clip=-1)
        self.assertTrue(results(meta, rows)["ticket"]["rear"])

    def test_timing_attribution(self):
        counts = {str(d): {"single": i} for i, d in enumerate(HISTORY)}
        self.assertEqual(distribution(counts, {-24: 1, -4: 3}, 4), 3.75)
        self.assertEqual(distribution({"original": {"single": 7}}, {}, 0), 7)

    def test_same_gate_for_every_policy(self):
        meta, rows = sample()
        scores = {t: {"full": {**{str(d): r for d in HISTORY}, "original": r}} for t, r in rows.items()}
        scores["rear"]["full"]["-4"] = packet("rear", -1, -1, clip=-1)
        scores["rear"]["full"]["manual"] = packet("rear", -1, -1, clip=-1)
        picks = {t: dict(pose=-4, status="two", semantic=-8, sharp=-12, novelty=-16) for t in meta}
        out = summarize(meta, scores, picks, "full", True)
        self.assertTrue(all(v["uses"] == (k != "original") for k, v in out["counts"].items()))
        self.assertEqual(out["counts"]["pose"]["single"], 2)
        self.assertEqual(out["counts"]["-12"]["single"], 1)
        self.assertEqual(out["counts"]["pose"]["wrong"], 0)
        self.assertEqual(out["counts"]["pose"]["ticket"], 1)
        self.assertNotIn("manual", out["counts"])
        self.assertEqual(out["upper_bound"]["single"]["originally_wrong_recoverable"], 1)
        with self.assertRaises(ValueError):
            case_diagnostic(meta, scores, picks)

    def test_lag_swap_keeps_pixels_on_their_own_vehicle_segment(self):
        meta, rows = sample()
        scores = {t: {"hand": {**{str(d): r for d in HISTORY}, "original": r}} for t, r in rows.items()}
        scores["front"]["hand"]["-24"] = packet("front", -4, -3)
        scores["rear"]["hand"]["-24"] = packet("rear", -1, -2)
        picks = {t: dict(pose=-24 if t == "rear" else -4, sharp=-4, semantic=-8, novelty=-16)
                 for t in meta}
        out = pair_diagnostics(meta, scores, picks, "hand", False)
        self.assertEqual((out["pair"], out["exchanged"]), (1, 0))
        self.assertEqual(out["shift_one_interval"], dict(earlier=1, later=1))
        raw = {t: {k: 1. for k in group["hand"]} for t, group in scores.items()}
        clip = reader_control(meta, scores, picks, raw, "hand", False)["pose"]
        self.assertEqual((clip["single"], clip["pair"]), (1, 0))
        self.assertEqual(clip["glm_vs_clip_pair"]["gained"], 1)

    def test_paired_cancellation(self):
        meta, _ = sample()
        r = compare(meta, {"front": True, "rear": False}, {"front": False, "rear": True})
        self.assertEqual((r["gained"], r["lost"], r["people_unchanged"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
