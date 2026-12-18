"""No downloads or GPU. Verify identities, delays, response orientation and missing-candidate behavior."""
import unittest

from binding_glm import question, uid
from binding_box import BOX
from binding_views import grid, pose_scores, match, switches, STEPS
from binding_score import (D, answer, choices, delta, direction, evaluate, pick, top, unique,
                           replay_at, screen_distractors, verify_first, without_marks)
from binding_shift import later
from binding_zh import zh_question


def item(h, score, yes=False, visible=False):
    return dict(image=h, score=score, yes=yes, visible=visible)


def sample():
    return {("p", a): dict(ref=a, possible=True, rows={b: item(a+b, float(b == a)*i, a == b, a == b)
                                       for b in STEPS}) for i, a in enumerate(STEPS, 1)}


class BindingTest(unittest.TestCase):
    def test_times(self):
        x = grid(dict(start=10, end=23))
        self.assertEqual(x["A"], [16, 19])
        self.assertEqual(x["4"], [23, 27])
        self.assertEqual(x["20"], [39, 43])
        self.assertFalse(set(x["A"]) & {t for d in D for t in x[d]})

    def test_cohort_rejects_duplicate_or_ambiguous_step(self):
        events = [(20, "15"), (100, "18"), (200, "30")]
        jobs = [("tighten_nut", t-10, t+1) for t, k in events]
        self.assertIsNotNone(match(events, jobs))
        self.assertIsNone(match(events+[events[0]], jobs))
        self.assertIsNone(match(events+[(23, "18")], jobs))
        self.assertIsNone(match(events+[(28, "24")], jobs))
        self.assertIsNone(match(events, jobs+[jobs[0]]))

    def test_take_chronology(self):
        spans = {c: dict(start=i*100, end=i*100+20) for i, c in enumerate(STEPS)}
        found = switches(spans, [("take_pin_short", 17, 24), ("take_pin_short", 98, 104),
                                 ("take_wheel", 125, 135), ("take_wheel", 145, 176)])
        self.assertEqual(set(found), {"18"})
        self.assertEqual(found["18"]["start"], 125)

    def test_shift_only_after_the_whole_release_window(self):
        spans = {c: dict(start=i*41, end=i*41+20) for i, c in enumerate(STEPS)}
        events = {c: dict(views={"A": [c+"a", c+"b"]}) for c in STEPS}
        records = {"p": dict(spans=spans, events=events)}
        self.assertEqual(list(later(records)), [
            ("p", "15", "18", ["15a", "15b", "18a", "18b"]),
            ("p", "18", "30", ["18a", "18b", "30a", "30b"])])
        spans["18"]["start"] -= 1
        with self.assertRaises(ValueError):
            list(later(records))

    def test_review_is_not_a_negative_answer(self):
        self.assertEqual([direction(v) for v in ([1, 2], [-1, -1], [1, -1], [1, 0])],
                         ["yes", "no", "disagree", "tie"])
        with self.assertRaises(ValueError):
            direction([1, float("nan")])

    def test_no_visual_labels_means_unmeasured(self):
        stats = {"main": {"correct": 2, "supported": 0, "possible": 0, "available": 0},
                 "top_vs_early": {}, "budget_vs_early": {}, "compare": {"supported": {"lost": 0}}}
        self.assertEqual(without_marks(stats), {"main": {"correct": 2}, "compare": {}})

    def test_prompt(self):
        for f in (question, zh_question):
            for reverse in (False, True):
                self.assertEqual(sum(v["type"] == "image" for v in f(reverse)[0]["content"]), 4)
            self.assertNotEqual(f(True), f(False))
        self.assertNotIn("A=", zh_question(False)[0]["content"][-1]["text"])

    def test_response_positions_and_direction(self):
        a = dict(top=[BOX, 32], ab=[-8, 1])
        b = dict(top=[BOX, 33], ab=[1, -3])
        self.assertTrue(answer([a, b])["yes"])
        self.assertEqual(answer([a, b])["score"], 2)
        self.assertTrue(answer([b, a])["no"])
        self.assertFalse(answer([a, a])["yes"])
        self.assertFalse(answer([a, a])["no"])
        self.assertFalse(answer([dict(a, top=[100, 32]), b])["valid"])
        self.assertFalse(answer([a, dict(b, ab=[1, 0])])["yes"])

    def test_ties_and_deletion(self):
        rows = {"A": item("b", 1, True), "B": item("a", 1, True)}
        self.assertEqual(top(rows), ("B", 0))
        self.assertIsNone(unique(rows))
        items = sample()
        items["p", "15"]["rows"]["18"]["yes"] = True
        s, _ = evaluate(items, "strict")
        self.assertEqual([s[k] for k in ("correct", "wrong", "missing", "review")], [2, 0, 1, 1])

    def test_even_budget_and_absent_target(self):
        scores, log = evaluate(sample(), "budget")
        self.assertEqual((scores["correct"], scores["missing"]), (1, 0))
        self.assertEqual(delta(log, log, "correct")["people_unchanged"], 1)
        self.assertEqual(scores["supported"], 1)
        for group in sample().values():
            self.assertIsNotNone(unique(group["rows"]))

    def test_delayed_replay_cannot_change_choice_or_threshold(self):
        early, late = sample(), sample()
        for key, row in late.items():
            row["rows"]["15"].update(score=100, yes=True)
            row["rows"]["30"].update(visible=False)
        x, y = evaluate(early, "absolute")
        delayed = replay_at(early, late)
        x2, y2 = evaluate(delayed, "absolute")
        self.assertEqual((x["correct"], x2["correct"], x["missing"], x2["missing"]), (1, 1, 0, 0))
        self.assertEqual((x["supported"], x2["supported"]), (1, 0))
        self.assertEqual(y["p", "30"]["choice"], y2["p", "30"]["choice"])
        self.assertTrue(delayed["p", "30"]["rows"]["15"]["yes"])

    def test_absolute_cutoff_does_not_increase_gap_when_gold_deleted(self):
        data = sample()
        data["p", "30"]["rows"]["15"]["score"] = 2.5
        _, by_gap = evaluate(data, "budget")
        _, by_score = evaluate(data, "absolute")
        self.assertTrue(by_gap["p", "30"]["missing"])
        self.assertFalse(by_score["p", "30"]["missing"])

    def test_threshold_transfer_never_rebalances_second_batch(self):
        data = sample()
        for (_, a), row in sample().items():
            row["ref"] = "other"+a
            row["rows"][a]["score"] = 12
            data["07", a] = row
        before, _ = evaluate(data, "absolute", transfer=True)
        for a in STEPS:
            data["07", a]["rows"][a]["score"] = 1
        after, _ = evaluate(data, "absolute", transfer=True)
        self.assertEqual((before["threshold"], after["threshold"]), (3, 3))
        self.assertEqual((before["correct"], after["correct"], after["review"]), (3, 0, 3))

    def test_single_distractor_cannot_set_its_own_threshold(self):
        data = sample()
        data["p", "15"]["rows"]["change"] = item("z", 999)
        result = screen_distractors(data, {("p", "15"): 2, ("p", "18"): 4})
        self.assertEqual(result["threshold"], 3)
        self.assertEqual([result[x+"_accepted"] for x in ("other_pin", "wheel", "take")], [0, 1, 1])

    def test_pose_fallback_and_tie(self):
        motion = pose_scores({s: [[None, None]]*2 for s in ("A", *D)})
        self.assertEqual(pick("pose", motion, motion), "4")
        self.assertEqual(pick("joint", motion, dict(motion, **{"12": 0.5})), "12")

    def test_query_does_not_access_candidates_previous_action(self):
        events, pics, trace = {}, {}, {}
        for j, code in enumerate(STEPS):
            times = grid(dict(start=j*100+1, end=j*100+21))
            for t in set(x for v in times.values() for x in v):
                pics[str(t)] = dict(hands=[None, None])
            views = {k: [f"{t:064x}" for t in v] for k, v in times.items()}
            events[code] = dict(views=views, times=times, pose={d: 0 for d in D})
        clip = dict(events=events, pictures=pics)
        for a in STEPS:
            for b in STEPS:
                for d in D:
                    h = uid(events[a]["views"]["A"]+events[b]["views"][d])
                    trace[h] = dict(rgb=float(d == ("4" if a == b else "20")))
        self.assertEqual(choices(clip, trace, "rgb")["15", "18"][0], "20")
        self.assertEqual(choices(clip, trace, "bank_rgb")["15", "18"][0], "4")
        self.assertEqual(choices(clip, {}, "pose")["15", "18"][0], "4")
        del clip["pictures"]
        self.assertEqual(choices(clip, {}, "12")["15", "18"][0], "12")
        self.assertEqual(choices(clip, trace, "rgb")["15", "18"][0], "20")

    def test_no_fall_through_and_zero_coverage(self):
        x = sample()
        for (_, a), it in x.items():
            for b, v in it["rows"].items():
                v["yes"] = a != b
        s = verify_first(x)
        self.assertEqual(s["quota"], 0)
        self.assertEqual(s["yes"]["missing"], 3)
        self.assertEqual(s["absolute"]["missing"], 0)
        self.assertEqual(s["yes"]["wrong"], 0)


if __name__ == "__main__":
    unittest.main()
