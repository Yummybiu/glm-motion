"""Offline synthetic checks. No real camera data, CUDA or OpenCV."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np
import pivot_glm
import pivot_json
import pivot_named
from contact_track import save
from pivot_alerts import paired
from pivot_cache import picks
from pivot_language import suffix, name_only, receipts, links
from pivot_plan import clocks, prepare
from pivot_score import grade, match, noisy
from pivot_shaft import adjusted, common_middle
from pivot_tasks import tasks, route, ORDER
from retain_forecast import history, forecasts


def fixture():
    pool = {"unseen_main_0_1": dict(complete=True, events={s: dict(mid=101+i) for i, s in enumerate(ORDER)})}
    bank = {"rows": {"unseen_main_0_1": {s: {str(101+i): dict(sha=str(4-i))} for i, s in enumerate(ORDER)}}}
    marks = {str(4-i): dict(axis=dict(a=[0, 0], b=[10, 0], side="base", pitch=1),
                            point=[20+(i % 2)*10, 0]) for i in range(4)}
    return pool, bank, marks


class PivotTests(unittest.TestCase):
    def test_clock_does_not_extend_past_action(self):
        self.assertEqual(clocks(18, 25), [21, 25])
        self.assertEqual(clocks(40, 70), [47, 51, 55, 59, 63])
        with self.assertRaises(ValueError):
            clocks(0, 24)

    def test_exclude_earlier_recording_and_hold_missing_window(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"07_main_2_1"
            folder.mkdir()
            (root/"07_main_0_1").mkdir()
            (root/"07_main_0_1"/"PSR_labels_with_errors.csv").write_text("invalid")
            save(root/"old", dict(pool={"07": ["07_main_0_1", {}]}, archive="v0"))
            events = [(0, 1, 1), (32, 0, 1), (60, 0, 0), (101, 1, 0), (189, 1, 1)]
            (folder/"PSR_labels_raw.csv").write_text("".join(
                f"{t:06d}.jpg,1,1,1,1,1,{a},{b}\n" for t, a, b in events))
            (folder/"PSR_labels_with_errors.csv").write_text("".join(
                f"{t:06d}.jpg,{s}\n" for (t, _, _), s in zip(events[1:], ORDER)))
            with zipfile.ZipFile(root/"z", "w") as archive:
                archive.writestr("s.csv", "".join(
                    f"07_main_2_1,0,{op}_nut,{t-10:06d}.jpg,{t:06d}.jpg\n"
                    for t, op in [(32, "loosen"), (60, "loosen"), (101, "tighten")]))
            data = prepare(root, root/"z", root/"old", root/"plan")["pool"]
            self.assertEqual(list(data), [folder.name])
            z = data[folder.name]
            self.assertTrue(z["old_person"])
            self.assertFalse(z["complete"])
            self.assertNotIn("mid", z["events"]["18"])

    def test_no_tie_or_hidden_fallback(self):
        for x in ((None, -1, 1), (1, 0, 2), (0, -1, 1), (-1, 2, 2)):
            self.assertIsNone(match(*x))
        self.assertEqual(match(1, -1, 2), 1)
        self.assertEqual(match(1, 2, -1), 0)
        self.assertIsNone(match(2, 1, 3, True))
        self.assertEqual(match(2, 1, 2, True), 1)

    def test_double_inversion_is_not_absolute_success(self):
        z = grade([-1, 1, -1, 1])
        self.assertEqual((z["joint"], z["four"], z["absolute"]), (1, 0, 0))
        self.assertEqual(grade([1, -1, -1, 1])["reverse"], 1)
        self.assertEqual(grade([1, -1, 1, None])["abstain"], 2)

    def test_order_changes_and_task_payload_has_no_file_or_time(self):
        bank = fixture()
        prompts, key = tasks(*bank)
        self.assertNotIn("unseen_main", str(prompts))
        self.assertNotIn("101", str(prompts))
        labels = [r["target"] for r in key if r["kind"] == "coordinates"]
        self.assertEqual(labels, ["B", "A", "A", "B"])
        rows = {k: dict(raw="<tool_call>review_window<arg_key>window</arg_key>"
                            "<arg_value>A</arg_value></tool_call>", greedy="A",
                         constrained="A", scores=[3, 1, 2]) for k in prompts}
        r = links(key, rows)["coordinates"]["suffix"]
        self.assertEqual([z["joint"] for z in r["order"]], [0, 0])
        self.assertEqual(r["both"], 0)

    def test_second_read_cannot_supply_missing_anchors(self):
        m = dict(point=[3, 4], axis=None)
        pair = dict(p=[2, 6], q=[6, 2], grade=1)
        self.assertEqual(adjusted(m, pair, "both"), [4, 4])
        self.assertEqual(adjusted(m, pair, "high"), [3, 4])
        self.assertIsNone(adjusted(m, pair, "strict"))
        self.assertEqual(adjusted(m, None, "both"), [3, 4])
        self.assertIsNone(adjusted(m, None, "only"))
        self.assertEqual(noisy([[m]*4], n=8)[1], [0])

    def test_common_middle_does_not_filter_by_prediction(self):
        _, _, marks = fixture()
        frames = [dict(sha=h, mark=m) for h, m in marks.items()]
        pairs = {h: dict(p=m["point"], q=m["point"], grade=2) for h, m in marks.items()}
        pairs["4"].update(p=[25, 0], q=[35, 0], grade=1)
        stats = common_middle([frames], pairs)
        all_rows = stats["projectable"]
        self.assertEqual((all_rows["views"], all_rows["complete"]), (4, 1))
        self.assertEqual(all_rows["methods"]["initial"]["joint"], 1)
        self.assertEqual(all_rows["methods"]["p"]["correct"], 3)
        self.assertEqual(all_rows["methods"]["both"]["joint"], 0)
        self.assertEqual((stats["firm"]["views"], stats["firm"]["complete"]), (3, 0))

    def test_common_middle_no_fallback_or_missing_anchor(self):
        _, _, marks = fixture()
        frames = [dict(sha=h, mark=m) for h, m in marks.items()]
        pairs = {h: dict(p=m["point"], q=m["point"], grade=2) for h, m in marks.items()}
        del pairs["4"]
        marks["3"]["axis"] = None
        marks["2"]["point"] = None
        r = common_middle([frames], pairs)["projectable"]
        self.assertEqual((r["views"], r["rear"], r["complete"]), (1, 1, 0))
        self.assertTrue(all(m["correct"] == 1 and m["joint"] == 0 for m in r["methods"].values()))

    def test_cache_respects_tie_rule_and_score_tradeoff(self):
        f = {t: dict(quality=quality, risks=dict(hold=r))
             for t, quality, r in [(1, .15, 1.), (5, .2, 0.), (9, .2, 0.)]}
        self.assertEqual(picks(f, 5), dict(first=1, middle=5, last=9, quality=9, hold=1))

    def test_no_future_hands_or_zero_fill(self):
        hs = np.zeros((25, 2, 26, 2), float)
        hs[11, 0, 1] = 5
        hs[11, 1, 1] = np.nan
        out = forecasts(history(hs, 11), np.ones((4, 2, 2)))
        hs[12:] = -100
        self.assertEqual(out, forecasts(history(hs, 11), np.ones((4, 2, 2))))
        self.assertEqual(out["anchored"][0][-1], [5, 5])
        self.assertIsNone(out["original"][1])

    def test_offscreen_point_cannot_win_by_its_risk_bonus(self):
        f = {1: dict(xy=[449, 90], quality=0., risks=dict(original=1.)),
             5: dict(xy=[447, 90], quality=.2, risks=dict(original=0.))}
        self.assertEqual(picks(f, 5)["original"], 1)
        self.assertEqual(picks(f, 5, guard=True)["original"], 5)
        f[5]["xy"] = [-1, 120]
        self.assertEqual(picks(f, 5, guard=True)["original"], 5)

    def test_proximity_is_same_hand(self):
        self.assertIsNone(paired([27, None], [None, 23], {}))
        self.assertIsNone(paired([22, 28], [20, 22], {}))
        self.assertEqual(paired([29, None], [22, 1], {"m": [28, 5]}), (True, {"m": False}))

    def test_calls_never_take_letters_from_prose(self):
        raw = "<tool_call>review_window\n<arg_key>window</arg_key>\n<arg_value>B</arg_value></tool_call>"
        self.assertEqual(pivot_glm.parse(raw+"<|observation|>"), "B")
        self.assertIsNone(pivot_glm.parse("A"+raw))
        self.assertEqual(suffix("A"+raw), "B")
        self.assertIsNone(suffix(raw+raw))
        self.assertIsNone(suffix("B"))
        self.assertIsNone(suffix(raw.replace("window</", "other</")))

    def test_no_argument_named_calls(self):
        good = "<tool_call>first_attempt\n</tool_call>"
        self.assertEqual(pivot_named.parse(good), "first_attempt")
        bad = good.replace("\n", "\n<arg_key>id</arg_key>")
        self.assertEqual(name_only(bad), "first_attempt")
        self.assertIsNone(pivot_named.parse(bad))
        self.assertIsNone(pivot_named.parse(good+good))
        self.assertIsNone(pivot_json.parse('{"tool":"first_attempt","id":1}', pivot_named.TOOLS))
        self.assertEqual(pivot_json.parse('{"tool":"clarify_scope"}', pivot_named.TOOLS), "clarify_scope")

    def test_no_status_or_identity_inference(self):
        e = {"16": dict(t=2, mid=1), "15": dict(t=4, mid=3), "19": dict(t=7)}
        self.assertEqual(route(e, "17", "attempt"), 1)
        self.assertEqual(route(e, "17", "accepted"), 3)
        for s, scope in [("20", "attempt"), ("20", "accepted"), ("17", "clarify"), ("other", "attempt")]:
            self.assertIsNone(route(e, s, scope))
        self.assertEqual(receipts({"k": dict(events=e)})["different"], 1)
        del e["16"]["mid"]
        self.assertIsNone(route(e, "17", "attempt"))
        self.assertEqual(route(e, "17", "accepted"), 3)
