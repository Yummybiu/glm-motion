"""Offline regression tests for the part-following and evidence-request experiments."""
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from contact_anchor import fraction, skin
from contact_contract import EXTRA, compile_need
from contact_compare import consensus
from contact_policy import FIXTURES, decision, oracle, stress
from contact_rank import hand_xy, word
from contact_span import moments
from contact_split import segments
from contact_glm import visual_word
from contact_replay import parse_object, plan, tally
from contact_requests import ROLES, PAIRS, rule, parse
from contact_score import (hits, loose_call, classification, location_labels, pick_clear,
                           quota_test, tie_range, switches, propagation)
from contact_track import automatic, frame, pink, save, stencil, times, transport
from contact_views import crop, labels


def event(d, key, visible, err=None, selected=False, score=.5):
    return dict(offset=d, hash=key, truth=dict(exposed=visible), offset_error=err,
                clip=dict(zero=score, margin=score, neighbor=score), quality=score,
                color=dict(exposed=selected), glm=dict(exposed=selected), both=dict(exposed=selected))


class Geometry(unittest.TestCase):
    def test_windows(self):
        r = dict(spans={"15": dict(end=100), "18": dict(end=200)},
                 events={"18": dict(times={"A": [182]}), "15": dict(times=dict(change=[161, 169]))})
        self.assertEqual(times(r, "15", "sparse"), list(range(96, 121, 4)))
        self.assertEqual(times(r, "15", "dense"), list(range(96, 121)))
        self.assertEqual(times(r, "15", "bridge"), list(range(96, 197)))
        self.assertEqual(times(r, "15", "jump")[7:], [161, 169, 182, 196])
        with self.assertRaises(ValueError):
            times(r, "18", "jump")

    def test_ring(self):
        xy = stencil([30, 40])
        self.assertEqual(xy.shape, (17, 2))
        self.assertEqual(len(np.unique(xy, axis=0)), 17)
        self.assertTrue(np.allclose(xy.mean(axis=0), xy[0]))
        self.assertTrue(np.all(xy[0] == [30, 40]))

    @unittest.skipUnless(find_spec("cv2"), "geometry fitting requires OpenCV")
    def test_consensus_does_not_use_bad_center(self):
        base = stencil([60, 60])
        moved = base+[27, -4]
        moved[:3] = [130, 10]
        visible = np.ones((3, 17), bool)
        visible[1, 0] = False
        visible[2, 4:] = False
        path = transport(np.stack([base, moved, moved]), visible)
        self.assertTrue(np.allclose(path, [[60, 60], [87, 56], [130, 10]]))

    def test_domain_color(self):
        rgb = np.array([[[200, 70, 125], [230, 160, 122], [20, 0, 200]]], np.uint8)
        self.assertEqual(pink(rgb).tolist(), [[True, False, False]])
        self.assertEqual(skin(rgb).tolist(), [[False, True, False]])
        self.assertEqual(fraction(pink(rgb), [0, 0], 0, 1), 1)
        self.assertEqual(fraction(pink(rgb), [200, 200], 1, 2), 0)

    @unittest.skipUnless(find_spec("cv2"), "heuristic requires OpenCV")
    def test_automatic(self):
        im = np.zeros((252, 448, 3), np.uint8)
        a, b, known, found = automatic(im, [None, None])
        self.assertFalse(known or found)
        self.assertTrue(np.allclose(a, b))
        im[32:39, 32:39] = [160, 73, 128]
        im[34:51, 130:155] = [200, 70, 125]
        a, b, known, found = automatic(im, [[100, 100], None])
        self.assertTrue(known and found)
        self.assertTrue(np.allclose(a, b))

    def test_input_bytes_and_crop(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"01_main_0_1"/"rgb"/"000052.jpg"
            path.parent.mkdir(parents=True)
            Image.new("RGB", (1280, 720), "white").save(path)
            im, h = frame(Path(folder), "01", 52, {"pictures": {}})
            self.assertEqual(im.shape, (252, 448, 3))
            self.assertEqual(len(h), 64)
            patch = crop(im, (0, 0))
            self.assertEqual(patch.size, (224, 224))
            self.assertEqual(patch.getpixel((1, 1)), (0, 0, 0))
            self.assertEqual(patch.getpixel((216, 216)), (255, 255, 255))
            with self.assertRaises(ValueError):
                frame(Path(folder), "01", 52, {"pictures": {"52": {"source": "wrong"}}})

    def test_references_are_disjoint(self):
        with TemporaryDirectory() as folder:
            for name in ("seeds_dev", "targets_dev", "seeds_more", "targets_more"):
                save(Path(folder)/(name+".json"), {"17": []})
            with self.assertRaises(ValueError):
                labels(Path(folder))

    def test_visible_target_not_interpolated(self):
        with TemporaryDirectory() as folder:
            f = Path(folder)
            t = {"02": {"end": [[24, 25], None, None]}}
            m = {"02": [[4, 12, 20], [], []]}
            save(f/"other_frames.json", {"02_15_4": [3, 4], "02_15_12": [13, 14]})
            pts = location_labels(f, t, m)
            self.assertEqual(pts["02", "15", 20], [24, 25])
            self.assertEqual(pts["02", "15", 4], [3, 4])
            m["02"][0] = [4, 20]
            with self.assertRaises(ValueError):
                location_labels(f, t, m)


class Evidence(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(hits([8, 12, 20, 21]), dict(n=4, median=16., p8=1, p12=2, p20=3))
        self.assertEqual(hits([]), dict(n=0))
        with self.assertRaises(ValueError):
            hits([float("nan")])
        self.assertEqual(classification([(1, 1), (1, 0), (0, 0), (0, 1)]),
                         dict(n=4, tp=1, fp=1, tn=1, fn=1))

    def test_ties(self):
        items = {i: event(4, str(i), True, err, score=rank) for i, (err, rank) in
                 enumerate([(0, .8), (11, .6), (25, .6), (12, .6), (3, .4)])}
        self.assertEqual(tie_range(items, "neighbor", 3), dict(tied=3, slots=2, minimum=2, maximum=3))
        self.assertEqual(tie_range(items, "neighbor", 0)["maximum"], 0)
        with self.assertRaises(ValueError):
            tie_range(items, "neighbor", 6)

    def test_last_clear_and_reject(self):
        p = {("01", "15"): [event(-4, "a", False), event(4, "aa", True, 11, True),
                            event(12, "ab", True, 14, True), event(20, "ac", False)],
             ("03", "15"): [event(-4, "b", False), event(4, "ba", True, 0),
                            event(12, "bb", False), event(20, "bc", False)],
             ("04", "15"): [event(-4, "c", False), event(4, "ca", False, None, True),
                            event(12, "cb", True, 12), event(20, "cc", False)]}
        self.assertEqual(pick_clear(p["01", "15"][1:], "glm")["offset"], 12)
        result = quota_test(p)
        self.assertEqual(result["glm"]["recommended"], 2)
        self.assertEqual(result["glm"]["review"], 1)
        self.assertEqual(result["glm"]["off_target"], 1)
        self.assertEqual(result["glm"]["uncovered"], 1)
        self.assertEqual(result["glm"]["supported"], 0)
        self.assertEqual(result["glm"]["p20"], 1)
        self.assertEqual(result["neighbor_quota_glm"]["recommended"], 2)
        self.assertEqual(result["best_quota_glm"]["recommended"], 2)
        self.assertEqual(result["always"]["recommended"], 3)

    def test_strict(self):
        head = "<tool_call>request_evidence\n<arg_key>need</arg_key><arg_value>contact</arg_value>"
        call = head+"</tool_call><|observation|>"
        self.assertEqual(parse(call), "contact")
        for text in (head, call+call, "前言"+call, call.replace("contact", "invalid"), call+"解释"):
            self.assertIsNone(parse(text))
        self.assertIsNone(loose_call(head))
        self.assertEqual(loose_call("前言"+call), "contact")
        self.assertEqual(loose_call(head, False), "contact")
        self.assertIsNone(loose_call(call+call, False))
        self.assertIsNone(visual_word("是也可能否"))
        self.assertEqual(visual_word("<|begin_of_box|>疑。<|end_of_box|>"), "疑")
        self.assertEqual(visual_word("否<|user|>"), "否")

    def test_json_prefix(self):
        self.assertEqual(parse_object('{"need":"contact"}<|user|>'), "contact")
        for text in ('{}', '{"need":"no"}', '{"need":"review","need":"both"}',
                     '{"need":"both"}申请', ' {"need":"exposed","extra":1}'):
            self.assertIsNone(parse_object(text))
        self.assertEqual(compile_need(["both"]*2)["arguments"], {"need": "both"})
        for votes in ([], ["both"], ["both", "review"], ["abc"]*2):
            self.assertIsNone(compile_need(votes))

    def test_request_groups(self):
        self.assertEqual(len(set(plan()["object"])), 48)
        for pairs in (PAIRS, EXTRA):
            counts = Counter(r for pair in pairs for _, r in pair)
            self.assertEqual(counts, {r: len(pairs)//2 for r in ROLES})
            self.assertTrue(all(a != b for (_, a), (_, b) in pairs))
        self.assertEqual(tally(PAIRS, rule)["correct"], 32)
        self.assertEqual(tally(EXTRA, rule)["correct"], 5)
        self.assertEqual(tally(EXTRA, lambda _: None)["inappropriate"], 0)


class Transfer(unittest.TestCase):
    def test_schedule_and_restart(self):
        r = dict(spans={"15": dict(end=100), "18": dict(end=200)},
                 events={"18": dict(times={"A": [182]}), "15": dict(times=dict(change=[119, 123]))})
        seq = moments(r)
        self.assertEqual(seq, list(range(96, 121))+[123, 182, 196])
        self.assertEqual(segments(seq, None), [(0, 28)])
        self.assertEqual(segments(seq, 120), [(0, 25), (24, 28)])
        # The extra frame 119 precedes the shared split and is already in the dense span.
        self.assertEqual(segments(times(r, "15", "jump"), 120)[0], (0, 8))
        for boundary in (95, 96, 196):
            with self.assertRaises(ValueError):
                segments(seq, boundary)

    def test_transitions(self):
        before = {"a": (8, 46), "b": (63, 9), "c": (13, 25)}
        after = {"a": (90, 100), "b": (12, 46), "c": (40, 12)}
        table = switches(before, after)
        self.assertEqual(table["old"]["elsewhere"], 1)
        self.assertEqual(table["new"]["old"], 1)
        self.assertEqual(table["elsewhere"]["new"], 1)
        with self.assertRaises(ValueError):
            switches(before, {**after, "a": (5, 5)})
        errors = {"a": {"end": 12}, "b": {"end": 93}}
        starts = {"a": {"init": 18}, "b": {"init": 13}}
        self.assertEqual(propagation(errors, starts, "init", "end")["start_miss_end_hit"], 1)

    def test_number_and_order(self):
        self.assertEqual(word("<|begin_of_box|>2<|end_of_box|><|user|>", 3), 1)
        self.assertIsNone(word("0", 2))
        self.assertIsNone(word("3", 2))
        self.assertIsNone(word("2 或 1", 2))
        self.assertEqual(consensus(0, 3, 4), (0, 0))
        self.assertEqual(consensus(1, 1, 4), (2, None))
        self.assertEqual(consensus(0, None, 1), (None, None))
        self.assertTrue(np.allclose(hand_xy(["f", 0, 0, 200, 100, -3, 70]), [[70, 35]]))

    def test_evidence_is_scoped(self):
        for case, args in FIXTURES.items():
            for need in ROLES:
                self.assertEqual(decision(need, *args), oracle(need, case))
        self.assertEqual(decision("both", "a", "a", "b"), ("request", ("exposed",)))
        self.assertEqual(decision("contact", "a", "a", "b"), ("show", ("contact",)))
        self.assertEqual(decision("review", "a", "a", "a"), ("review", ()))
        self.assertEqual(decision("invalid", "a", "a", "a"), ("review", ()))
        self.assertEqual(decision("both", None, None, None), ("review", ()))
        self.assertEqual(stress(PAIRS, rule)["all_states"], 32)
        self.assertEqual(stress(EXTRA, rule)["correct_on_switch"], 1)


if __name__ == "__main__":
    unittest.main()
