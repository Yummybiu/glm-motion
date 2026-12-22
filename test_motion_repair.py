"""Offline tests. No model, dataset, GPU, OpenCV or network required."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
from PIL import Image

from motion_audit import audit_track, stats
from motion_decide import align, budget, decisions, direction, interrupted, with_prefix
from motion_gate import gate
from motion_flip import evaluate, match_other
from motion_infer import decode
from motion_live import process, review_crops
from motion_long import close, possible
from motion_pair import choose, histogram, as_bytes
from motion_pool import write
from motion_proof import paired, substitutions
from motion_repose import transport
from motion_review import donors, inputs, parse, PREFIX, SIZE, trim, unpack
from motion_select import truth
from vision import sha


CALL = PREFIX + "A</arg_value>\n</tool_call><|observation|>"


def sample(gaps=(2., -1.)):
    pair = dict(order=[1, 0], competitor=0, color=[.1, .8], resnet=[.2, .9])
    flow = dict(n=9, support=[.8, 0])
    row = {k: [dict(gap=x) for x in gaps] for k in ("real", "gray", "donor")}
    row["free"] = [dict(raw="I choose " + CALL, choice=None)]
    return pair, flow, row


def item(start=True, old=True, alt=False):
    return dict(original="UU", truth="UD", alternate="UD", start=dict(ok=start),
                old=dict(ok=old), challenger=dict(ok=alt), change={"glm": True, "color": False})


def joints(sh, wr):
    a = np.ones((17, 3))
    a[[5, 9], 1] = [sh, wr]
    return a


class ReviewTest(unittest.TestCase):
    def test_same_scene_opposite_answers(self):
        self.assertEqual(evaluate([.9, -.8], 1)["both"], 1)
        self.assertEqual(evaluate([.9, -.8], 0)["reverse_wrong"], 1)
        self.assertEqual(evaluate([-.2, .2], 0)["both"], 1)
        self.assertEqual(evaluate([-.2, -.2], 0)["flipped"], 0)

    def test_no_credit_for_ties(self):
        self.assertEqual(evaluate([0, 1], 0)["ties"], 1)
        self.assertEqual(evaluate([0, 1], 0)["both"], 0)
        with self.assertRaises(ValueError):
            evaluate([np.nan, 2], 1)

    def test_same_scene_ambiguity(self):
        left = dict(bbox=[0, 0, 100, 200])
        right = dict(bbox=[150, 0, 100, 200])
        ix = {(1, 0): left, (2, 0): right, (1, 9): left, (2, 9): right}
        args = ([0, 3, 6, 9], [150, 0, 250, 200], 1, [0, 0, 100, 200])
        self.assertEqual(match_other(ix, *args), right)
        self.assertIsNone(match_other(ix | {(2, 0): left}, *args))
        self.assertIsNone(match_other(ix | {(3, 9): right}, *args))
        self.assertIsNone(match_other(ix | {(2, 0): dict(bbox=[150, 0, 100, 60])}, *args))

    def test_sides(self):
        self.assertEqual(align([0, 1], -8, 4), align([1, 0], 8, -4))
        self.assertEqual(align([1, 0], 8, -4)["margin"], 6)

    def test_invalid_decision(self):
        for order, a in (([1, 1], 1), ([0, 1], np.nan), ([1, 0], -np.inf)):
            with self.assertRaises(ValueError):
                align(order, a, 1)

    def test_position_bias(self):
        out, _ = decisions(*sample((2, 2)))
        self.assertTrue(out["single"])
        self.assertFalse(out["glm"] or out["agree"])

    def test_mean_vs_agreement(self):
        out, _ = decisions(*sample((2, 1)))
        self.assertTrue(out["glm"] and out["interrupted_glm"] and out["preface"])
        self.assertFalse(out["agree"] or out["free"] or out["interrupted_verified"])

    def test_exact_call(self):
        self.assertEqual(parse(CALL), 0)
        self.assertEqual(parse(CALL.replace(">A<", '>"B"<')), 1)
        self.assertIsNone(parse("answer " + CALL))
        self.assertEqual(with_prefix("answer " + CALL), 0)

    def test_ambiguous_tool(self):
        for s in ("A", "x<bad>" + CALL, CALL + CALL, CALL + "text", CALL.replace(">A<", ">C<"),
                  CALL.replace("person", "key"), CALL.replace("measure", "other")):
            self.assertIsNone(with_prefix(s))

    def test_stop(self):
        self.assertEqual(trim([1, 2, 3], [2, 5], 0), [1, 2])
        self.assertEqual(trim([1, 0, 2], 2, 0), [1])
        self.assertEqual(trim([1, 0, 2], 0, 0), [1, 0])

    def test_rank_without_target(self):
        rows = {k: {"risk": {"status": "answered", "flow": v}} for k, v in zip("caebdf", (1, 1, 0, .2, .4, .6))}
        rows["z"] = {"risk": {"status": "no_answer"}}
        self.assertEqual(budget(rows), {"a", "c"})
        self.assertEqual(budget(rows, 0), set())
        self.assertNotIn("z", budget(rows, 1))
        with self.assertRaises(ValueError):
            budget(rows, 1.01)

    def test_threshold(self):
        self.assertFalse(interrupted(dict(n=10, support=[.5, 1])))
        self.assertTrue(interrupted(dict(n=9, support=[1, 0])))
        self.assertTrue(interrupted(dict(n=10, support=[.499, 0])))

    def test_no_unneeded_work(self):
        bad = Mock(side_effect=AssertionError)
        self.assertEqual(gate(None, None, bad), ("unavailable", None))
        self.assertEqual(gate(5, dict(n=17, support=[.7, 0]), bad), ("keep", 5))
        f = dict(n=0, support=[0, 0])
        self.assertEqual(gate(5, f, lambda: (False, bad)), ("checked_keep", 5))
        self.assertEqual(gate(5, f, lambda: (True, lambda: 8)), ("replace", 8))
        bad.assert_not_called()

    def test_support(self):
        p = np.asarray([[0, 1], [4, 5], [2, 7], [-1, 2]])
        self.assertEqual(transport([1], [0, 0, 4, 5], p), .5)
        self.assertEqual(transport(None, [0, 0, 4, 5], p), 0)

    def test_identity_tie(self):
        doc = dict(images=[dict(id=9, file_name="f")],
                   annotations=[dict(track_id=k, image_id=9, bbox=[0, 0, 2, 2]) for k in [0, 1]])
        self.assertFalse(audit_track(doc, "f", 0, [0, 0, 2, 2])["ok"])
        doc["annotations"].pop()
        self.assertTrue(audit_track(doc, "f", 0, [0, 0, 1, 2])["ok"])
        self.assertFalse(audit_track(doc, "f", 0, None)["ok"])

    def test_wrong_person_correct_answer(self):
        rows = {"x": item(), "y": item(start=False, alt=True)}
        counts = stats(rows, "glm", set(rows))
        self.assertEqual(counts["gain"], 2)
        self.assertEqual(counts["gain_verified"], 0)
        self.assertEqual(paired(rows, set(rows))["glm_only_supported"], 0)

    def test_same_answer_repair(self):
        row = item(old=False, alt=True)
        row["original"] = row["truth"]
        counts = stats({"x": row}, "glm", {"x"})
        self.assertEqual(counts["gain"], 0)
        self.assertEqual(counts["ground_gain"], 1)
        self.assertEqual(counts["tail_gain"], 1)

    def test_loss_and_missing(self):
        rows = {"x": dict(item(), truth="UU"), "y": dict(item(), original="--", change={})}
        counts = stats(rows, "glm", set(rows))
        self.assertEqual((counts["loss"], counts["missing"], counts["net"]), (1, 1, -1))

    def test_landmarks(self):
        obs = [dict(joints=joints(20, 40)), dict(joints=joints(10, 25))]
        ref = [dict(keypoints=joints(20, 40).ravel()), dict(keypoints=joints(10, 35).ravel())]
        self.assertEqual(substitutions(obs, ref, "left"),
                         dict(unchanged="UU", wrist="UD", shoulder="UU", both="UD"))
        self.assertEqual(obs[1]["joints"][9, 1], 25)
        self.assertEqual(truth(ref, "left"), ("UD", 5))
        self.assertEqual(direction(None), "--")

    def test_stress_selection(self):
        a = dict(person_id=12, track_id=1, bbox=[0, 0, 100, 120], keypoints=joints(20, 40).ravel())
        b = dict(a, bbox=[40, 0, 100, 120], keypoints=joints(10, 60).ravel())
        self.assertFalse(close(a, b))
        self.assertTrue(close(a, dict(b, track_id=2)))
        self.assertTrue(possible(a, b, "left"))
        self.assertFalse(possible(a, dict(b, person_id=9), "left"))
        self.assertFalse(possible(a, dict(b, bbox=a["bbox"]), "left"))


class ImageTest(unittest.TestCase):
    def setUp(self):
        self.pics = [Image.new("RGB", SIZE, c) for c in ("red", "blue", "red", "green")]

    def test_color_and_competitor(self):
        vec = dict(zip("abcd", map(histogram, self.pics)))
        d = choose("abdc", vec, vec)
        self.assertEqual(d["ids"], ["a", "b", "c"])
        self.assertEqual(d["competitor"], 1)
        self.assertEqual(d["color"], [0, 0, 1])

    def test_keep_first_out_of_alternatives(self):
        vec = dict(zip("abcd", map(histogram, self.pics)))
        self.assertEqual(choose("acbd", vec, vec)["ids"], ["a", "c", "b"])

    def test_swap_control(self):
        bank = dict(zip("abcd", self.pics))
        jobs = {"1": "abc", "2": "dab"}
        self.assertEqual(donors(jobs), {"1": "2", "2": "1"})
        self.assertEqual(inputs(jobs, bank, "1", True, "donor"), [bank[k] for k in "dcb"])
        self.assertEqual(inputs(jobs, bank, "1", False, "gray")[0].getpixel((0, 0)), (127, 127, 127))

    def test_archive_integrity(self):
        pics = {sha(v): v for v in map(as_bytes, self.pics)}
        ids = list(pics)
        jobs = {sha(json.dumps(seq).encode()): seq for seq in (ids, ids[::-1])}
        with TemporaryDirectory() as folder:
            f = Path(folder) / "x.zip"
            for tamper in (False, True):
                with ZipFile(f, "w") as z:
                    z.writestr("jobs.json", json.dumps(jobs))
                    for h, data in pics.items():
                        z.writestr(h + ".png", data + (b"x" if tamper else b""))
                if tamper:
                    with self.assertRaises(ValueError):
                        unpack(f)
                else:
                    self.assertEqual(unpack(f)[0], jobs)

    def test_freeze(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "data.json"
            write(f, {"a": 3}, True)
            with self.assertRaises(ValueError):
                write(f, {"a": 4}, True)

    def test_worker_reject_shape(self):
        with self.assertRaises(ValueError):
            decode([as_bytes(Image.new("RGB", (8, 8)))] * 3)

    def test_no_glm_for_color(self):
        embed = lambda bank: {k: histogram(v) for k, v in bank.items()}
        bad = Mock(side_effect=AssertionError)
        self.assertEqual(review_crops(self.pics, embed, "color", bad, {}), (1, True))
        bad.assert_not_called()
        with self.assertRaises(ValueError):
            review_crops(self.pics, embed, "glm", lambda imgs: dict(hashes=[]), {})

    def test_live_missing(self):
        detector = Mock()
        detector.run.return_value = [dict(box=None, joints=None)] * 4
        bad = Mock(side_effect=AssertionError)
        row = process([np.zeros((2, 2, 3))] * 4, "left", [.5, .4], detector, bad, "glm", bad)
        self.assertEqual(row["status"], "unavailable")
        bad.assert_not_called()


if __name__ == "__main__":
    unittest.main()
