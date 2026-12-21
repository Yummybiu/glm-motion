"""Offline invariant tests for layer readouts and the two-step routing controls."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from contact_track import read, save
from lens_bridge import question, task
from lens_bridge_score import links, signed_choice, verify_slot
from lens_controls import conditional
from lens_dense import symmetric
from lens_frames import build as frame_build
from lens_metrics import decode, distance, match, measure, reference, signed_summary, unit
from lens_open import classify
from lens_plan import plan
from lens_probe import masks, validate
from lens_readout import plain
from lens_score import activation_scores, lang_scores
from lens_slot import BOX
from lens_summary import after_blank, marked_choice, qa_scores
from relay_glm import TOOLS, messages
from relay_inputs import build, unpack
from test_relay import fake


class LensTests(unittest.TestCase):
    def test_flip_scores_in_physical_coordinates(self):
        x = decode([[[2, 2], [2, 2]]], [[0, 1]])
        self.assertEqual((x["first"]["correct"], x["first"]["pair"]), (1, 0))
        self.assertEqual((x["stable"]["correct"], x["balanced"]["invalid"]), (0, 2))
        self.assertEqual((x["changed"], x["switched"]), (0, 0))
        y = decode([[[3, 1], [1, 3]]], [[0, 1]])
        self.assertEqual((y["arg_a"], y["changed"], y["switched"]), (4, 2, 0))
        self.assertEqual(y["balanced"]["pair"], 1)
        self.assertEqual(y["first"]["joint"]["win"], 1)

    def test_inverted_switch_and_missing(self):
        z = decode([[[-2, 2], [1, -1]]], [[0, 1]])
        self.assertEqual((z["stable"]["inverted"], z["switched"]), (1, 2))
        self.assertEqual(signed_choice(None), 0)
        self.assertEqual(measure([[1, 0]])["invalid"], 1)
        with self.assertRaises(ValueError):
            decode([[[1, 0], [0, 1]]], [[0, 0]])
        with self.assertRaises(ValueError):
            signed_summary([float("nan")])

    def test_joint_and_independent_differ(self):
        m = measure([[4, -1], [0, -1], [-1, 1]])
        self.assertEqual((m["pair"], m["same_window"], m["invalid"]), (0, 2, 1))
        self.assertEqual((m["joint"]["win"], m["joint"]["loss"], m["joint"]["tie"]), (1, 1, 1))

    def test_reference_excludes_entire_recording(self):
        x = np.array([[[1, 0], [0, 1]], [[-1, 0], [0, -1]]])
        np.testing.assert_allclose(reference(x), -1)
        with self.assertRaises(ValueError):
            reference(x[:1])
        with self.assertRaises(ValueError):
            unit([0, 0])

    def test_match_does_not_see_the_other_query(self):
        x = np.array([[[1, 0], [0, 1]]])
        q = x.copy()
        q[:, 1] = q[:, 0]
        np.testing.assert_allclose(match(q, x), [[1, -1]])
        np.testing.assert_allclose(match(x, x), [[1, 1]])
        np.testing.assert_allclose(distance(q, x), [[0, 1]])

    def test_exclude_identical_near_but_keep_main(self):
        v = np.tile(np.eye(2), (2, 2, 1, 1))
        result, _ = activation_scores(v, v[:, 0], np.array([[False, True], [True, True]]), {})
        self.assertEqual(result["near"]["n"], 3)
        self.assertEqual(result["near"]["complete_pairs"]["people"], 1)
        self.assertEqual(result["direct"]["pair"], 2)

    def test_early_visual_states_are_causal(self):
        x = np.ones((2, 2, 2, 4, 3))
        x[:, 1, :, 3, 0] = 2
        diag = lang_scores(x)
        self.assertEqual(diag["max_previous_difference"], 0)
        self.assertEqual(diag["receipt"]["changed"], 0)
        self.assertEqual(diag["end"]["changed"], 4)

    def test_spatial_pools(self):
        for h, w in [(7, 12), (11, 20)]:
            global_mask, center, missing = masks(h, w, None)
            self.assertTrue(global_mask.all() and center.any() and not missing.any())
            self.assertTrue(masks(h, w, (0, 0))[-1][0])
            self.assertTrue(masks(h, w, (447, 251))[-1][-1])
            with self.assertRaises(ValueError):
                masks(h, w, (448, 300))

    def test_isolated_scores_join(self):
        np.testing.assert_equal(links([[2, -1], [2, 2]], [[1, -1], [1, -1]]), [[2, 2], [2, -2]])
        np.testing.assert_equal(links([[0, -1]], [[2, 2]]), [[0, 0]])

    def test_bidirectional_token_score(self):
        x = np.array([[1, .2, .1], [.5, .8, .4]])
        self.assertAlmostEqual(symmetric(x), (.9+2.2/3)*.5)
        self.assertEqual(symmetric(x), symmetric(x.T))

    def test_dense_control_matches_coverage(self):
        w = np.ones((2, 2))
        r = conditional([[None, 1], [1, -1]], w, -w)
        self.assertEqual((r["covered"], r["both"]), (3, 1))
        self.assertEqual((r["local"]["correct"], r["dense"]["correct"], r["mean"]["correct"]), (2, 3, 0))
        self.assertEqual(r["dense"]["invalid"], 1)

    def test_plain_option_order(self):
        row = plain()[0]["content"]
        self.assertEqual([k for k, v in enumerate(row) if v["type"] == "image"], [2, 4, 6])
        self.assertEqual([row[k]["text"] for k in [1, 3]], ["候选 A", "候选 B"])

    def test_answer_position_is_verified(self):
        first = dict(meta={}, model=dict(labels=[32, 33]), rows={"x": [
            dict(top=77, tokens=42, grid=[], flip=f) for f in (False, True)]})
        slot = dict(meta=dict(prefix=BOX, parent={}, first=77), rows={"x": [
            dict(top=32, tokens=43, grid=[], flip=f) for f in (False, True)]})
        self.assertEqual(verify_slot(first, slot)["top_ab"], 2)
        slot["rows"]["x"][0]["tokens"] = 42
        with self.assertRaises(ValueError):
            verify_slot(first, slot)

    def test_gray_is_shared_across_the_two_queries(self):
        full = [[[2, 1], [1, 2]]]
        gray = [[[1.5, 1.5], [1.5, 1.5]]]
        self.assertEqual(decode(after_blank(full, gray), [[0, 1]])["first"]["pair"], 1)
        with self.assertRaises(ValueError):
            after_blank(full, full)

    def test_qa_extracts_only_an_explicit_closing_choice(self):
        self.assertEqual(classify("A", True)["strict"], 0)
        self.assertEqual(classify("<|begin_of_box|>B<|end_of_box|>", True)["strict"], 1)
        self.assertEqual(classify("比较A和B，答案是 B。", True)["final"], 1)
        self.assertIsNone(classify("候选 A 或候选 B", True)["final"])
        self.assertIsNone(classify("A", False)["final"])
        self.assertIsNone(classify("分析如下，答案是 A。", True)["strict"])

    def test_qa_does_not_score_unfinished_or_reordered_as_stable(self):
        def pair(s, done):
            return [dict(raw=s, flip=f, length=1, finished=done, **classify(s, done)) for f in (False, True)]
        x = qa_scores({"x": pair("A", True), "y": pair("B", False)}, ["x", "y"], [[0, 1]])
        self.assertEqual(x["format"]["cut"], 2)
        self.assertEqual(x["final"]["first"]["correct"], 1)
        self.assertEqual(x["final"]["stable"]["correct"], 0)

    def test_sensitivity_ignores_ambiguous_or_truncated_marks(self):
        r = dict(finished=True, final=None, raw="图中对应的是 **A**。")
        self.assertEqual(marked_choice(r), 0)
        self.assertIsNone(marked_choice(dict(r, raw="**A** 和 **B**")))
        self.assertIsNone(marked_choice(dict(r, finished=False)))

    def test_neutral_prompt_does_not_mutate_original(self):
        orig = messages()
        items, tools = task()
        self.assertNotEqual(items, orig)
        self.assertNotEqual(tools, TOOLS)
        self.assertEqual(messages(), orig)
        self.assertNotEqual(question(False), question(True))

    def test_blind_schedule_and_frame_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fake(folder)
            relay, out = folder/"relay", folder/"out"
            build(folder, folder/"actions.zip", relay)
            jobs, images = unpack(relay/"input.zip")
            save(relay/"geometry.json", dict(archive=read(relay/"key.json")["archive"],
                                            points={k: dict(point=None) for k in images}))
            plan(relay, out/"plan.json")
            schedule = read(out/"plan.json")
            validate(schedule, jobs, images)
            with self.assertRaises(ValueError):
                validate(dict(schedule, labels=[]), jobs, images)
            with self.assertRaises(ValueError):
                validate(dict(schedule, pairs=[schedule["pairs"][0][::-1]]), jobs, images)
            frame_build(folder, relay, out)
            j, pics = unpack(out/"frames.zip")
            self.assertEqual((len(j), len(pics)), (6, 8))
            self.assertEqual(len({tuple(v["options"]) for v in j.values()}), 1)
            self.assertTrue(all(set(v) == {"options", "receipt"} for v in j.values()))
