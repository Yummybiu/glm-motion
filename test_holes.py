"""CPU regressions for frame selection, asymmetric evidence, gallery leakage and replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from hole_glm import build
from hole_library import cards
from hole_metrics import block, choices, comparisons, delta, gold, logit, stats, uniform
from hole_order import rotate
from hole_plan import schedules
from hole_reference import assignments, classify, order_control
from hole_score import forced, outputs, policies
from hole_views import crop_box


def call(a, b):
    return ("<tool_call>inspect_pair\n<arg_key>before</arg_key><arg_value>"+str(a)+"</arg_value>"
            "\n<arg_key>after</arg_key><arg_value>"+str(b)+"</arg_value></tool_call><|observation|>")


def pair(a, b):
    return [dict(ab=a, reverse=False, top_ab=True), dict(ab=b, reverse=True, top_ab=True)]


def case(name, a, b, x, y):
    return dict(case=f"{name}.{a}.{b}", rec=name, times=[a, b], mounts=[x, y],
                frames=[[f"{name}.{t}.{i}" for i in (-1, 0, 1)] for t in (a, b)])


class HoleReplay(unittest.TestCase):
    def setUp(self):
        self.rows = {"p": case("u", 1, 2, 5, 5), "n": case("u", 1, 3, 5, 6),
                     "b": case("u", 2, 3, 5, 6)}
        self.eyes = [["c", "a", "b"], ["d", "f", "e"]]
        self.meta = {k: dict(quality=0) for row in self.eyes for k in row}

    def test_symmetric_scores_cancel_slot_preference(self):
        self.assertEqual(logit(pair(7, 7)), 0)
        self.assertEqual(logit(pair(3, 5)), -1)
        self.assertEqual(logit(pair(-2, -4)), 1)
        with self.assertRaises(ValueError):
            logit(pair(1, -1)[::-1])
        with self.assertRaises(ValueError):
            logit(pair(float("nan"), -1))

    def test_single_tool_block(self):
        self.assertEqual(block("I will check.\n"+call(1, 6)), (1, 6))
        for raw in (call(5, 6), call(3, 0), call(2, 5)+call(1, 6), call(2, 5)+" extra",
                    "<arg_key>before</arg_key>"+call(2, 4), call(2, 5).replace("after", "before")):
            self.assertIsNone(block(raw))

    def test_strict_fallback_and_display_order(self):
        plan = choices(self.eyes, self.meta, "preface\n"+call(3, 4))
        self.assertEqual(plan["strict"], (1, 1))
        self.assertEqual(plan["agent"], (0, 0))
        self.assertEqual(plan["rule"], (1, 1))
        self.assertEqual(choices(self.eyes, self.meta, call(1, 5))["strict"], (1, 2))

    def test_rotate_labels_and_pixels_separately(self):
        cases = {"trial": dict(frames=self.eyes, times=[20, 90])}
        out = {"trial": {"tool": dict(raw=call(1, 4), args=[1, 4], visual=192, seconds=.1)}}
        def run(a, b):
            return policies(dict(cases=cases, entries=self.meta), out, dict(tools={
                "trial": dict(raw=call(a, b))}))
        plan, info, _ = run(1, 4)
        self.assertEqual(info["same_slot_pair"], 1)
        self.assertEqual(info["same_photo_pair"], 0)
        plan, info, times = run(3, 6)
        self.assertEqual(info["same_slot_pair"], 0)
        self.assertEqual(info["same_photo_pair"], 1)
        self.assertEqual(times["trial"]["rotated"], [20, 84])
        self.assertEqual(rotate(rotate(rotate(self.eyes))), self.eyes)

    def test_swapped_crops_preserve_both_full_images(self):
        pack = {(k, m): k+m for k in ("a", "b") for m in ("full", "hand")}
        true, correct = build(pack, "a", "b", "both")
        false, wrong = build(pack, "a", "b", "scramble")
        self.assertEqual(true, false)
        self.assertEqual(correct[::2], wrong[::2])
        self.assertEqual(correct[1::2], wrong[1::2][::-1])

    def test_crop_keeps_fixed_area_at_image_edges(self):
        self.assertEqual(crop_box([0, 0]), [0, 0, 448, 448])
        self.assertEqual(crop_box([447, 251]), [832, 272, 1280, 720])
        self.assertEqual(crop_box([224, 126]), [416, 136, 864, 584])

    def test_constant_predictions_are_chance_balanced(self):
        result = stats(self.rows, dict(p=-1, n=-1, b=-1))
        self.assertEqual((result["correct"], result["balanced"], result["auc"]), (2, .5, .5))
        self.assertEqual((result["paired"], result["paired_ties"]), (2, 2))

    def test_no_cross_recording_comparison(self):
        self.rows["x"] = case("other", 1, 3, 5, 6)
        self.assertEqual(set(comparisons(self.rows)), {("p", "n"), ("p", "b")})
        c, probes, refs = schedules(self.rows)
        self.assertEqual(len(refs), 2)
        self.assertEqual(len(probes["centers"]), 5)
        for k, (p, n, value) in refs.items():
            anchor, left, right = probes["triples"][k]
            self.assertIn(anchor, c[p])
            self.assertIn(anchor, c[n])
            self.assertEqual(left in c[p], value)
            self.assertLess(left, right)

    def test_grid_replay(self):
        values = {"p": dict.fromkeys(range(9), -1), "n": dict.fromkeys(range(9), -1),
                  "b": {k: int(k > 2) for k in range(9)}}
        a = uniform(self.rows, values)
        self.assertEqual([a[k] for k in ("always_correct", "no_correct", "depends")], [1, 1, 1])
        self.assertAlmostEqual(a["expected_correct"], 1.3333)
        del values["n"][1]
        with self.assertRaises(ValueError):
            uniform(self.rows, values)

    def test_gain_and_loss_are_paired(self):
        a = dict(p=1, n=1, b=-1)
        b = dict(p=-1, n=-1, b=-1)
        self.assertEqual(delta(self.rows, a, b), dict(gain=1, loss=1))

    def test_wrong_twice_has_correct_relation(self):
        truth = {"u.1.0": 5, "u.2.0": 5, "u.3.0": 6}
        labels = {k: 11-v for k, v in truth.items()}
        scores, types = classify(self.rows, {k: (5.5-v) for k, v in labels.items()}, labels, truth)
        self.assertEqual(types, dict(both_wrong=3))
        self.assertEqual(stats(self.rows, scores)["correct"], 3)
        alt = order_control(self.rows, dict(wrong=labels))
        self.assertEqual(alt["guess_56_both"], 2)
        self.assertEqual(alt["other_both"]["wrong"], 0)

    def test_gallery_excludes_entire_owner(self):
        rows = {k: case(k, 10, 12, 5, 6) for k in ("x_1", "x_2", "y", "z", "w")}
        meta = {t: dict(quality=0) for r in rows.values() for f in r["frames"] for t in f}
        vec = {t+m: np.array([1., 0.]) for t in meta for m in ("hand", "full")}
        jobs, refs = cards(dict(cases=rows, entries=meta), vec)
        self.assertEqual(len(jobs), 10)
        for k, (target, x, y) in jobs.items():
            self.assertEqual(len(set(x+y)), 6)
            self.assertNotIn(target, x+y)
            self.assertTrue(all(t.split(".")[0].split("_")[0] != refs[k]["operator"] for t in x+y))

    def test_reverse_group_mapping_and_tie(self):
        ref = {i: dict(event=i, mount=5, first_is_five=i == 1, cosine=.1) for i in (1, 2, 3)}
        _, scores, labels = assignments(ref, {1: pair(4, 2), 2: pair(4, 2), 3: pair(3, 3)})
        self.assertEqual(scores["glm"], {1: 1, 2: -1, 3: 0})
        self.assertEqual(labels["glm"], {1: 5, 2: 6, 3: 6})

    def test_forced_choices_are_counterbalanced(self):
        rows = dict(self.rows)
        rows["p2"], rows["n2"] = case("v", 4, 7, 6, 6), case("v", 4, 6, 6, 5)
        refs = {"a": ("p", "n", True), "b": ("p2", "n2", False)}
        modes = ("full", "both")
        extra = dict(repeat={"a": {m: pair(1, -1) for m in modes}},
                     forced={"a": {m: pair(2, -1) for m in modes}, "b": {m: pair(-2, 1) for m in modes}})
        report, _ = forced(rows, refs, extra, {})
        self.assertEqual(report["forced_both"]["both_orders_correct"], 2)
        self.assertEqual(report["forced_full"]["mean"], 1)

    def test_folder_and_zip_have_identical_keys(self):
        import zipfile
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            content = json.dumps(dict(ok=True))
            (path/"a.json").write_text(content)
            with zipfile.ZipFile(path/"bundle.zip", "w") as z:
                z.writestr("out/a.json", content)
            self.assertEqual(outputs(path), outputs(path/"bundle.zip"))
