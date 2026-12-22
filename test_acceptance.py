"""Offline checks for paired measurements, balanced scoring and public counts."""
from pathlib import Path
from unittest import TestCase

import numpy as np

import accept_blind as blind
from accept_audit import bias, target_detail
from accept_blind_input import disagree, draw_view
from accept_compare import complement, paired
from accept_eval import group
from accept_glm import scores, images_for
from accept_inputs import levels, marked
from accept_marks import markers
from accept_policy import decide, enough, groups
from accept_sample import eligible_pair
from motion_pool import load


def example():
    pts = np.full((17,3), [20,50,.75])
    pts[7,:2] = [42,60]
    pts[9,:2] = [46,90]
    t = dict(box=[10,0,110,112], joints=pts.tolist())
    alt = pts.copy()
    alt[9,0] += 20
    return t, alt


def datum(shift=0, pid=1):
    pts = np.full((17,3), [20.,30.,1.])
    pts[9,1] += shift
    return dict(keypoints=pts.ravel().tolist(), person_id=pid, bbox=[1,0,100,150])


def facts():
    return dict(n=3, side="left", dy=[[.2,.2],[.1,-.05]], conf=[.4,.7],
                flow=[.08,.02], hold=[.3,.29], length=[.125,.13], linear=None)


def votes():
    return dict(real=dict(raw=[[0,1],[1,0]]), gray=dict(raw=[[5,1],[5,1]]))


def case(a, b, label, ok=True):
    def opt(p):
        return dict(pred=p, supported=ok, xy=2, y=1)
    return dict(keep=opt(a), upper=opt(b), swap=opt(label), label=label)


class SamplingTests(TestCase):
    def test_boundary(self):
        self.assertFalse(eligible_pair(datum(),datum(2.99),"left"))
        self.assertTrue(eligible_pair(datum(),datum(3),"left"))
        self.assertFalse(eligible_pair(datum(),datum(10),"right"))

    def test_exclude_missing_or_wrong_person(self):
        self.assertFalse(eligible_pair(datum(),None,"left"))
        self.assertFalse(eligible_pair(datum(),datum(10,2),"left"))

    def test_visibility(self):
        b = datum(10)
        b["keypoints"][5*3+2] = 0
        self.assertFalse(eligible_pair(datum(),b,"left"))

    def test_height(self):
        b = datum(10)
        b["bbox"][3] = 109
        self.assertFalse(eligible_pair(datum(),b,"left"))

    def test_small_boundary_uses_original_only(self):
        rows = {str(k):dict(dy=[[.1,k/100],[.5,0.]]) for k in range(6)}
        self.assertEqual(groups(rows)["near"], ({"0","1"},set()))

    def test_fixed_budget(self):
        rows = {str(k):None for k in range(42)}
        actions = {str(k):"swap" if k < 8 else "keep" if k < 21 else "zoom" for k in range(42)}
        z, s = groups(rows,actions)["fixed"]
        self.assertEqual((len(z),len(s),len(z & s)),(21,8,0))
        actions["0"] = "zoom"
        with self.assertRaises(ValueError):
            groups(rows,actions)


class MeasurementTests(TestCase):
    def test_vertical_and_horizontal_distances(self):
        base = np.zeros((2,2,2))
        new = base+[3,4]
        self.assertEqual(levels(base,new,new,100),[.05,0.])

    def test_minimum_flow_support(self):
        base = np.zeros((2,2,2))
        new = base+[3,4]
        new[1,0] *= 9
        self.assertIsNone(levels(base,new,new,100,[[True,True],[False,False]]))
        self.assertEqual(levels(base,new,new,100,[[True,True],[False,True]]),[.05,0.])

    def test_threshold(self):
        self.assertFalse(enough(None))
        self.assertFalse(enough([.01,0]))
        self.assertTrue(enough([.0101,0]))

    def test_arm_check(self):
        f = facts()
        self.assertTrue(decide(f,votes())["cv"])
        f["length"][1] += .03
        result = decide(f,votes())
        self.assertTrue(result["flow"])
        self.assertFalse(result["cv"])

    def test_no_support(self):
        f = facts()
        f.update(n=0, hold=None, flow=None, length=None)
        r = decide(f,votes(),dict(raw=None,anchor=None))
        self.assertFalse(any(r[k] for k in ("anchor","raw","flow","cv","linear","hold")))

    def test_identity_is_separate(self):
        a, b = datum(), datum(10,2)
        pred = np.asarray(b["keypoints"]).reshape(17,3)
        data = target_detail(pred, a, [b], "left")
        self.assertEqual(data["distance"],[0.,10.])
        self.assertEqual(data["nearest"],[False,False])
        self.assertEqual(data["competitor"],[True,True])
        data = target_detail(pred, a, [], "left")
        self.assertEqual(data["competitor"],[False,False])


class ControlTests(TestCase):
    def test_disagreement(self):
        self.assertTrue(disagree(facts()))
        self.assertFalse(disagree(dict(dy=[[.2,-1],[.1,-.2]])))
        self.assertTrue(disagree(dict(dy=[[0,-1],[.1,-.2]])))

    def test_letter_prior(self):
        self.assertEqual(scores([[5,1],[5,1]])["margin"],0)
        self.assertFalse(decide(facts(),votes())["gray"])
        self.assertTrue(decide(facts(),votes())["glm"])
        self.assertTrue(scores([[5,1],[0,1]])["both_old"])

    def test_position_bias(self):
        v = {"a":votes(), "b":votes()}
        self.assertEqual(bias(v, "gray")["both_A"],2)
        self.assertEqual(bias(v, "real")["same_meaning"],2)

    def test_balanced_color_and_position(self):
        self.assertEqual(blind.scores([[3,1]]*4)["margin"], 0)
        self.assertEqual(blind.scores([[1,3],[3,1]]*2)["margin"], 0)
        r = blind.scores([[1,3],[3,1],[3,1],[1,3]])
        self.assertTrue(r["unanimous"] and r["stable"])
        self.assertEqual(r["margin"],2)

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            scores([[0,1],[2,float("nan")]])

    def test_blind_prompt(self):
        f = facts()
        self.assertEqual(blind.messages(f,0,0,"paired"),blind.messages(f,0,0,"blank"))
        self.assertNotEqual(blind.describe(f,0,False),blind.describe(f,1,False))
        self.assertEqual(blind.describe(f,0,True),blind.describe(f,1,True))
        self.assertNotIn("复测", str(blind.messages(f,1,1,"pixels")))

    def test_only_markers(self):
        t, p = example()
        im = np.full((130,140,3), 33, np.uint8)
        for flip in (0,1):
            real = np.array(draw_view(im,t,"left",p,flip))
            dots = np.array(markers((168,224),t,"left",p,flip))
            mask = (dots!=127).any(2)
            self.assertTrue(mask.any() and not mask.all())
            self.assertTrue(np.array_equal(real[mask], dots[mask]))

    def test_gray_images(self):
        views = images_for({}, {}, "", "gray")
        self.assertEqual(len(views),4)
        self.assertTrue(all(np.all(np.asarray(im) == 127) for im in views))
        self.assertEqual(marked(None,dict(box=None),"left").size,(168,224))


class EvaluationTests(TestCase):
    def test_swap_and_remeasurement_do_not_double_count(self):
        rows = dict(a=case("DD","UU","UU"), b=case("DD","UD","DD"), c=case("UD","UU","UU"))
        c = {k:decide(facts(),votes()) for k in rows}
        r = group(rows,c,{"a","b"},{"c"})
        self.assertEqual(r["pose_calls"],5)
        self.assertEqual(r["pre_ceiling"],3)
        self.assertEqual(r["methods"]["glm"]["gain"],2)
        self.assertEqual(r["methods"]["glm"]["repeat_gain"],1)
        self.assertEqual(r["methods"]["glm"]["loss"],1)
        self.assertEqual(r["methods"]["keep"]["correct"],2)
        with self.assertRaises(ValueError):
            group(rows,c,{"a","b"},{"a"})

    def test_silent_changes(self):
        r = group({"a":case("UU","UU","UU")},{"a":decide(facts(),votes())},{"a"},set())
        self.assertEqual(r["methods"]["all"]["accepted"],1)
        self.assertEqual(r["flips"],0)

    def test_unmatched_gain(self):
        r = group({"a":case("UD","UU","UU",False)},{"a":decide(facts(),votes())},{"a"},set())
        self.assertEqual(r["methods"]["all"]["correct"],1)
        self.assertEqual(r["methods"]["all"]["supported"],0)

    def test_mark_comparison(self):
        rows = dict(a=case("DD","UU","UU"), b=case("DD","UD","DD"))
        scores = {k:dict(margin=1,stable=True) for k in rows}
        rev = {k:dict(margin=-1,stable=True) for k in rows}
        results = paired(rows,scores,rev,set(rows),set())
        self.assertEqual((results["pixels_only"],results["marks_only"]),(1,1))
        self.assertEqual(results["different"],2)

    def test_overlap_is_not_a_deployable_policy(self):
        rows = {k:case("DD","UU","UU") for k in ("a","b","c")}
        pixel = {k:dict(margin=1) for k in rows}
        dots = {k:dict(margin=int(k == "a")) for k in rows}
        cv = {k:dict(confidence=k == "b",hold=k == "c",linear=False,flow=False,cv=False) for k in rows}
        v = complement(rows,pixel,dots,cv,set(rows))
        self.assertEqual(v["gains"],3)
        self.assertEqual(v["outside_markers_and_confidence"],1)
        self.assertEqual(v["outside_all_listed"],0)

    def test_aggregate_reconciliation(self):
        base = Path(__file__).with_name("reports")
        main, audit, marks = [load(base/(f"accept_{n}.json")) for n in ("counts","audit","compare")]
        for tag, name in (("old","fixed"),("old","all"),("fresh","all"),("fresh","near")):
            d = main[tag][name]
            check = audit[tag][name]
            control = marks[tag][name]
            self.assertEqual(d["flips"],control["flips"])
            self.assertEqual(control["overlap"]["gains"],control["pixels"]["gain"])
            self.assertEqual(check["pixels"]["total"],control["pixels"]["correct"])
            for m in ("keep","all"):
                self.assertEqual(check[m]["total"],d["methods"][m]["correct"])
            for m in d["methods"].values():
                self.assertEqual(d["initial"]+m["gain"]-m["loss"],m["correct"])
                self.assertEqual(d["methods"]["keep"]["correct"]+m["repeat_net"],m["correct"])
            self.assertEqual(control["pixels_only"]-control["marks_only"],
                             control["pixels"]["correct"]-control["marks"]["correct"])
