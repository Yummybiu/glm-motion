"""Offline regression checks for the action-selection and scoring experiments."""
from itertools import product
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PIL import Image

from joint_glm import ACTIONS, ORDERS, images_for, observation, scores
from joint_check import parse_action
from joint_generate import parse, instruction
from joint_grade import answer, capacity, merge, paired, quality, scored, tally, opportunities, oracle_limit
from joint_input import features, marked
from joint_route import apply, best, cv_action, cv_scores, fixed_counts, plan, select
from joint_zoom import window
from vision import measure


def skeleton(shift=0):
    a = np.ones((17,3))
    a[:, :2] = [55,80]
    a[0, :2] = [55,30]
    a[5, :2] = [75,60]
    a[6, :2] = [35,60]
    a[9, :2] = [80,92+shift]
    a[10, :2] = [30,100]
    return dict(box=[10,15,110,215], joints=a.tolist())


def facts(**kwargs):
    base = dict(flow=.4, confidence=.6, color=[.5,.1], resnet=[.8,.4], alternative=True,
                cut=False, dy=[.08,-.09], side="left", support=.8, points=14)
    return {**base, **kwargs}


def record(pred, matched=True, distance=1):
    return dict(pred=pred, supported=matched, xy=distance, y=distance)


def fake(keep, swap, zoom, support=True):
    return dict(label="UD", keep=record(keep, distance=5), swap=record(swap, support),
                upper=record(zoom, distance=3))


class ZoomTest(TestCase):
    def test_padding(self):
        for side in ("left", "right"):
            for mode, frac in [("upper", .5), ("arm", .35)]:
                x,y,u,v = window(skeleton(), side, mode)
                self.assertAlmostEqual((u-x)/(v-y), .75)
                self.assertGreaterEqual(v-y, 200*frac-1.e-7)

    def test_not_visible(self):
        t = skeleton()
        t["joints"][9][0] = np.inf
        with self.assertRaises(ValueError):
            window(t, "left")

    def test_flip_side(self):
        l = window(skeleton(), "left","arm")
        r = window(skeleton(), "right","arm")
        self.assertGreater(l[0], r[0])

    def test_merge_preserves_other_hand(self):
        ends = [skeleton(), skeleton()]
        new = np.ones((2,17,3))*33
        out = merge(ends,new,"left","both")
        self.assertEqual(out[1]["joints"][9][1],33)
        self.assertEqual(out[1]["joints"][10],ends[1]["joints"][10])
        self.assertEqual(ends[1]["joints"][9][1],92)

    def test_endpoint_only(self):
        ends = [skeleton(), skeleton()]
        new = np.ones((2,17,3))*33
        x = merge(ends,new,"left","end")
        self.assertEqual(x[0]["joints"], ends[0]["joints"])
        self.assertEqual(x[1]["joints"][5][0],33)
        with self.assertRaises(ValueError):
            merge(ends,new,"left","incorrect")

    def test_shoulder_and_wrist_independent(self):
        ends = [skeleton(), skeleton()]
        new = np.ones((2,17,3))*33
        for mode, i in [("wrist",10),("shoulder",6)]:
            out = merge(ends,new,"right",mode)
            self.assertEqual(out[0]["joints"][i],[33]*3)
            self.assertEqual(out[1]["joints"][16-i],ends[1]["joints"][16-i])

    def test_reference_only_in_scoring(self):
        t = skeleton()
        a = dict(keypoints=t["joints"],bbox=[10,15,100,200])
        result = quality([t,skeleton(20)], [a,a], "left")
        self.assertAlmostEqual(result["y_norm"], .025)
        self.assertEqual(result["y"], 5)
        self.assertEqual(result["xy"], 5)
        self.assertEqual(quality([t,t],[a,a],"right")["xy"],0)

    def test_no_reference_for_missing(self):
        self.assertEqual(answer([dict(joints=None), skeleton()], [], "left",False)["pred"], "--")

    def test_markers(self):
        x = np.zeros((240,180,3),dtype="uint8")
        im = marked(x, skeleton(), "left")
        self.assertEqual(im.size, (224,336))
        self.assertGreater(np.asarray(im).max(), 0)
        self.assertEqual(x.max(),0)


class DecisionTest(TestCase):
    def test_semantic_call(self):
        call = '<tool_call>act<arg_key>choice</arg_key><arg_value>"zoom"</arg_value></tool_call>'
        self.assertEqual(parse(call+"<|observation|>"),"zoom")
        self.assertIsNone(parse("prefix"+call))
        self.assertEqual(parse("prefix"+call,True),"zoom")
        self.assertIsNone(parse_action(call.replace("zoom","swap"),False,True))
        self.assertIsNone(parse(call+call,True))
        self.assertIsNone(parse(call+"junk",True))
        self.assertIsNone(parse(call.replace("act","other"),True))

    def test_semantic_reverse(self):
        t,u = instruction(facts(),ACTIONS[::-1])
        self.assertEqual(t[-1]["function"]["parameters"]["properties"]["choice"]["enum"],
                         list(reversed(ACTIONS)))
        self.assertTrue(u[-1]["content"].index("zoom") < u[-1]["content"].index("keep"))

    def test_actions_align(self):
        v = {a:i for i,a in enumerate(ACTIONS)}
        raw = [[v[k] for k in seq] for seq in ORDERS]
        self.assertEqual(scores(raw),v)
        self.assertEqual(best(facts(), scores(raw)),"zoom")

    def test_letter_bias(self):
        z = scores([[8,2,2]]*3)
        self.assertEqual(len(set(z.values())),1)
        self.assertEqual(best(facts(),z),"keep")
        with self.assertRaises(ValueError):
            scores([[8,2,np.nan]]*3)

    def test_no_invalid_swap(self):
        x = facts(alternative=False)
        self.assertEqual(best(x,dict(keep=2,zoom=1,swap=99)),"keep")
        with self.assertRaises(ValueError):
            fixed_counts(["x"], {"x":x}, {"x":cv_scores(x)}, 1, 0)

    def test_facts(self):
        ends = [skeleton(), skeleton(24)]
        row = dict(tracks=[ends[0],None,None,ends[1]], risk=dict(flow=.7,status="answered"),
                   side="left",estimate=measure(ends,"left"))
        f = features(row,None,None)
        self.assertFalse(f["alternative"])
        self.assertEqual(f["dy"],[.12,.12])
        self.assertIn("禁用", observation(f))
        self.assertIsNone(features(dict(estimate=None),None,None))

    def test_donor_all_three(self):
        j = dict(a={"pics":"123"}, b={"pics":"456"})
        bank = {h:h for h in "123456"}
        self.assertEqual(images_for(j,bank,"a","donor"),list("456"))
        self.assertEqual(images_for(j,bank,"a","real"),list("123"))
        gray = images_for(j,bank,"a","gray")
        self.assertEqual(len(gray),3)
        self.assertIsInstance(gray[0], Image.Image)
        self.assertEqual(gray[0].getpixel((30,30)), (127,127,127))

    def test_cut_first(self):
        rows = dict(b=facts(flow=.99),c=facts(cut=True,flow=.1),
                    d=facts(dy=[-.08,.0002]),a=None)
        self.assertEqual(select(rows,.6),["c","d"])
        self.assertEqual(select(rows,.3,True),["b"])
        self.assertFalse(select(rows,0))

    def test_thresholds(self):
        self.assertEqual(cv_action(facts(dy=[-.03,.04])),"keep")
        self.assertEqual(cv_action(facts(dy=[.08,-.02])),"zoom")
        self.assertEqual(cv_action(facts(cut=True,color=[.3,.7],dy=[0,0])),"swap")
        self.assertEqual(cv_action(facts(confidence=.2),"low"),"zoom")

    def test_cv_matches_values(self):
        for c, d, cut in product((.1,.5,.7), (0,.01,.03,.09), (True, False)):
            f = facts(color=[.5,c], dy=[-.25,d], cut=cut)
            self.assertEqual(best(f,cv_scores(f)),cv_action(f))

    def test_dp_vs_enumeration(self):
        keys = list("abcdef")
        signals = {k:facts(alternative=k!="d") for k in keys}
        values = {k:dict(zip(ACTIONS, row)) for k,row in
                  zip(keys,np.random.default_rng(41).normal(size=(6,3)).tolist())}
        def total(acts):
            return sum(values[k][a] for k,a in zip(keys,acts))
        for u,v in [(0,0),(1,2),(4,2),(2,1),(5,0)]:
            legal = (x for x in product(ACTIONS,repeat=6) if x.count("swap")==u
                     and x.count("zoom")==v and x[3]!="swap")
            chosen = fixed_counts(keys,signals,values,u,v)
            self.assertAlmostEqual(total(chosen.values()), max(map(total,legal)))

    def test_execution(self):
        bad = Mock(side_effect=AssertionError)
        self.assertEqual(apply(3,"keep",bad,bad),3)
        self.assertEqual(apply(3,"zoom",bad,lambda x:x+4),7)
        self.assertEqual(apply(3,"swap",lambda x:x-2,bad),1)
        bad.assert_not_called()
        with self.assertRaises(ValueError):
            apply(3,"bogus",bad,bad)

    def test_counts_locked(self):
        inputs = dict(x=facts(cut=True,color=[.4,.8]), y=facts(dy=[.02,.08]), z=facts())
        z = dict(scores=dict(keep=0,swap=3,zoom=1),raw=[[3,0,1]]*3)
        p = {k:{m:z for m in ("real","gray","donor")} for k in inputs}
        result = plan(inputs,p,list(inputs))
        self.assertCountEqual(result["cv"].values(),result["glm_at_cv"].values())
        self.assertCountEqual(result["glm"].values(),result["cv_at_glm"].values())


class AuditTest(TestCase):
    def test_lucky_hit(self):
        x = scored(fake("UU","UD","DU",False),"swap")
        self.assertEqual((x["gain"],x["gain_with_id"],x["id_lost"]),(1,0,1))

    def test_joint_and_score(self):
        x = scored(fake("UU","UD","UD"),"zoom")
        self.assertEqual(x["gain_with_better_joints"],1)
        self.assertEqual(x["supported_gain"],1)

    def test_outside_budget(self):
        a = dict(x=fake("UU","UD","UD"), y=fake("UD","UU","DD"))
        t = tally(a,dict(x="zoom"))
        self.assertEqual((t["n"],t["correct"],t["calls"],t["slots"]),(2,2,2,1))

    def test_cap(self):
        a = dict(x=fake("UU","UD","UD"),y=fake("UU","UD","UU",False),
                 z=fake("UD","DD","UU"))
        cap = capacity(a,a,"upper")
        self.assertEqual((cap["recoverable"],cap["either"],cap["with_id"]),(2,1,1))
        self.assertEqual(cap["safe_only_keep"],1)

    def test_disagreement(self):
        a = dict(x=fake("UD","UU","UD"))
        p = paired(a,{"x":"zoom"},{"x":"swap"})
        self.assertEqual(p["first_only"],1)
        self.assertEqual(p["second_only"],0)

    def test_oracle_cannot_swap_twice(self):
        a = dict(x=fake("UU","UD","UU"),y=fake("DD","UD","DD"))
        self.assertEqual(oracle_limit(a,{"x":"keep","y":"swap"},"upper")["correct"],1)
        self.assertEqual(oracle_limit(a,{"x":"zoom","y":"zoom"},"upper")["correct"],0)

    def test_no_forced_unique_labels(self):
        a = dict(x=fake("UU","UD","UD"),y=fake("UD","DD","UU"),
                 z=fake("UU","DD","UU"))
        c = opportunities(a,dict(x="swap",y="keep",z="zoom"))
        self.assertEqual(c["either_hit"],1)
        self.assertEqual(c["only_keep_hit"],1)
        self.assertEqual(c["took_action_on_unfixable"],1)
        self.assertEqual(c["failed_to_fix"],0)
