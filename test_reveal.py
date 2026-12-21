"""CPU contracts for sequential lookup, sensor history and scoring."""
import unittest
import numpy as np
from PIL import Image

from reveal_plan import times, routes, FIRST, SLOTS, MODES
from reveal_cv import (follow, rgb_first, project, relative, wrist_features, errors,
                       validate_external)
from reveal_direct import unique
from reveal_glm import task
from reveal_tool import parse, options
from reveal_score import route, paths, readback, annotate, decisive, choose, verdicts
from reveal_controls import single_call, oracle_read, tool_paths, audit_fills, ceiling
from couple_score import decode


AXIS = dict(a=[10,10], b=[20,10], pitch=1, side="base")
PAIR = dict(p=[30,17],q=[30,3])
JOB = dict(axis=AXIS,pair=PAIR)
CALL = "<tool_call>inspect_pin\n<arg_key>view</arg_key>\n<arg_value>{}</arg_value>\n</tool_call><|observation|>"


class TestReveal(unittest.TestCase):
    def test_window_offsets(self):
        event = dict(x=30,y=62,views=[42,45,48])
        self.assertEqual(times(event),dict(before=22,before4=26,after=66,after4=70))
        with self.assertRaises(ValueError):
            times(dict(event,x=17))
        with self.assertRaises(ValueError):
            times(dict(event,y=47))

    def test_second_never_jumps_to_unseen_successor(self):
        self.assertEqual(routes("before"), ("before4","after"))
        self.assertEqual(routes("after"), ("after4","before"))
        with self.assertRaises(ValueError):
            routes("before4")

    def test_frame_change_is_invertible(self):
        ref = dict(AXIS,a=[70,60],b=[70,75])
        np.testing.assert_allclose(project(ref,[2,-.8]), [82,105])
        np.testing.assert_allclose(relative(ref,project(ref,[2,-.8])), [2,-.8])

    def test_first_uses_only_triplet(self):
        im = np.zeros((40,50,3),np.uint8)
        other = im.copy()
        other[:] = [185,110,75]
        self.assertEqual(rgb_first([im,im,other],[24,17])["first"],"before")
        self.assertEqual(rgb_first([other,im,im],[24,17])["first"],"after")

    def test_first_return_only(self):
        seen = []
        def view(key):
            seen.append(key)
            self.assertEqual(key,"after")
            return dict(hit=None,cover=.15)
        self.assertEqual(route("after","cv",view,None),("after","after4"))
        self.assertEqual(seen,["after"])

    def test_dummy_does_not_receive_real_image(self):
        picks = {"dummy_before":None}
        self.assertEqual(route("before","dummy",None,picks.__getitem__), FIRST)
        self.assertEqual(route("after","glm",None,{"after":0}.__getitem__),("after","after4"))

    def test_budget(self):
        scores = {key:dict(pick=0) for key in MODES}
        row = dict(first="after",slots={s:dict(cover=.1,risks={"hold":None,"velocity":.2},hit=None)
                                      for s in FIRST})
        items = dict(paths(row,scores))
        self.assertNotIn("cv_anchored",items)
        self.assertEqual(items["glm_glm"],("before","before4"))
        for path in items.values():
            self.assertEqual(len(path),len(set(path)))
            self.assertLessEqual(len(path),2)
            if len(path)==2:
                self.assertIn(path[1],routes(path[0]))

    def test_missing_sensor_uses_rgb(self):
        self.assertEqual(follow("after",dict(cover=.7,hit=None,risks={"hold":None}),"hold"),"before")
        self.assertEqual(follow("after",dict(cover=.7,hit=None,risks={"hold":0.}),"hold"),"after4")
        self.assertEqual(follow("after",dict(cover=0.,hit={"score":1}),"cv"),"before")

    def test_missing_wrist_never_becomes_zero(self):
        hist = np.full((12,2,26,2),np.nan)
        alarms, preds = wrist_features(hist,[0,0],np.zeros((4,2,2)))
        self.assertEqual(alarms,dict(hold=None,velocity=None,anchored=None))
        self.assertEqual(preds["anchored"],[None,None])
        with self.assertRaises(ValueError):
            wrist_features(hist[:-1],[0,0],None)

    def test_forecast_only_displacement(self):
        hist = np.full((12,2,26,2),np.nan)
        hist[-1,0,1] = [30,30]
        hist[-1,0,5] = [40,40]
        forecast = np.full((4,2,2),77.)
        forecast[-1,0] += 40
        alarms, paths0 = wrist_features(hist,[100,100],forecast)
        self.assertAlmostEqual(alarms["anchored"],1.)
        self.assertLess(alarms["hold"],.1)
        self.assertEqual(paths0["velocity"],paths0["hold"])
        _, paths1 = wrist_features(hist,[100,100],forecast+100)
        self.assertEqual(paths0,paths1)
        truth = np.full((3,2,2),np.nan)
        truth[2,0] = [70,70]
        self.assertEqual(errors(paths0,truth)["anchored"][0],[None,None,0.])

    def test_forecast_contract(self):
        raw = dict(inputs="ok",hands={"x":"h"},rows={"x":{"40":[]}})
        validate_external(raw,"ok",{"x":{40}},raw["hands"])
        for plan,times,d in (("bad",{40},raw["hands"]),("ok",{41},raw["hands"]),("ok",{40},{})):
            with self.assertRaises(ValueError):
                validate_external(raw,plan,{"x":times},d)

    def test_only_observed_images_fused(self):
        obs = dict(after=dict(hit=dict(q=[48,3],point=[43,3],score=.7)),before=dict(hit=None))
        self.assertEqual(readback(JOB,("before",),obs.__getitem__)["value"],.5)
        self.assertEqual(readback(JOB,FIRST,obs.__getitem__)["value"],-.4)
        self.assertEqual(readback(JOB,FIRST[::-1],obs.__getitem__)["value"],-.4)
        self.assertEqual(JOB["pair"]["q"],[30,3])
        with self.assertRaises(ValueError):
            readback(JOB,("before","after4"),obs.__getitem__)

    def test_empty_reference_is_unknown(self):
        slots = {"before":dict(hit=dict(point=[44,17],q=[48,3],score=.9))}
        raw = readback(JOB,("before",),slots.__getitem__)
        mark = dict(q_grade=1,q=[48,3],role=True)
        x = annotate(raw,"18",mark,dict(before=None),slots)
        self.assertTrue(x["unresolved"])
        self.assertFalse(x["verified"] or x["miss"] or x["q_ok"])
        self.assertTrue(annotate(raw,"18",mark,dict(before=[5,1]),slots)["miss"])
        self.assertTrue(annotate(raw,"18",mark,dict(before=[42,12]),slots)["verified"])

    def test_reader_can_drop_good_hit(self):
        slots = dict(before=dict(hit=dict(q=[30,3],score=.9,point=[3,3])),
                     after=dict(hit=dict(q=[48,3],score=.8,point=[42,3])))
        raw = readback(JOB,FIRST,slots.__getitem__)
        z = annotate(raw,"18",dict(q_grade=0),dict(before=None,after=[42,3]),slots)
        self.assertTrue(z["seen"] and z["found"] and z["unresolved"])
        self.assertFalse(z["verified"] or z["correct"])

    def test_image_mark_does_not_contaminate_counterfactual(self):
        im = Image.new("RGB",(448,252))
        pics = task(dict(frames=["x"]*4,**PAIR),{"x":im})
        self.assertNotEqual(pics[1].tobytes(),pics[3].tobytes())
        self.assertEqual(im.tobytes(),pics[3].tobytes())
        self.assertIsNone(im.getbbox())

    def test_letters_are_not_actions(self):
        self.assertEqual(decode(dict(gap=[1.,3.]),False)["pick"],1)
        self.assertIsNone(decode(dict(gap=[1.,1.]),False)["pick"])
        self.assertEqual(choose(None,FIRST,"after"),"after")
        with self.assertRaises(ValueError):
            decode(dict(gap=[np.inf,1]),False)

    def test_native_tool_contract(self):
        self.assertEqual(options("before"),("next","after"))
        self.assertEqual(parse(CALL.format("before"),"first"),0)
        self.assertEqual(parse(CALL.format("before"),"after"),1)
        self.assertEqual(parse(CALL.format('"next"'),"after"),0)
        self.assertIsNone(parse(CALL.format("next"),"first"))
        self.assertIsNone(parse(CALL.format("after"),"after"))
        good = CALL.format("next")
        self.assertIsNone(parse("先查。"+good,"after"))
        self.assertEqual(single_call("先查。"+good,"after"),0)
        for bad in (good+good,good+"also","<|user|>"+good,good.replace("inspect_pin","bad")):
            self.assertIsNone(single_call(bad,"after"))

    def test_native_invalid_and_real(self):
        d = dict.fromkeys(MODES)
        out = dict(tool_paths("after",d))
        self.assertEqual(out["free_real"],("after","before"))
        self.assertEqual(out["free_real"],out["free_dummy"])
        d.update(first=0,before=0)
        out = dict(tool_paths("after",d))
        self.assertEqual(out["free_real"],("before","before4"))
        self.assertEqual(out["free_dummy"],FIRST)

    def test_reference_intervention_only(self):
        j = dict(JOB,axis=None)
        vals = {"before":[42,3]}
        slots = dict(before=dict(axis=AXIS))
        self.assertEqual(oracle_read(j,slots,vals,("before",)),(None,None))
        self.assertEqual(oracle_read(j,slots,vals,("before",),True),("before",-.7))

    def test_direct_ambiguous_or_absent(self):
        cand = dict(value=1.,score=.8)
        other = dict(value=-1.,score=.9)
        self.assertIsNone(unique(FIRST,dict(before=[],after=[])))
        self.assertIsNone(unique(FIRST,dict(before=[cand],after=[other])))
        self.assertEqual(unique(FIRST,dict(before=[],after=[other])),("after",other))

    def test_opportunity_counts(self):
        r = dict(cv=dict(path=["before"]),cv_cv=dict(path=list(FIRST)))
        rows = {"x":dict(methods=r)}
        visible = dict.fromkeys(SLOTS)
        visible["after"] = [100,120]
        self.assertEqual(decisive(rows,{"x":visible},"cv"),dict(decisive=1,switch_needed=1,cv=1))
        visible["before"] = [220,120]
        self.assertEqual(decisive(rows,{"x":visible},"cv"),dict(already=1))

    def test_shared_unsupported_fill(self):
        records = {}
        for step,v in zip(("17","20","15","18"),(1,-1,1,-1)):
            add = step=="18"
            methods = dict(base=dict(value=None if add else v),
                           fill=dict(value=v,key="after" if add else None,verified=False))
            records[step] = dict(methods=methods)
        self.assertEqual(verdicts(records,"base"),["defer","defer"])
        self.assertEqual(audit_fills({"x":records},"fill"),dict(hit_unconfirmed=2))

    def test_ceiling_cannot_pick_different_repair_for_each_question(self):
        group = {s:dict(methods=dict(a=dict(value=a),b=dict(value=b)))
                 for s,a,b in zip(("17","20","15","18"),(1,1,1,-1),(1,1,-1,1))}
        upper = ceiling({"x":group},["a","b"])
        self.assertEqual((upper["hit"],upper["joint"]),(1,0))
        group["20"]["methods"]["b"]["value"] = -1
        upper = ceiling({"x":group},["a","b"])
        self.assertEqual((upper["hit"],upper["joint"]),(2,1))


if __name__=="__main__":
    unittest.main()
