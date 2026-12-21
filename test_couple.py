"""Offline contract tests for pin binding, blind A/B readout and coverage."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from couple_controls import consistent_pick, interventions, joint_points, paired_queries, same_color
from couple_cv import frame_axes, handcue, location, separate
from couple_glm import render as rings
from couple_inputs import hands_by_frame
from couple_jobs import store
from couple_plan import triplet
from couple_score import ORDER, correct, decode, delta, position, role_summary, usable
from couple_tiles import render as tiles


class Sampling(unittest.TestCase):
    def test_middle_frame_and_freshness(self):
        self.assertEqual(triplet(0,12,set(),True),[3,6,9])
        self.assertEqual(triplet(0,12,{3},True),[4,6,8])
        self.assertIsNone(triplet(0,12,set(range(13)),True))
        self.assertEqual(triplet(0,12,set(range(13)),False),[3,6,9])
        self.assertIsNone(triplet(0,3,set(),False))

    def test_join_sensor_by_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"hands.csv"
            line="000030.jpg,"+",".join(["640","360"]+["0"]*102)+"\n"
            f.write_text("frame,index\n"+line,encoding="utf-8")
            hands=hands_by_frame(f,{30})[30]
            np.testing.assert_allclose(hands[0,0],[280,157.5])
            self.assertTrue(np.isnan(hands[1]).all())
            with self.assertRaises(ValueError):
                hands_by_frame(f,{0})
            f.write_text(line*2,encoding="utf-8")
            with self.assertRaises(ValueError):
                hands_by_frame(f,{30})

    def test_order_hidden_and_duplicates(self):
        tasks, private = {}, {}
        pts=[[40,50],[70,80]]
        for name,points in (("rgb",pts),("hands",pts[::-1]),("bad",[pts[0]]*2)):
            store(tasks,private,"clip",name,["a","b","c"],points,"nut")
        self.assertEqual(len(tasks),1)
        self.assertNotEqual(private["clip"]["rgb"]["flip"],private["clip"]["hands"]["flip"])
        self.assertNotIn("bad",private["clip"])
        self.assertEqual(set(next(iter(tasks.values()))),{"kind","points","frames"})


class Geometry(unittest.TestCase):
    def test_rail_coordinate(self):
        ref=dict(a=[10,20],b=[10,40],pitch=1,side="base")
        origin,basis=frame_axes(ref)
        np.testing.assert_allclose(basis@([10,60]-origin),[1,0])
        pair=dict(p=[0,60],q=[20,60])
        self.assertEqual(location(pair,"both",ref),.5)
        self.assertEqual(location(pair,"q",dict(ref,side="rail")),-.5)
        self.assertIsNone(location(pair,"both",None))
        self.assertIsNone(location(None,"q",ref))
        with self.assertRaises(ValueError):
            frame_axes(dict(a=[1,1],b=[1,1]))

    def test_nonmax(self):
        data=[dict(score=v,xy=[x,0]) for v,x in [(1,1),(2,21),(3,0),(0,90)]]
        self.assertEqual([x["score"] for x in separate(data,"score",2,21)],[3,2])

    def test_two_finger_cue(self):
        points=np.full((2,26,2),np.nan)
        points[0,[5,10]]=[5,10]
        points[1,5]=[5,10]
        np.testing.assert_allclose(handcue([5,10],points),[1,.35])
        np.testing.assert_array_equal(handcue([5,10],None),[0,0])

    def test_directed_both_and_uncertainty(self):
        m=dict(p=[0,5],q=[50,5],p_grade=2,q_grade=1,role=True)
        self.assertEqual(correct(dict(p=[15,5],q=[50,5]),m,"pq"),1)
        self.assertEqual(correct(dict(p=[16,5],q=[50,5]),m,"pq"),0)
        self.assertEqual(correct(dict(p=m["q"],q=m["p"]),m,"pq"),0)
        self.assertFalse(usable(m,"pq",True))
        self.assertTrue(usable(m,"pq",False))
        self.assertFalse(usable(dict(m,role=False),"p",True))
        self.assertFalse(usable(dict(m,q=None),"pq",False))

    def test_same_hole_is_not_absolute_position(self):
        inverted=position([-1,1,-1,1],ORDER)
        self.assertEqual((inverted["joint"],inverted["correct"]),(1,0))
        reverse=position([1,-1,-1,1],ORDER)
        self.assertEqual((reverse["wrong"],reverse["reverse"]),(2,1))
        for xs in ([1,-1,1,1],[1,-1,None,-1],[1,-1,0,-1]):
            self.assertEqual(position(xs,ORDER)["abstain"],2)
        self.assertEqual(position([None,-1],["15","18"])["all_ok"],0)


class Readout(unittest.TestCase):
    def setUp(self):
        self.frames=[Image.new("RGB",(560,315),c) for c in ("red","green","blue")]
        for im in self.frames:
            im.paste("white",(270,125,330,175))
        self.pts=[[180,150],[300,150]]

    def test_marker_swap_preserves_view(self):
        a=rings(self.frames,self.pts)
        b=rings(self.frames,self.pts,True)
        self.assertEqual([x.size for x in a],[(448,252)]+[(336,336)]*3)
        self.assertEqual([x.tobytes()==y.tobytes() for x,y in zip(a,b)],[True,True,False,True])
        s=rings(self.frames,self.pts,still=True)
        self.assertEqual(s[1].tobytes(),s[3].tobytes())
        self.assertEqual(s[2].tobytes(),a[2].tobytes())

    def test_tiles_swap_exact_pixels(self):
        a=tiles(self.frames,self.pts,False,False)
        b=tiles(self.frames,self.pts,True,False)
        self.assertEqual(a[0].tobytes(),b[0].tobytes())
        self.assertNotEqual(a[1].tobytes(),a[2].tobytes())
        self.assertEqual(a[1].tobytes(),b[2].tobytes())
        s=tiles(self.frames,self.pts,False,True)
        first=np.asarray(s[1])
        np.testing.assert_array_equal(first[:,:168],first[:,336:])

    def test_swap_and_raw_letter_bias(self):
        self.assertEqual(decode({"gap":[4,-2]},False),dict(pick=0,first=0,swapped=0,margin=3))
        self.assertEqual(decode({"gap":[4,-2]},True)["pick"],1)
        self.assertIsNone(decode({"gap":[4,4]},True)["pick"])
        v=decode({"gap":[3,1]},False)
        self.assertEqual((v["first"],v["swapped"],v["pick"]),(0,1,0))
        with self.assertRaises(ValueError):
            decode({"gap":[1,float("nan")]},False)

    def test_gains_losses(self):
        self.assertEqual(delta([1,1,0,0],[0,0,1,0]),dict(gain=1,loss=2))
        with self.assertRaises(ValueError):
            delta([0],[])

    def test_two_order_guard(self):
        self.assertEqual(consistent_pick(decode({"gap":[-1,2]},False),0),1)
        self.assertEqual(consistent_pick(decode({"gap":[-1,-2]},False),1),1)
        self.assertEqual(consistent_pick(decode({"gap":[0,0]},False),1),1)

    def test_abstentions_stay_in_paired_counts(self):
        rows={}
        for s in ORDER:
            x=1 if s in ("17","15") else -1
            v=dict(rgb_pair=x,rgb_direct=x,rgb_q=None if s=="18" else x,rgb_movie=1,
                   rgb_nut_read=x,rgb_head_read=x)
            rows[s]=dict(k="one",s=s,values=dict(auto=v))
        result=paired_queries(rows)
        self.assertEqual(result["q_to_pair"]["abstain"]["hit"],2)
        self.assertEqual(result["pair_to_movie"]["hit"]["abstain"],2)
        del rows["17"]
        with self.assertRaises(ValueError):
            paired_queries(rows)

    def test_reviewed_counterfactual_respects_quality_and_keeps_predictions(self):
        rows={}
        for s in ORDER:
            ref=dict(a=[0,0],b=[10,0],pitch=1,side="base")
            xy=[20 if s in ("17","15") else 30,0]
            mark=dict(p=xy,q=xy,axis=None,p_grade=2,q_grade=1)
            pair=dict(p=xy,q=[40,0] if s=="17" else xy)
            rows[s]=dict(k="clip",s=s,same_order=False,cv=dict(axis=ref),mark=mark,
                         method=dict(rgb_pair=pair))
        out=interventions(rows)["reverse_full"]
        self.assertEqual((out["baseline"]["joint"],out["clear_q"]["used"]),(0,0))
        self.assertEqual((out["q"]["joint"],out["q"]["estimated"]),(1,4))
        self.assertEqual(rows["17"]["method"]["rgb_pair"]["q"],[40,0])
        rows["17"]["cv"]["axis"]=None
        self.assertNotIn("reverse_full",interventions(rows))

    def test_role_and_brace_need_opposite_answers(self):
        hit={k:decode(dict(gap=[2,-3]),False) for k in ("movie","still")}
        other={k:decode(dict(gap=[2,-3]),True) for k in ("movie","still")}
        cues=dict.fromkeys(("color","motion","contact","pinch","rgb","hands"),0)
        row=dict(person="one",cues=dict(q=cues),review=dict(role=hit,brace=hit))
        self.assertEqual(role_summary([row],"role")["orders"]["movie"]["joint"],0)
        row["review"]["brace"]=other
        self.assertEqual(role_summary([row],"role")["orders"]["movie"]["joint"],1)

    def test_independent_endpoint_baseline_and_same_color(self):
        a=dict(p=[10,20],q=[10,70])
        b=dict(p=[70,20],q=[70,70])
        mark=dict(**a,p_grade=2,q_grade=2,role=True,touch=False,other=b["p"])
        c=dict(candidates=[a,b],visible=a,p=a["p"],q=b["q"])
        row=dict(mark=mark,cv=dict(rgb=c),person="one",review=dict(nut={}),cues=dict(other=dict(color=1)),
                 control=dict(rgb=dict(contact=1,rgb=0)),tile=dict(rgb=dict(movie=dict(pick=None))),
                 choices=dict(rgb=dict(movie=dict(pick=1))))
        cases={"x":row}
        self.assertEqual(joint_points(cases)["clear"]["radii"]["15"]["hits"],
                         dict(separate=0,direct=1,pair=1,movie=0,tiles=1))
        self.assertEqual(same_color(cases,True)["n"],0)
        self.assertEqual(same_color(cases)["hits_aligned"]["tiles"],1)
        mark["other"]=[250,20]
        self.assertEqual(same_color(cases)["aligned"],0)


if __name__ == "__main__":
    unittest.main()
