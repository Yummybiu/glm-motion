"""Offline wrist assignment tests. Two targets always share exactly the same observation."""
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image

from motion_pool import load
from wrist_audit import costs, canonical
from wrist_candidates import arm, category, segments
from wrist_controls import substitutions
from wrist_cv import geometry, rotate
from wrist_dense import sample
from wrist_glm import messages, decode
from wrist_numbers import format_points
from wrist_palette import exchange
from wrist_score import assignment, compare, outcome, stats, ensemble, exact, align
from wrist_select import anonymize, near_enough
from wrist_still import geometry as static
from wrist_still import upper_box
from wrist_tools import mask_assignment, box
from wrist_views import draw


def points():
    a=[[40,20],[40,50],[60,90],[180,126]]
    b=[[180,22],[180,52],[125,66],[41,127]]
    return np.asarray([[a,b],[a,b]],float)


def request():
    return anonymize(points(),"left")[1]


class Sampling(TestCase):
    def test_strict_intersection(self):
        self.assertTrue(segments([0,0],[5,5],[0,5],[5,0]))
        self.assertFalse(segments([0,0],[1,1],[1,1],[0,2]))
        self.assertEqual(category(*points()[1],160),"cross")

    def test_unusable_head(self):
        self.assertIsNone(arm(dict(bbox=[0,0,120,180],keypoints=[1]*51,bbox_head=[]),5))

    def test_near_limit(self):
        p=points()
        p[1,0,3]=p[1,1,3]
        self.assertIsNone(category(*p[1],150))
        self.assertTrue(near_enough(dict(kind="near",pts=p)))

    def test_question_schema(self):
        q=request()
        self.assertEqual(set(q),{"side","current","prior","candidates"})
        self.assertEqual(np.shape(q["current"]),(2,3,2))
        self.assertEqual(np.shape(q["prior"]),(2,4,2))

    def test_label_blind(self):
        p=points()
        rect,q,key,_=anonymize(p,"right")
        self.assertEqual(key,[1,0])
        p[1,:,3]=p[1,::-1,3].copy()
        new,obs,other,_=anonymize(p,"right")
        self.assertEqual(obs,q)
        self.assertEqual(rect,new)
        self.assertEqual(other,[0,1])

    def test_record_permutation(self):
        p=points()
        self.assertEqual(anonymize(p,"right")[:3],anonymize(p[:,::-1],"right")[:3])

    def test_cannot_send_label(self):
        for name in ("left","right"):
            a,b=[messages(name,t,0) for t in (0,1)]
            self.assertEqual(a[:-1],b[:-1])
            self.assertEqual(a[-1]["content"].replace("青色","橙色"),b[-1]["content"])
            self.assertNotIn("labels",str(a))


class CV(TestCase):
    def test_rotation_bound(self):
        v=rotate(np.array([2,0]),np.array([0,4]),np.array([4,0]))
        np.testing.assert_allclose(v,[0,5],atol=1e-6)

    def test_static_has_no_prior(self):
        q=request()
        before=static(q["current"],q["candidates"])
        q["prior"]=[]
        self.assertEqual(before,static(q["current"],q["candidates"]))
        self.assertEqual(len(upper_box(q["current"][0])),4)

    def test_candidate_order_symmetry(self):
        q=request()
        a=geometry(q)
        q["candidates"].reverse()
        b=geometry(q)
        for name in a:
            np.testing.assert_allclose(a[name],-np.asarray(b[name]))

    def test_independent_geometry(self):
        q=request()
        c=costs(zip(q["prior"],q["current"]),q["candidates"])
        np.testing.assert_allclose(geometry(q)["skeleton"],c[:,0]-c[:,1])
        self.assertEqual(assignment(geometry(q)["skeleton"],True),[1,0])

    def test_person_symmetry(self):
        q=request()
        a=geometry(q)
        q["prior"].reverse()
        q["current"].reverse()
        b=geometry(q)
        for name in a:
            np.testing.assert_allclose(a[name],b[name][::-1])

    def test_pose_has_no_current_wrist(self):
        t=request()
        def extent():
            return box(np.array(t["prior"][0]),np.array(t["current"][0]))
        a=extent()
        t["candidates"].reverse()
        self.assertEqual(extent(),a)

    def test_mask_abstention(self):
        masks=np.zeros((2,392,392))
        self.assertEqual(mask_assignment(masks,request())["mask"],[None,None])
        self.assertIsNone(mask_assignment(masks[:1],request())["assigned"])

    def test_instance_policies(self):
        masks=np.zeros((2,392,392))
        masks[0,:,:190]=1
        masks[1,:,205:]=1
        a=mask_assignment(masks,request())
        self.assertEqual(a["assigned"],[0,1])
        self.assertEqual(assignment(a["mask"]),[0,1])
        self.assertEqual(mask_assignment(masks[::-1],request())["mask"],a["mask"])

    def test_flow_median(self):
        y=np.full((20,20,2),[3,4])
        y[6,6]=100
        self.assertEqual(sample(y,[(6,6)]).tolist(),[[3,4]])


class Model(TestCase):
    def test_independent_target_logits(self):
        v=[[0,4],[2,0],[3,0],[0,1]]
        self.assertEqual(align(decode(v),0),[3,-2])
        self.assertEqual(align(decode(v),1,1),[2,-3])
        np.testing.assert_allclose(canonical(v,1,1),[2,-3])

    def test_position_only_ties(self):
        logits=[[7,2]]*4
        self.assertEqual(assignment(align(decode(logits),0)),[None,None])

    def test_bad_scores(self):
        with self.assertRaises(ValueError):
            decode([[float("nan"),.2]]*4)

    def test_points_control(self):
        q=request()
        gray=Image.new("RGB",(392,392),(127,)*3)
        rgb=Image.new("RGB",(392,392),(21,18,13))
        a=draw(rgb,q,1,0)
        b=draw(gray,q,1,0)
        mask=(np.asarray(b)!=127).any(2)
        np.testing.assert_array_equal(np.asarray(a)[mask],np.asarray(b)[mask])
        self.assertTrue(mask.any())

    def test_palette_swap_is_involution(self):
        q=request()
        gray=Image.new("RGB",(392,392),(127,)*3)
        a=draw(gray,q,1,0)
        b=exchange(a,a,1,1)
        self.assertNotEqual(a.tobytes(),b.tobytes())
        self.assertEqual(a.tobytes(),exchange(b,b,1,1).tobytes())

    def test_numbers_swap(self):
        a,b=[format_points(request(),i) for i in (0,1)]
        self.assertNotEqual(a,b)
        self.assertEqual(a.split("后图粉圈")[0],b.split("后图粉圈")[0])


class Scoring(TestCase):
    def test_missing_one(self):
        self.assertEqual(assignment([None,2]),[None,1])
        self.assertEqual(assignment([None,2],True),[0,1])
        self.assertEqual(assignment([2,2],True),[None,None])

    def test_collision(self):
        self.assertEqual(outcome([1,1],[1,0]),"same")
        self.assertEqual(outcome([0,1],[1,0]),"swapped")
        self.assertEqual(outcome([0,None],[1,0]),"missing")
        self.assertEqual(assignment([7,1],True),[1,0])

    def test_paired_exact(self):
        self.assertEqual(exact(4,0),.125)
        self.assertEqual(exact(0,0),1)
        self.assertGreater(exact(60,0),0)
        self.assertAlmostEqual(exact(2,5),.453125)

    def test_each_clip_once(self):
        a={"x":[1,0],"y":[1,1]}
        b={"x":[None,1],"y":[1,0]}
        truth={"x":[1,0],"y":[1,0]}
        self.assertEqual(stats(a,truth,truth)["individual"],3)
        self.assertEqual(compare(a,b,truth,truth)["net"],0)
        self.assertEqual(compare(a,b,truth,truth)["w"],1)

    def test_equal_vote_priority(self):
        r=dict(skeleton=[-1,1],mask=[1,-1],pose=[1,-1],glm=[-1,1])
        e=ensemble(r,("skeleton","mask","pose"))
        self.assertEqual(e["cv"],[1,-1])
        self.assertEqual(e["add"],[-1,1])
        self.assertEqual(e["gate"],[-1,1])

    def test_repeat_vote(self):
        r=dict(shape=[-1,1],mask=[1,-1],pose=[1,-1],glm=[-1,1],dots=[1,1])
        a=substitutions({"a":r},("shape","mask","pose"),"shape")
        self.assertEqual(a["a"]["glm"],a["a"]["geometry"])

    def test_public_reconciliation(self):
        path=Path(__file__).with_name("reports")
        data=load(path/"wrist_counts.json")["groups"]
        verify=load(path/"wrist_verified.json")
        n=verify["sources"]
        self.assertEqual(verify["images"],2*n)
        for label in ("independent","joint"):
            a=data["all"][label]
            self.assertEqual(a["counts"]["skeleton"]["both"],verify["skeleton_"+label])
            for k,v in a["counts"].items():
                self.assertEqual(sum(v[s] for s in ("both","missing","same","swapped")),n)
                for u,w in (("clean","archive"),("cross","near")):
                    self.assertEqual(v["both"],data[u][label]["counts"][k]+data[w][label]["counts"][k])
            for k,v in a["pairs"].items():
                x,y=k.split("_vs_")
                self.assertEqual(v["w"]-v["l"],a["counts"][x]["both"]-a["counts"][y]["both"])

    def test_same_view_controls(self):
        root=Path(__file__).with_name("reports")
        controls=load(root/"wrist_controls.json")
        main=load(root/"wrist_counts.json")["groups"]["all"]
        static=load(root/"wrist_still_counts.json")["groups"]["all"]
        for name in ("independent","joint"):
            curves=controls[name]
            for m in ("skeleton","glm","dense_cv"):
                self.assertEqual(curves["counts"][m],main[name]["counts"][m])
            for v,pivot,prefix in (("single",static,""),("two",main,""),("dense",main,"dense_")):
                count=curves["votes"][v]
                self.assertEqual(count["base"]["both"],pivot[name]["counts"][prefix+"cv"]["both"])
                self.assertEqual(count["glm"]["both"],pivot[name]["counts"][prefix+"add"]["both"])
                for x in count.values():
                    self.assertEqual(x["both"]-count["base"]["both"], x["net"])
                    self.assertLessEqual(x["also_glm_recoveries"], min(x["w"],count["glm"]["w"]))

    def test_stress_uses_same_denominator(self):
        root=Path(__file__).with_name("reports")
        data=load(root/"wrist_stress.json")
        check=load(root/"wrist_verified.json")
        for gap,v in data["gaps"].items():
            self.assertLessEqual(v["n"],check["sources"])
            self.assertLessEqual(max(v.values()),v["n"])
        self.assertEqual(data["gaps"]["4"]["joint"],check["skeleton_joint"])
        self.assertGreaterEqual(data["filter"]["pass_after_swap"],data["filter"]["same_category"])
