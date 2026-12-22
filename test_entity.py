"""CPU-only contract tests for the entity audit. Images and outcomes here are synthetic."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image
from contact_track import save
from entity_control import assignment, difference
from entity_glm import mark, render, sha, uid, unpack
from entity_kind import category
from entity_plan import grouping, lock
from entity_reference import swap
from entity_score import (assess, auc, binary, classify, compare, fuse, ids_for,
                          point_table, semantic, subset, top, transition)
from pivot_tasks import ORDER
from reveal_plan import SLOTS


def image_data():
    p=BytesIO()
    Image.new("RGB",(560,315),"grey").save(p,"PNG")
    return p.getvalue()


def package(root,change=None):
    data=image_data()
    digest=sha(data)
    job=dict(frames=[digest,digest],point=[22,27])
    key=uid(job)
    if change:
        job.update(change)
    rows={key:job}
    with ZipFile(root/"input.zip","w") as z:
        z.writestr("jobs.json",json.dumps(rows))
        z.writestr(digest+".png",data)
    save(root/"marks.json",{key:"rig"})
    save(root/"order.json",grouping(rows))
    save(root/"key.json",{})
    return key


def event(base=None,alt=.2):
    slots={m:[] for m in SLOTS}
    slots["before"]=[dict(id="p",score=3.,value=.9)]
    slots["after"]=[dict(id="q",score=1.,value=alt)]
    return dict(base=base,cv=["before","after"],slots=slots,person="x")


class EntityInputs(unittest.TestCase):
    def test_decode(self):
        with TemporaryDirectory() as tmp:
            k=package(Path(tmp))
            rows,bank=unpack(Path(tmp)/"input.zip")
            self.assertEqual(rows[k]["point"],[22,27])
            self.assertEqual(len(bank),1)

    def test_changed_point_breaks_id(self):
        with TemporaryDirectory() as tmp:
            package(Path(tmp),dict(point=[21,27]))
            with self.assertRaises(ValueError):
                unpack(Path(tmp)/"input.zip")

    def test_extra_archive_file(self):
        with TemporaryDirectory() as tmp:
            package(Path(tmp))
            with ZipFile(Path(tmp)/"input.zip","a") as z:
                z.writestr("hints","label")
            with self.assertRaises(ValueError):
                unpack(Path(tmp)/"input.zip")

    def test_reject_label_change(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            k=package(root)
            lock(root)
            save(root/"marks.json",{k:"paper"})
            with self.assertRaises(ValueError):
                lock(root)

    def test_center_is_independent(self):
        bank={"a":Image.new("RGB",(560,315),"white")}
        def pixels(point,mode):
            return [x.tobytes() for x in render(dict(frames=["a","a"],point=point),bank,mode)]
        self.assertEqual(pixels([5,272],"center"),pixels([290,7],"center"))
        a,b=pixels([5,272],"point"),pixels([290,7],"point")
        self.assertEqual(a[0],b[0])
        self.assertNotEqual(a[1],b[1])
        self.assertNotEqual(a[2],b[2])

    def test_circle_keeps_center_and_original(self):
        im=Image.new("RGB",(50,50),"red")
        out=mark(im,(25,25),9)
        self.assertEqual(out.getpixel((25,25)),im.getpixel((25,25)))
        self.assertNotEqual(out.getpixel((34,25)),im.getpixel((34,25)))

    def test_groups_by_both_images(self):
        rows={k:dict(frames=v) for k,v in zip("abc",["12","12","32"])}
        self.assertCountEqual(grouping(rows),[["a","b"],["c"]])

    def test_unique_points_and_operator_split(self):
        e=event()
        self.assertEqual(len(ids_for({"a":e,"b":e},"cv")),2)
        self.assertFalse(subset({"a":e,"b":e},["x"]))
        with self.assertRaises(ValueError):
            ids_for({"a":e,"b":dict(e,person="y")})


class ReferenceControl(unittest.TestCase):
    def test_swap_leaves_point_and_review_fixed(self):
        r=dict(frames=["op","review"],point=[17,7])
        for name,first in (("repeat","op"),("self","review"),("donor","other")):
            s=swap(r,name,{"op":"other"})
            self.assertEqual(s["frames"],[first,"review"])
            self.assertEqual(s["point"],r["point"])
        self.assertEqual(r["frames"][0],"op")

    def test_assignment_does_not_use_same_person_or_pilot(self):
        people={"a":"18","b":"x","c":"x","d":"y","e":"21"}
        jobs={k:dict(frames=[k,"review"]) for k in people}
        given=assignment(jobs,people)
        self.assertEqual(given["b"],"d")
        self.assertEqual(given["c"],"d")
        self.assertTrue(set(given.values())<=set("bcd"))
        self.assertEqual(given,assignment(dict(reversed(list(jobs.items()))),people))

    def test_no_donor_fails(self):
        with self.assertRaises(ValueError):
            assignment({"k":dict(frames=["a","b"])},{"k":"x"})

    def test_count_disagreements_between_rejections(self):
        r=difference(["a","b"],dict(a=dict(kind=-1,other=-2),b=dict(kind=1,other=-1)),
                     dict(a=dict(kind=2,other=1),b=dict(kind=0,other=1)),"other")
        self.assertEqual((r["changed_class"],r["changed_pass"]),(2,1))


class EntityScores(unittest.TestCase):
    def test_opposite_questions(self):
        self.assertEqual(binary(dict(gap=[7,-3],top=[1,2]))["glm"],5)
        self.assertEqual(binary(dict(gap=[4,4],top=[1,1]))["glm"],0)

    def test_tie_cannot_pass(self):
        self.assertEqual(category([1,2,0,0,0],[3,2,0,0,0]),(0.,1))

    def test_box_position_is_prompt_specific(self):
        a,b=[5,0,0,0,0],[0,3,0,0,0]
        row=dict(scores=[[b,a],[a,b]],top=[[77,3],[4,1]])
        self.assertEqual(semantic(row,77),(5.,0))
        self.assertEqual(semantic(row,77,0),(1.,0))

    def test_equal_scores(self):
        self.assertEqual(auc([2,3],[2]),.75)
        self.assertIsNone(auc([],[1]))
        self.assertEqual(top({"b":2,"a":2},1),{"a"})
        with self.assertRaises(ValueError):
            top({"b":float("nan")},1)

    def test_unresolved_excluded_only_from_truth(self):
        c=classify({"a"},{"b"},{"a","u"})
        self.assertEqual((c["tp"],c["tn"],c["balanced"]),(1,1,1.))
        self.assertIsNone(classify({"a"},set(),set())["balanced"])

    def test_mixed_points_and_retained_count(self):
        owners=dict(a="p",b="p",u="q")
        jobs={i:dict(frames=["1","2" if i!="u" else "3"]) for i in owners}
        truth=dict(a="rig",b="paper",u="unknown")
        scores={i:dict(cv=s,kind=t) for i,s,t in zip("abu",[2,-1,4],[1,2,-1])}
        p=point_table(owners,jobs,truth,scores)
        self.assertEqual((p["mixed"],p["kind_quota"]),(1,2))
        self.assertEqual(p["methods"]["cv"]["mixed_both"],1)
        self.assertEqual(p["methods"]["kind"]["mixed_rank"],0)
        self.assertEqual(p["methods"]["cv"]["kind_matched"]["unknown"],1)

    def test_cluster_differences(self):
        owners=dict(a="p",b="p",c="q",d="q")
        marks=dict(a="rig",b="loose",c="rig",d="other")
        scores={i:dict(old=-s,new=s) for i,s in zip("abcd",[2,-1,1,-2])}
        diff=compare(owners,marks,scores,"old","new")
        self.assertEqual(diff["people"]["gain"],2)
        self.assertEqual(diff["point"]["gain"],4)
        self.assertEqual(diff["auc_delta_interval"],[1.,1.])
        self.assertEqual(diff["balanced_delta_interval"],[1.,1.])


class EntityReplay(unittest.TestCase):
    def test_preserve_established_position(self):
        e=event(-.7)
        self.assertEqual(fuse(e,e["cv"],{"p","q"}),(-.7,None,None))

    def test_only_replace_when_requested(self):
        e=event()
        self.assertEqual(fuse(e,e["cv"],{"p","q"})[2]["id"],"p")
        self.assertEqual(fuse(e,e["cv"],{"q"})[2]["id"],"q")
        self.assertIsNone(fuse(e,e["cv"],{"q"},True)[2])

    def test_conflicting_signs(self):
        e=event(alt=-.2)
        self.assertIsNone(fuse(e,e["cv"],{"p","q"})[2])
        self.assertIsNone(fuse(e,e["cv"],{"q"},True)[2])
        self.assertEqual(fuse(e,e["cv"],{"q"})[0],-.2)

    def test_shared_paper_counts_once_but_supports_two_answers(self):
        e={s:dict(k="clip",s=s) for s in ORDER}
        r={s:dict(value=v,id=None) for s,v in zip(ORDER,[1,-1,1,-1])}
        r["18"].update(id="candidate",mark="paper",verified=False)
        a,q=assess(e,r)
        self.assertEqual(a["filled_by"],{"paper":1})
        self.assertEqual(a["dependent"],{"hit_external":2})
        r["18"].update(value=None,id=None)
        b,p=assess(e,r)
        self.assertEqual(b["abstain"],2)
        self.assertEqual(transition(q,p),{"hit_defer":2})

    def test_right_object_wrong_end(self):
        e={s:dict(k="clip",s=s) for s in ORDER}
        r={s:dict(value=v,id=None) for s,v in zip(ORDER,[1,1,1,-1])}
        r["20"].update(id="candidate",mark="rig",verified=False)
        a,q=assess(e,r)
        self.assertEqual(q["clip"],["hit","wrong"])
        self.assertEqual(a["dependent"],{"wrong_rig":1})


if __name__=="__main__":
    unittest.main()
