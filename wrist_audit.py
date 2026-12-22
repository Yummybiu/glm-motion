"""Independent verification against raw annotations and four image-coordinate conventions."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from motion_pool import check, load, digest, write


def costs(x, points):
    # Independent complex-plane derivation of motion around the elbow.
    z=lambda a:complex(a[0],a[1])
    pts=list(map(z,points))
    c=[]
    for previous,current in x:
        _,s0,e0,w0=map(z,previous)
        _,s,e=map(z,current)
        turn=(e-s)/(e0-s0)
        ratio=min(1.25,max(.75,abs(turn)))
        delta=(w0-e0)*turn/abs(turn)*ratio
        c.append([abs(w-e-delta)+abs(abs(w-e)-abs(delta)) for w in pts])
    return np.asarray(c)


def canonical(raw,flip,person=0):
    # Sum the two logits attached to the same physical wrist after each letter reversal.
    raw=np.array(raw).reshape(2,2,2)
    colors=(raw[:,0]+raw[:,1,::-1])/2
    if flip:
        colors=colors[:,::-1]
    if person:
        colors=colors[::-1]
    return colors[:,1]-colors[:,0]


def points(r,side):
    head=r["bbox_head"]
    arm=[5,7,9] if side=="left" else [6,8,10]
    p=np.array(r["keypoints"]).reshape(-1,3)[arm]
    check(p[:,2].min()>0)
    return np.vstack([np.array(head[:2])+np.array(head[2:])/2,p[:,:2]])


def label(root,g,q):
    split=Path(g["files"][0]).parts[1]
    doc=load(root/"posetrack_data"/split/(g["seq"]+".json"))
    ids={x["file_name"]:x["id"] for x in doc["images"]}
    x,y,u,v=g["rect"]
    check(u-x==v-y and g["side"]==q["side"])
    check(g["frames"][1]-g["frames"][0]==4)
    lookup={}
    for f,expected in zip(g["files"],g["hashes"]):
        check(digest(root/f)==expected)
        actual={a["person_id"]:points(a,q["side"]) for a in doc["annotations"]
                if a["image_id"]==ids[f] and a["person_id"] in g["people"]}
        check(len(actual)==2)
        for n,p in actual.items():
            lookup.setdefault(n,[]).append((p-[x,y])*392/(u-x))
    people=sorted(lookup,key=lambda n:tuple(lookup[n][1][0]))
    answers=[]
    for j,n in enumerate(people):
        earlier,later=lookup[n]
        check(np.allclose(earlier,q["prior"][j],rtol=0,atol=.00051))
        check(np.allclose(later[:3],q["current"][j],rtol=0,atol=.00051))
        ds=np.linalg.norm(np.array(q["candidates"])-later[3],axis=1)
        check(min(ds)<.001 and max(ds)>1)
        answers.append(int(np.argmin(ds)))
    check(sorted(answers)==[0,1] and answers==g["labels"])
    return answers


def run(root,work,out):
    gold=load(work/"gold.json")
    q=load(work/"tasks.json")
    index=load(work/"index.json")
    ex=load(work/"exclusions.json")
    refs=load(work/"views.json")["keys"]
    pal=load(work/"palette_map.json")["keys"]
    single=load(work/"still_map.json")["keys"]
    output=load(work/"decisions.json")
    one=load(work/"still_decisions.json")
    heads,persons,frames=set(),set(),set()
    signs=[]
    c=Counter()
    logs={}
    for name in ("wrists","palette","still"):
        data=load(work/(name+".json"))
        logs[name]=data["rows"]
        with ZipFile(work/(name+".zip")) as z:
            jobs=json.loads(z.read("jobs.json"))
            for k,r in data["rows"].items():
                for mode,b in r.items():
                    f=1 if mode=="points" else 0
                    check(b["images"]==jobs[k]["pics"][f::2])
    for n,g in gold.items():
        k=index[n]
        prefix=g["seq"].split("_")[0]
        check(prefix not in heads and prefix not in ex["recent"])
        check(len(set(g["people"]))==2 and not persons.intersection(g["people"]))
        check(len(set(g["hashes"]))==2 and not frames.intersection(g["hashes"]))
        check(not set(ex["images"]).intersection(g["hashes"]))
        clean=prefix not in ex["sequences"] and not set(ex["people"]).intersection(g["people"])
        check(g["clean"]==clean)
        heads.add(prefix)
        persons.update(g["people"])
        frames.update(g["hashes"])
        t=q[k]
        check(set(t)=={"prior","current","candidates","side","pics"})
        labels=label(root,g,t)
        d=costs(list(zip(t["prior"],t["current"])),t["candidates"])
        check(np.allclose(d[:,0]-d[:,1],output[k]["skeleton"],rtol=0,atol=1e-8))
        correct=d[0,labels[0]]+d[1,labels[1]]
        wrong=d[0,labels[1]]+d[1,labels[0]]
        signs.append(wrong-correct)
        c["skeleton_independent"]+=int(np.argmin(d,axis=1).tolist()==labels)
        c["skeleton_joint"]+=int(wrong>correct)
        for flip,who in product((0,1),repeat=2):
            # Reorder candidates and people *without* touching their physical coordinates.
            rows=list(zip(t["prior"],t["current"]))[::1-2*who]
            perm=costs(rows,t["candidates"][::1-2*flip])
            check(np.allclose(d,perm[::1-2*who,::1-2*flip],rtol=0,atol=1e-8))
            c["geometry_orders"]+=1
        for mode,model in (("rgb","glm"),("points","dots")):
            for src,target,ref in (("wrists",output,refs[k]),("still",one,single[k])):
                r=logs[src][ref["h"]][mode]
                check(np.array_equal(canonical(r["raw"],ref["swap"]),target[k][model]))
                c["logit_pairs"]+=1
        for meta,name in zip(pal[k],("person","wrist","both")):
            r=logs["palette"][meta["h"]]["rgb"]
            check(np.array_equal(canonical(r["raw"],meta["swap"],meta["person"]),output[k][name]))
            c["logit_pairs"]+=1
    c.update(dict(sources=len(heads),people=len(persons),images=len(frames)))
    result=dict(c,smallest_cost_gap=round(float(min(signs)),5),median_cost_gap=round(float(np.median(signs)),5))
    write(out,result,True)
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","work","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
