"""Post-score stress tests. Inspect filter symmetry and longer reference gaps using raw annotations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from motion_pool import check,load
from motion_select import table
from wrist_audit import costs,points
from wrist_candidates import category,arm
from wrist_select import near_enough
from wrist_score import assignment


def classify(pts,h):
    a,b=pts[1]
    if min(np.linalg.norm(p[2]-p[3]) for p in (a,b))<12:
        return None
    kind=category(a,b,h)
    return kind if kind and near_enough(dict(kind=kind,pts=pts)) else None


def decision(p):
    x=costs(zip(p[0],p[1,:,:3]),p[1,:,3])
    return (x[:,0]-x[:,1]).tolist()


def run(root,work,out):
    key=load(work/"index.json")
    rows=load(work/"decisions.json")
    masks=Counter()
    times={n:{} for n in (4,8,12,16)}
    symmetric=[]
    stage={}
    for k,g in load(work/"gold.json").items():
        path=root/"posetrack_data"/Path(g["files"][0]).parts[1]/(g["seq"]+".json")
        _,ix=table(load(path))
        t=g["frames"][-1]
        who=g["tracks"]
        side=g["side"]
        cur=[ix[p,t] for p in who]
        height=sum(r["bbox"][3] for r in cur)/2
        now=np.stack([points(r,side) for r in cur])
        for gap in times:
            then=[ix.get((p,t-gap)) for p in who]
            j=5 if side=="left" else 6
            if any(arm(a,j) is None or a["person_id"]!=c["person_id"] for a,c in zip(then,cur)):
                continue
            pts=np.stack([[points(r,side) for r in then],now])
            if gap==4:
                check(classify(pts,height)==g["kind"])
                swapped=pts.copy()
                swapped[1,:,3]=pts[1,::-1,3]
                alt=classify(swapped,height)
                masks["original_"+g["kind"]]+=1
                if alt:
                    masks["pass_after_swap"]+=1
                    if alt==g["kind"]:
                        symmetric.append(k)
                        masks["same_category"]+=1
            d=decision(pts)
            # Here wrist and person operations use the annotation order together. The key is the identity.
            times[gap][k]=(assignment(d)==[0,1], assignment(d,True)==[0,1])
            if gap==4:
                stage[k]=g
                check(times[gap][k]==tuple(assignment(rows[key[k]]["skeleton"],z)==g["labels"] for z in (False,True)))
    gaps={}
    for gap,tasks in times.items():
        gaps[gap]=dict(n=len(tasks),independent=sum(r[0] for r in tasks.values()),
                       joint=sum(r[1] for r in tasks.values()),
                       base_independent=sum(times[4][k][0] for k in tasks),
                       base_joint=sum(times[4][k][1] for k in tasks))
    same={m:[sum(assignment(rows[key[k]][m],joint)==stage[k]["labels"] for k in symmetric)
             for joint in (False,True)] for m in ("skeleton","dense_cv","glm","dots","raft")}
    data=dict(filter=dict(masks),unchanged=same,gaps=gaps)
    payload=(json.dumps(data,sort_keys=True,indent=1)+"\n").encode()
    if out.exists():
        check(payload==out.read_bytes())
    else:
        out.write_bytes(payload)
    print(data)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","work","out"):
        parser.add_argument(k,type=Path)
    run(**vars(parser.parse_args()))
