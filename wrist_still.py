"""Create a strict current-view GLM archive and run current-only CV checks."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import numpy as np

from motion_pool import check, digest, joints, load, write
from vision import MODELS, WEIGHTS, sha
from wrist_cv import patch, color, appearance
from wrist_tools import distances, margins, read_pair


def build(work):
    src=load(work/"views.json")
    check(src["archive"]==digest(work/"wrists.zip"))
    jobs,refs,images={},{},{}
    with ZipFile(work/"wrists.zip") as z:
        raw=json.loads(z.read("jobs.json"))
        for k,v in src["keys"].items():
            r=raw[v["h"]]
            job=dict(pics=r["pics"][2:],side=r["side"])
            h=sha(json.dumps(job,sort_keys=True).encode())
            check(h not in jobs)
            jobs[h]=job
            refs[k]=dict(h=h,swap=v["swap"])
            for ref in job["pics"]:
                images[ref]=z.read(ref+".png")
    archive=work/"still.zip"
    tmp=archive.with_suffix(".pending")
    with ZipFile(tmp,"w") as z:
        for h,data in sorted(images.items()):
            z.writestr(ZipInfo(h+".png"),data)
        z.writestr(ZipInfo("jobs.json"),json.dumps(jobs,sort_keys=True))
    if archive.exists():
        check(digest(tmp)==digest(archive))
        tmp.unlink()
    else:
        tmp.replace(archive)
    write(work/"still_map.json",dict(keys=refs,source=digest(work/"views.json"),archive=digest(archive)),True)
    print("current only",len(jobs),flush=True)


def upper_box(arm):
    head,s,e=np.array(arm)
    center=(head+s+e)/3+[0.,.35*np.linalg.norm(head-e)]
    height=1.7*max(100.,np.linalg.norm(head-e),np.linalg.norm(s-e)*1.6,
                   abs(s[0]-e[0])*4/3)
    radius=height*np.array([.375,.5])
    return np.r_[center-radius,center+radius].tolist()


def geometry(current,candidates):
    arm=np.asarray(current)
    s,e=arm[:,1],arm[:,2]
    residual=distances(2*e-s,candidates)
    radius=np.linalg.norm(e-s,axis=1)
    size=np.abs(distances(e,candidates)-radius[:,None])
    return dict(extension=margins(-residual),ratio=margins(-size),shape=margins(-size-residual))


def pose(work):
    from rtmlib import RTMPose
    import cv2
    cv2.setNumThreads(1)
    model=SimpleNamespace(pose=RTMPose(str(MODELS/WEIGHTS[1]),device="cpu"))
    check(model.pose.session.get_providers()==["CPUExecutionProvider"])
    start=perf_counter()
    rows={}
    for k,q in load(work/"tasks.json").items():
        im=read_pair(work,q)[1]
        data=np.asarray(im)[:,:,::-1].copy()
        idx=9 if q["side"]=="left" else 10
        boxes=[upper_box(a) for a in q["current"]]
        xy=np.array([joints(model,data,b)[idx] for b in boxes])
        rows[k]=dict(boxes=boxes,raw=xy.tolist(),pose=margins(-distances(xy[:,:2],q["candidates"])))
    write(work/"still_pose.json",dict(inputs=digest(work/"tasks.json"),rows=rows,
          weights=digest(MODELS/WEIGHTS[1]),code=digest(Path(__file__))),True)
    print("still pose",len(rows),round(perf_counter()-start,2),flush=True)


def looks(work,weights):
    from relay_cv import resnet
    check(digest(weights).startswith("11ad3fa6"))
    start=perf_counter()
    rows,bank,refs={},{},{}
    for k,q in load(work/"tasks.json").items():
        im=read_pair(work,q)[1]
        pts=np.mean(np.array(q["current"])[:,1:],axis=1).tolist()+q["candidates"]
        refs[k]=[]
        for i,pt in enumerate(pts):
            h=k+str(i)
            bank[h]=patch(im,pt)
            refs[k].append(h)
    hist={k:color(v) for k,v in bank.items()}
    feat=resnet(bank,weights)
    for k,v in refs.items():
        rows[k]=dict(color=appearance(hist,v),appearance=appearance(feat,v))
    write(work/"still_looks.json",dict(inputs=digest(work/"tasks.json"),rows=rows,
          weights=digest(weights),code=digest(Path(__file__))),True)
    print("still looks",len(rows),round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("method",choices=["build","pose","looks"])
    p.add_argument("--weights",type=Path)
    a=p.parse_args()
    if a.method=="looks":
        looks(a.work,a.weights)
    elif a.method=="pose":
        pose(a.work)
    else:
        build(a.work)
