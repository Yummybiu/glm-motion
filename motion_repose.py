"""Counterfactual RTMPose on the second detection. No reference labels or GLM outputs."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from motion_pool import check, digest, image, joints, load, write
from vision import MODELS, WEIGHTS, measure


def transport(prev,tgt,points):
    """Fraction of the same set of third-frame points inside a terminal box."""
    x,y,a,b=tgt
    if prev is None or len(points)==0:
        return 0.
    u,v=np.asarray(points).T
    return float(np.mean((x<=u)&(a>=u)&(y<=v)&(b>=v)))


def supports(imgs,p,other):
    import cv2
    from flow import consistent
    old=p["tracks"][-1]["box"]
    prev=p["tracks"][-2]["box"]
    if prev is None:
        return dict(n=0,support=[0.,0.])
    f,g=[cv2.cvtColor(i,cv2.COLOR_BGR2GRAY) for i in imgs]
    x,y,u,v=prev
    height,width=v-y,u-x
    mask=np.zeros_like(f)
    mask[int(y+.08*height):int(v-.08*height),int(x+.12*width):int(u-.12*width)]=255
    pts=cv2.goodFeaturesToTrack(f,100,.012,max(3,int(.02*height)),mask=mask)
    if pts is None:
        return dict(n=0,support=[0.,0.])
    flow,ok=consistent(f,g,pts,height)
    pts=flow[ok]
    return dict(n=len(pts),support=[transport(prev,box,pts) for box in (old,other)])


def run(root,folder):
    import cv2
    from rtmlib import RTMPose
    cv2.setNumThreads(1)
    weight=MODELS/WEIGHTS[1]
    pairs=load(folder/"pairs.json")
    check(load(folder/"pool_meta.json")["engine"]["weights"][WEIGHTS[1]]==digest(weight))
    model=RTMPose(str(weight),device="cpu")
    check(model.session.get_providers()==["CPUExecutionProvider"])
    meta=dict(input=digest(folder/"pairs.json"),code=digest(Path(__file__)),weights=digest(weight))
    write(folder/"pose_meta.json",meta,True)
    for i,q in enumerate(load(folder/"requests.json")["requests"]):
        k=q["id"]
        file=folder/"poses"/(k+".json")
        if k not in pairs["rows"] or file.exists():
            continue
        p=load(folder/"pool"/(k+".json"))
        check(digest(folder/"pool"/(k+".json"))==pairs["meta"]["rows"][k])
        other=p["alts"][pairs["rows"][k]["competitor"]]
        imgs=[image(root,q,t) for t in [2,3]]
        tic=perf_counter()
        xy,scores=model(imgs[1],bboxes=[list(other)])
        j=np.c_[xy[0],scores[0]].tolist()
        est=measure([p["tracks"][0],dict(joints=j)],q["side"])
        dt=perf_counter()-tic
        s=supports(imgs,p,other)
        write(file,dict(id=k,box=other,joints=j,estimate=est,flow=s,pose_s=round(dt,5)),True)
        if i%20==0:
            print(i+1,flush=True)
    print("complete",len(pairs["rows"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","folder"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
