"""Get all real final-frame detections. No annotations or answers for this stage."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from vision import Estimator, measure, pick, sha


def check(ok, why="inconsistent input"):
    if not ok:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha(path.read_bytes())


def write(path, row, freeze=False):
    data=(json.dumps(row, sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()
    path.parent.mkdir(exist_ok=True,parents=True)
    if freeze and path.exists():
        check(data==path.read_bytes(),"frozen file differs")
        return
    tmp=path.with_suffix(".pending")
    tmp.write_bytes(data)
    tmp.replace(path)


def image(root,q,index):
    import cv2
    raw=(root/q["files"][index]).read_bytes()
    check(sha(raw)==q["sha256"][index])
    img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    check(img.shape[:2]==(q["height"],q["width"]))
    return img


def detections(q,frame,engine):
    w,h=q["width"],q["height"]
    boxes=np.asarray(engine.det(frame)).reshape(-1,4).clip([0,0,0,0],[w,h,w,h])
    return boxes[(boxes[:,2:]-boxes[:,:2]).min(axis=1)>8]


def joints(engine,frame,box):
    xy,conf=engine.pose(frame,bboxes=[list(box)])
    return np.c_[xy[0],conf[0]].tolist()


def propose(q,root,engine):
    import cv2
    from flow import review
    imgs=[image(root,q,i) for i in range(4)]
    t=perf_counter()
    tr=q.get("tracks") or engine.run(imgs,q["click"])
    est=measure(tr,q["side"])
    rec=dict(id=q["id"],side=q["side"],estimate=est,tracks=tr)
    risk=review(rec,imgs)
    b=detections(q,imgs[-1],engine)
    check(len(b)==tr[-1]["count"])
    last=tr[-1]["box"]
    prior=next((np.asarray(a["box"]) for a in tr[-2::-1] if a["box"] is not None),None)
    pt=np.array(q["click"])*[q["width"],q["height"]]
    selected=pick(b,pt,prior)
    check((selected is None and last is None) or
          (selected is not None and last is not None and np.allclose(selected,last,rtol=0,atol=1e-4)))
    alts=[list(x) for x in b.tolist() if last is None or not np.allclose(x,last,rtol=0,atol=1e-4)]
    check(len(alts)==len(b)-int(last is not None))
    if last is not None:
        again=joints(engine,imgs[-1],last)
        check(np.allclose(again,tr[-1]["joints"],rtol=0,atol=.001),"tail pose differs")
    return dict(**rec,risk=risk,alts=alts,seconds=round(perf_counter()-t,4))


def run(root,folder):
    specs=load(folder/"requests.json")
    engine=Estimator()
    meta=dict(source=digest(folder/"requests.json"),code=digest(Path(__file__)),
              vision=digest(Path(__import__("vision").__file__)),
              flow=digest(Path(__import__("flow").__file__)),engine=engine.info)
    if "weights" in specs:
        check(engine.info["weights"]==specs["weights"])
    write(folder/"pool_meta.json",meta,True)
    t=perf_counter()
    for i,q in enumerate(specs["requests"]):
        file=folder/"pool"/(q["id"]+".json")
        if not file.exists():
            write(file,propose(q,root,engine),True)
        if i%10==0 or i+1==len(specs["requests"]):
            print(i+1,q["id"],round(perf_counter()-t,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("root","folder"):
        p.add_argument(f,type=Path)
    run(**vars(p.parse_args()))
