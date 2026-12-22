"""No fitting. Match shoulder, elbow, wrist, local texture and motion on the same two views."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from motion_pool import check, digest, load, write
from relay_cv import resnet
from wrist_tools import read_pair, distances, margins


def rotate(u,v,x):
    a = np.arctan2(v[1],v[0])-np.arctan2(u[1],u[0])
    scale = float(np.clip(np.linalg.norm(v)/max(np.linalg.norm(u),1e-8),.75,1.25))
    c,s = np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]]) @ x * scale


def geometry(q):
    old,now,candidates = (np.array(q[key],float) for key in ("prior","current","candidates"))
    s,e,w = old[:,1],old[:,2],old[:,3]
    a,b = now[:,1],now[:,2]
    forearm = np.stack([rotate(y-x,h-g,z-y) for x,y,z,g,h in zip(s,e,w,a,b)])
    predicted = b+forearm
    radius = np.linalg.norm(forearm,axis=1)
    residual = distances(predicted,candidates)
    lengths = np.abs(distances(b,candidates)-radius[:,None])
    return dict(elbow=margins(-distances(b,candidates)), previous=margins(-distances(w,candidates)),
                translation=margins(-distances(w+b-e,candidates)), length=margins(-lengths),
                skeleton=margins(-residual-lengths))


def flow(q,imgs):
    from flow import consistent
    old = np.asarray(q["prior"])[:,3]
    before,after = [np.asarray(x.convert("L")) for x in imgs]
    nxt,valid = consistent(before,after,old,max(before.shape))
    valid &= (nxt>=0).all(1) & (nxt<[before.shape[1],before.shape[0]]).all(1)
    d = margins(-distances(nxt,q["candidates"]))
    return [s if ok else None for s,ok in zip(d,valid)],nxt.tolist()


def patch(im, p):
    x,y=map(round,p)
    return im.crop((x-24,y-24,x+24,y+24))


def color(im):
    p = np.asarray(im).reshape(-1,3).astype(int)//32
    h = np.bincount(p@[64,8,1],minlength=512)
    return np.sqrt(h/h.sum())


def appearance(emb, ids):
    a,b,c,d = [emb[k] for k in ids]
    return margins(np.stack([a,b]) @ np.stack([c,d]).T)


def run(work,weights):
    import cv2
    cv2.setNumThreads(1)
    check(digest(weights).startswith("11ad3fa6"))
    rows,bank,refs={},{},{}
    begin=perf_counter()
    for k,q in load(work/"tasks.json").items():
        imgs=read_pair(work,q)
        r=geometry(q)
        r["flow"],r["tracked"]=flow(q,imgs)
        r["fallback"]=[x if x is not None else y for x,y in zip(r["flow"],r["skeleton"])]
        refs[k]=[]
        pts = [j[3] for j in q["prior"]]+q["candidates"]
        for j,p in enumerate(pts):
            h=k+str(j)
            bank[h]=patch(imgs[j//2],p)
            refs[k].append(h)
        rows[k]=r
    colors={k:color(im) for k,im in bank.items()}
    t=perf_counter()
    features=resnet(bank,weights)
    for k,ids in refs.items():
        rows[k].update(color=appearance(colors,ids),appearance=appearance(features,ids))
    write(work/"cv.json",dict(rows=rows,code=digest(Path(__file__)),source=digest(work/"tasks.json"),
          weights=digest(weights)),True)
    print("two-view CV",len(rows),"total",round(perf_counter()-begin,2),
          "resnet",round(perf_counter()-t,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","weights"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
