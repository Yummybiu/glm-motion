"""Predict person instances and RTMPose wrists from public observations only."""
import argparse
from io import BytesIO
from itertools import permutations
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image

from motion_pool import check, digest, joints, load, write
from vision import MODELS, WEIGHTS, sha


def read_pair(work, q):
    images=[]
    for h in q["pics"]:
        data=(work/"rgb"/(h+".png")).read_bytes()
        check(sha(data)==h)
        images.append(Image.open(BytesIO(data)).convert("RGB"))
    return images


def distances(x, y):
    return np.linalg.norm(np.asarray(x)[:,None,:]-np.asarray(y)[None,:,:],axis=-1)


def margins(sim):
    check(sim.shape==(2,2) and np.isfinite(sim).all())
    return (sim[:,1]-sim[:,0]).tolist()


def masks_at(masks, pts, radius=5):
    h,w = masks.shape[1:]
    vals=[]
    for x,y in pts:
        i,j = round(x),round(y)
        vals.append(masks[:,max(j-radius,0):min(j+radius+1,h),max(i-radius,0):min(i+radius+1,w)].mean((1,2)))
    return np.stack(vals,axis=1)


def mask_assignment(masks, q):
    if len(masks)<2:
        return dict(assigned=None, mask=[None,None], support=None)
    support = np.stack([masks_at(masks,p).mean(1) for p in q["current"]],axis=1)
    pairs = [(support[i,0]+support[j,1],i,j) for i,j in permutations(range(len(masks)),2)
             if min(support[i,0],support[j,1])>=.15]
    if not pairs:
        return dict(assigned=None,mask=[None,None],support=support.tolist())
    _,a,b=max(pairs)
    return dict(assigned=[a,b],mask=margins(masks_at(masks[[a,b]],q["candidates"])),
                support=support.tolist())


def box(past, now):
    # No current wrist or ground-truth body box in this top-down pose window.
    shifted = past[3]+now[2]-past[2]
    hints = np.vstack([now,shifted])
    mid = (hints.max(0)+hints.min(0))*.5
    h = max(96.,1.65*max(np.ptp(hints[:,0])*4/3,np.ptp(hints[:,1])))
    r = np.array([.375,.5])*h
    return np.r_[mid-r,mid+r].tolist()


def run(work, mode, weights=None):
    import cv2
    cv2.setNumThreads(1)
    dest = work/mode
    if mode=="pose":
        from rtmlib import RTMPose
        weights=MODELS/WEIGHTS[1]
        engine=SimpleNamespace(pose=RTMPose(str(weights),device="cpu"))
        check(engine.pose.session.get_providers()==["CPUExecutionProvider"])
    else:
        import torch
        import torchvision as tv
        torch.set_num_threads(3)
        check(digest(weights).startswith("73cbd019"))
        model=tv.models.detection.maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                    min_size=640,max_size=640,box_score_thresh=.3)
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
        model.requires_grad_(False).eval()
    write(work/(mode+"_meta.json"),dict(code=digest(Path(__file__)),weights=digest(weights),
          inputs=digest(work/"tasks.json")),True)
    t=perf_counter()
    for i,(k,q) in enumerate(load(work/"tasks.json").items()):
        path=dest/(k+".json")
        if path.exists():
            continue
        _, im = read_pair(work,q)
        begin=perf_counter()
        if mode=="pose":
            bounds=[box(np.array(a),np.array(b)) for a,b in zip(q["prior"],q["current"])]
            img=np.asarray(im)[:,:,::-1].copy()
            idx=9 if q["side"]=="left" else 10
            preds=np.array([joints(engine,img,b)[idx] for b in bounds])
            out=dict(pose=margins(-distances(preds[:,:2],q["candidates"])),raw=preds.tolist(),boxes=bounds)
        else:
            x=tv.transforms.functional.to_tensor(im)
            with torch.inference_mode():
                res=model([x])[0]
            ids=(res["labels"]==1)&(res["scores"]>=.3)
            masks=res["masks"][ids,0].numpy()
            npz=path.with_suffix(".npz")
            npz.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(npz,mask=np.rint(masks*255).astype(np.uint8))
            out=mask_assignment(masks,q)
            out.update(scores=res["scores"][ids].tolist(),boxes=res["boxes"][ids].tolist())
        write(path,dict(**out,seconds=perf_counter()-begin),True)
        if (i+1)%10==0 or i==0:
            print(mode,i+1,round(perf_counter()-t,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("mode",choices=("pose","mask"))
    p.add_argument("--weights",type=Path)
    run(**vars(p.parse_args()))
