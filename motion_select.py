"""Freeze fresh PoseTrack21 val sources. Used only by the dataset builder and grader."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

from motion_pool import check, digest, load, write
from vision import sha


def table(doc):
    paths={x["id"]:x["file_name"] for x in doc["images"]}
    ix={(x["track_id"],int(Path(paths[x["image_id"]]).stem)):x for x in doc["annotations"]}
    return paths,ix


def truth(batch,side):
    j=5 if side=="left" else 6
    a=np.asarray([r["keypoints"] for r in batch]).reshape(-1,17,3)[:,[j,j+4]]
    dy=a[-1,:,1]-a[0,:,1]
    delta=[dy[1],dy[1]-dy[0]]
    return "".join("D" if x>0 else "U" for x in delta), min(abs(x) for x in delta)


def eligible(batch,side):
    if any(x is None for x in batch) or len({x["person_id"] for x in batch})!=1:
        return False
    h=np.asarray([x["bbox"][3] for x in batch])
    if h.min()<120 or h.max()>1.30*h.min():
        return False
    j=5 if side=="left" else 6
    for r in batch:
        pts=np.array(r["keypoints"]).reshape(17,3)[[j,j+4]]
        if not np.isfinite(pts).all() or pts[:,2].min()<=0:
            return False
        x,y,w,l=r["bbox"]
        u,v=pts[-1,:2]
        if not(x<=u<=x+w and y<=v<=y+l):
            return False
    return truth(batch,side)[1]>=.05*np.median(h)


def rank(*args):
    return sha(json.dumps(["motion-tail-v1",*args]).encode())


def get_gold(root,q,g):
    split=Path(q["files"][0]).parts[1]
    doc=load(root/"posetrack_data"/split/(g["seq"]+".json"))
    paths,ix=table(doc)
    batch=[ix[g["track"],t] for t in q["frames"]]
    check([paths[v["image_id"]] for v in batch]==q["files"])
    check(all(x["person_id"]==g["person"] for x in batch))
    check(eligible(batch,q["side"]) and truth(batch,q["side"])[0]==g["label"])
    boxes=[]
    for v in batch:
        x,y,w,h=v["bbox"]
        boxes.append([x,y,x+w,y+h])
    return dict(**g,boxes=boxes)


def select(root,exclusions,out):
    prev=load(exclusions)
    origins=set(prev["sequences"])
    ppl=set(prev["people"])
    used=set(prev["images"])
    trials={}
    refs={}
    available=0
    for f in sorted((root/"posetrack_data"/"val").glob("*.json"),key=lambda x:rank(x.stem)):
        if f.stem.split("_")[0] in origins:
            continue
        available+=1
        doc=load(f)
        paths,ix=table(doc)
        found=[]
        for (track,t),first in ix.items():
            if first["person_id"] in ppl:
                continue
            frames=[t,t+2,t+4,t+6]
            batch=[ix.get((track,k)) for k in frames]
            for side in ("left","right"):
                if eligible(batch,side):
                    found.append((rank(f.stem,track,t,side),track,t,side))
        for key,track,t,side in sorted(found):
            frames=[t,t+2,t+4,t+6]
            batch=[ix[track,k] for k in frames]
            files=[paths[v["image_id"]] for v in batch]
            if not all((root/k).is_file() for k in files):
                continue
            hashes=[digest(root/k) for k in files]
            if len(set(hashes))!=4 or used.intersection(hashes):
                continue
            with Image.open(root/files[0]) as im:
                w,h=im.size
            x,y,b,d=batch[0]["bbox"]
            click=[max(0,min(1,round(q*20)/20)) for q in ((x+b/2)/w,(y+d/2)/h)]
            k="v%03d"%len(trials)
            trials[k]=dict(id=k,side=side,click=click,files=files,frames=frames,
                           width=w,height=h,sha256=hashes)
            person=batch[0]["person_id"]
            refs[k]=dict(id=k,seq=f.stem,person=person,track=track,label=truth(batch,side)[0])
            origins.add(f.stem.split("_")[0])
            ppl.add(person)
            used.update(hashes)
            break
    check(trials)
    write(out/"requests.json",dict(requests=list(trials.values())),True)
    write(out/"truth.json",refs,True)
    write(out/"selection.json",dict(available=available,selected=len(refs),excluded=digest(exclusions),
             code=digest(Path(__file__)),requests=digest(out/"requests.json"),truth=digest(out/"truth.json")),True)
    print("available",available,"selected",len(trials),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for field in ("root","exclusions","out"):
        a.add_argument(field,type=Path)
    select(**vars(a.parse_args()))
