"""A separately specified, longer-interval stress set. Only public motion labels select clips."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from motion_pool import check, digest, load, write
from motion_select import rank, table, truth


def midpoint(a):
    x,y,w,h=a["bbox"]
    return np.array([x+w/2,y+h/2])


def close(a,b):
    if a is None or a["track_id"]==b["track_id"]:
        return False
    return bool((abs(midpoint(a)-midpoint(b))<np.asarray(a["bbox"][2:])).all())


def possible(start,end,side):
    k=5 if side=="left" else 6
    if start is None or end is None or start["person_id"]!=end["person_id"]:
        return False
    for a in (start,end):
        if a["bbox"][3]<110 or a["bbox"][2]<=0:
            return False
        pts=np.asarray(a["keypoints"]).reshape(17,3)[[k,k+4]]
        if not np.isfinite(pts).all() or pts[:,2].min()<=0:
            return False
    size=(start["bbox"][3]+end["bbox"][3])/2
    return np.linalg.norm(midpoint(end)-midpoint(start))>=size*.12 and truth([start,end],side)[1]>=.05*size


def get_long_gold(root,q,g):
    paths,ix=table(load(root/"posetrack_data"/"train"/(g["seq"]+".json")))
    a,b=[ix[g["track"],t] for t in q["frames"][::3]]
    check(a["person_id"]==g["person"] and possible(a,b,q["side"]))
    check(truth([a,b],q["side"])[0]==g["label"])
    check(q["files"][::3]==[paths[x["image_id"]] for x in (a,b)])
    check(q["frames"]==[q["frames"][0]+j for j in (0,8,16,24)])
    return g


def run(root,prev,short,out):
    frozen=load(prev)
    seq=set(frozen["sequences"])
    people=set(frozen["people"])
    used=set(frozen["images"])
    for g in load(short/"truth.json").values():
        seq.add(g["seq"].split("_")[0])
        people.add(g["person"])
    for q in load(short/"requests.json")["requests"]:
        used.update(q["sha256"])
    gold={}
    requests=[]
    for f in sorted((root/"posetrack_data/train").glob("*.json"),key=lambda f:rank("long",f.stem)):
        if f.stem.split("_")[0] in seq:
            continue
        paths,ix=table(load(f))
        images={int(Path(fn).stem):fn for fn in paths.values()}
        each={}
        for (_,t),a in ix.items():
            each.setdefault(t,[]).append(a)
        trials=[]
        for (track,t),a in ix.items():
            if a["person_id"] in people:
                continue
            times=[t,t+8,t+16,t+24]
            if not all(y in images for y in times) or len(each.get(t+24,[]))<2:
                continue
            b=ix.get((track,t+24))
            for side in ("left","right"):
                if not possible(a,b,side):
                    continue
                if not any(close(ix.get((track,y)),v) for y in times for v in each.get(y,[])):
                    continue
                lab=truth([a,b],side)[0]
                trials.append((lab[0]==lab[1],rank("cross",f.stem,t,track,side),lab,times,track,side))
        for _,_,lab,times,track,side in sorted(trials):
            files=[images[t] for t in times]
            if not all((root/fn).is_file() for fn in files):
                continue
            hashes=[digest(root/fn) for fn in files]
            if len(set(hashes))!=4 or used.intersection(hashes):
                continue
            with Image.open(root/files[0]) as im:
                w,h=im.size
            a=ix[track,times[0]]
            click=[max(0,min(1,round(v*20)/20)) for v in midpoint(a)/[w,h]]
            k="s%03d"%len(gold)
            gold[k]=dict(id=k,seq=f.stem,person=a["person_id"],track=track,label=lab)
            requests.append(dict(id=k,side=side,files=files,frames=times,click=click,
                                 width=w,height=h,sha256=hashes,stress=True))
            seq.add(f.stem.split("_")[0])
            people.add(a["person_id"])
            used.update(hashes)
            break
        if len(gold)==48:
            break
    check(gold)
    write(out/"requests.json",dict(requests=requests),True)
    write(out/"truth.json",gold,True)
    write(out/"selection.json",dict(selected=len(gold),code=digest(Path(__file__)),
      prior=digest(prev),exclude=digest(short/"selection.json"),requests=digest(out/"requests.json"),
      truth=digest(out/"truth.json"),stress=True),True)
    print(len(gold),sum(g["label"][0]!=g["label"][1] for g in gold.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","prev","short","out"):
        p.add_argument(n,type=Path)
    run(**vars(p.parse_args()))
