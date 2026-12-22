"""Lock paired queries. The answer key, origin and sampling strata stay outside the image jobs."""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from motion_pool import check, digest, load, write
from motion_select import rank
from vision import sha
from wrist_candidates import length

SIZE = 392


def near_enough(row):
    if row["kind"] == "cross":
        return True
    a,b = np.asarray(row["pts"])[1]
    return min(length(x-y) for x in a[1:] for y in b[1:]) < .6*max(length(p[2]-p[3]) for p in (a,b))


def anonymize(pts, side):
    data = np.asarray(pts, float)
    check(data.shape == (2,2,4,2) and np.isfinite(data).all())
    lo, hi = data.min((0,1,2)), data.max((0,1,2))
    span = int(np.ceil(max(hi-lo)*1.32))
    check(span>0)
    xy = np.floor((lo+hi-span)*.5).astype(int)
    rect = [*xy.tolist(), *(xy+span).tolist()]
    a = ((data-xy)*SIZE/span).round(3)
    # Target and candidate have separate coordinate orders, independent of annotation order.
    order = sorted(range(2), key=lambda n:tuple(a[1,n,0]))
    wrists = sorted(range(2),key=lambda n:tuple(a[1,n,3]))
    check(length(a[1,0,0]-a[1,1,0]) > 1 and length(a[1,0,3]-a[1,1,3]) > 1)
    obs = dict(side=side, prior=a[0,order].tolist(), current=a[1,order,:3].tolist(),
               candidates=a[1,wrists,3].tolist())
    return rect, obs, [wrists.index(n) for n in order], order


def select(root, work, limit=96):
    prev=load(work/"exclusions.json")
    recent, earlier = set(prev["recent"]), set(prev["sequences"])
    seen, people, used = set(prev["images"]), set(), set()
    prior_people = set(prev["people"])
    candidates = []
    for f in sorted((work/"pool").glob("*.json")):
        prefix = f.stem.split("_")[0]
        check(prefix not in recent)
        for r in load(f):
            if not near_enough(r):
                continue
            clean = prefix not in earlier and not prior_people.intersection(r["people"])
            candidates.append((r["kind"],not clean,rank("source-v1",r["seq"]),r["priority"],r))
    index, tasks, gold = {}, {}, {}
    for kind, old, _, _, row in sorted(candidates):
        prefix = row["seq"].split("_")[0]
        if prefix in used or people.intersection(row["people"]):
            continue
        paths = [root/f for f in row["files"]]
        if not all(f.is_file() for f in paths):
            continue
        blobs = [f.read_bytes() for f in paths]
        hashes = [sha(b) for b in blobs]
        if len(set(hashes)) < 2 or seen.intersection(hashes):
            continue
        views = [Image.open(BytesIO(b)).convert("RGB") for b in blobs]
        w,h = views[0].size
        if views[1].size != (w,h):
            continue
        pts = np.array(row["pts"])
        if (pts < 0).any() or (pts >= [w,h]).any():
            continue
        rect, obs, labels, order = anonymize(pts, row["side"])
        k = "b%03d"%len(index)
        pics = []
        for i,im in enumerate(views):
            data=BytesIO()
            im.crop(rect).resize((SIZE,SIZE),Image.Resampling.LANCZOS).save(data,format="PNG")
            payload=data.getvalue()
            pics.append(sha(payload))
            dest=work/"rgb"/(pics[-1]+".png")
            dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists():
                check(dest.read_bytes()==payload)
            else:
                dest.write_bytes(payload)
        key = rank("request",pics,obs)
        check(key not in tasks)
        tasks[key]=dict(**obs,pics=pics)
        index[k]=key
        gold[k]=dict(labels=labels, clean=not old, kind=kind, seq=row["seq"], files=row["files"],
                     frames=row["frames"], hashes=hashes, rect=rect, order=order, side=row["side"],
                     people=row["people"], tracks=row["tracks"])
        used.add(prefix)
        people.update(row["people"])
        seen.update(hashes)
        if len(index)>=limit:
            break
    check(bool(tasks))
    for name, data in (("tasks",tasks), ("index",index), ("gold",gold)):
        write(work/(name+".json"),data,True)
    write(work/"frozen.json",dict(limit=limit, selector=digest(Path(__file__)),
          builder=digest(Path(__file__).with_name("wrist_candidates.py")),
          hashes={k:digest(work/(k+".json")) for k in ("tasks","index","gold","exclusions")}),True)
    print(len(gold), Counter((v["kind"],v["clean"]) for v in gold.values()),
          Counter(v["side"] for v in gold.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("root","work"):
        p.add_argument(opt,type=Path)
    select(**vars(p.parse_args()))
