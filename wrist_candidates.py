"""Find human-annotated interacting arm pairs without opening any model responses."""
import argparse
from collections import Counter, defaultdict
import itertools
from pathlib import Path

import numpy as np

from motion_pool import load, write
from motion_select import rank, table


def length(x):
    return float(np.hypot(x[0], x[1]))


def arm(record, j):
    if record is None or record["bbox"][3] < 115:
        return None
    pts = np.asarray(record["keypoints"], float).reshape(17, 3)[[j, j+2, j+4]]
    if not np.isfinite(pts).all() or pts[:,2].min() <= 0:
        return None
    if len(record.get("bbox_head", [])) != 4:
        return None
    x, y, w, h = record["bbox_head"]
    if min(w,h) < 6 or not np.isfinite([x,y,w,h]).all():
        return None
    s, e, u = pts[:,:2]
    if min(length(s-e),length(e-u)) < 12:
        return None
    return np.vstack([[x+w/2, y+h/2], s, e, u])


def side_test(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def segments(a,b,c,d):
    return bool(side_test(a,b,c)*side_test(a,b,d)<0 and side_test(c,d,a)*side_test(c,d,b)<0)


def category(a, b, h):
    if length(a[0]-b[0]) < .09*h or length(a[1]-b[1]) < .075*h:
        return None
    if length(a[3]-b[3]) < max(16, .06*h):
        return None
    cross = any(segments(a[i],a[i+1],b[j],b[j+1]) for i in (1,2) for j in (1,2))
    close = min(length(a[i]-b[j]) for i,j in itertools.product((2,3),repeat=2)) <= .19*h
    return "cross" if cross else "near" if close else None


def find(doc, name):
    paths, ix = table(doc)
    people = defaultdict(list)
    for key, r in ix.items():
        if r["bbox"][3] >= 115:
            people[key[1]].append(key[0])
    frames = {int(Path(p).stem):p for p in paths.values()}
    out = []
    for t, ids in people.items():
        if t-4 not in frames or t-4 not in people:
            continue
        def visible(track):
            return track in people[t-4] and ix[track,t]["person_id"] == ix[track,t-4]["person_id"]
        eligible = sorted(n for n in ids if visible(n))
        if len(eligible)<2:
            continue
        arms = {}
        for n in eligible:
            for j in (5,6):
                a = arm(ix[n,t],j)
                b = arm(ix[n,t-4],j)
                if a is not None and b is not None:
                    arms[n,j]=np.stack([b,a])
        for m,n in itertools.combinations(eligible,2):
            first, second = ix[m,t], ix[n,t]
            if first["person_id"]==second["person_id"]:
                continue
            heights = [r["bbox"][3] for r in (first,second)]
            if max(heights)>2*min(heights):
                continue
            h=sum(heights)/2
            for j in (5,6):
                if (m,j) not in arms or (n,j) not in arms:
                    continue
                a,b = arms[m,j], arms[n,j]
                if length(a[0,3]-b[0,3]) < max(14,.045*h):
                    continue
                kind = category(a[1],b[1],h)
                if not kind:
                    continue
                pts = np.stack([a,b], axis=1)
                extent = np.ptp(pts.reshape(-1,2),axis=0)
                if max(extent) > h*1.6 or min(extent)<40:
                    continue
                if length(a[1,3]-b[1,3]) < .085*max(extent):
                    continue
                people_ids=[first["person_id"],second["person_id"]]
                out.append(dict(priority=rank("binding1",name,m,n,j,t), seq=name, people=people_ids,
                                tracks=[m,n], files=[frames[t-4],frames[t]], frames=[t-4,t],
                                side="left" if j==5 else "right", kind=kind, pts=pts.tolist()))
    return sorted(out, key=lambda x:(x["kind"],x["priority"]))


def collect(root, work):
    ex = load(work/"exclusions.json")
    recent=set(ex["recent"])
    excluded=set(ex["sequences"])
    seen=set(ex["people"])
    dist=Counter()
    for split in ("train","val"):
        for path in sorted((root/"posetrack_data"/split).glob("*.json")):
            prefix=path.stem.split("_")[0]
            if prefix in recent:
                continue
            dest=work/"pool"/(path.stem+".json")
            if not dest.exists():
                rows = find(load(path),path.stem)
                write(dest,rows,True)
            else:
                rows=load(dest)
            if not rows:
                continue
            key="clean" if prefix not in excluded and not seen.intersection(rows[0]["people"]) else "archive"
            dist[key,rows[0]["kind"]]+=1
        print(split,dist,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("root","work"):
        p.add_argument(f,type=Path)
    collect(**vars(p.parse_args()))
